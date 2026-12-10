import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from .media import ffmpeg, probe


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class ClassicalSmokeTest(unittest.TestCase):
    def run_c0(self, *arguments):
        return subprocess.check_output(
            [sys.executable, "-m", "classical", *(str(value) for value in arguments)], text=True
        )

    def test_decodes_partial_block_and_recovers_reference_shift(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            demo = work / "demo"
            video = work / "c0.mp4"
            shifted = work / "reference.mp4"
            muted = work / "muted.mp4"
            self.run_c0("demo", "--out", demo)
            self.run_c0(
                "render", "--portrait", demo / "portrait.png", "--landmarks", demo / "mouth.json",
                "--audio", demo / "bursts.wav", "--out", video
            )
            with video.with_suffix(".frames.csv").open(newline="") as log:
                rows = list(csv.DictReader(log))
            self.assertEqual(len(rows), 80)
            self.assertEqual(rows[-1]["samples"], "208")
            self.assertEqual(float(rows[23]["pts_ms"]), 920)
            self.assertGreater(float(rows[23]["opening"]), 0.8)
            self.assertEqual(float(rows[0]["opening"]), 0)
            self.assertLess(float(rows[42]["opening"]), 0.05)
            timing = probe(video)
            self.assertAlmostEqual(timing["video_minus_audio_start_ms"], 0)
            self.assertAlmostEqual(timing["video_minus_audio_end_ms"], 27)

            subprocess.run(ffmpeg() + [
                "-i", str(video), "-vf", "tpad=start_duration=0.240:start_mode=clone",
                "-af", "adelay=240:all=1", "-c:v", "libx264", "-c:a", "aac", str(shifted)
            ], check=True)
            paired = work / "paired.mp4"
            correction = json.loads(self.run_c0(
                "align", "--c0", video, "--reference", shifted, "--out", paired, "--auto-offset"
            ))
            self.assertAlmostEqual(correction["offset_applied_ms"], 240, delta=2)
            self.assertGreater(correction["audio_match"]["correlation"], 0.98)
            self.assertAlmostEqual(correction["comparison"]["audio_duration_ms"], 3173)
            self.assertEqual(correction["comparison"]["video_frames"], 80)
            self.assertEqual(correction["comparison"]["width"], 1024)

            subprocess.run(ffmpeg() + [
                "-i", str(video), "-map", "0:v:0", "-c:v", "copy", str(muted)
            ], check=True)
            manual = json.loads(self.run_c0(
                "align", "--c0", video, "--reference", muted, "--out", work / "manual.mp4",
                "--offset-ms", "-120"
            ))
            self.assertEqual(manual["offset_applied_ms"], -120)
            self.assertEqual(manual["comparison"]["video_frames"], 80)

import math
from queue import Empty, Full, Queue

import numpy as np

from .audio import FPS, SAMPLE_RATE


def capture(sd, device, duration, portrait, envelope, window, row_for):
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("--duration must be positive and finite.")
    try:
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=SAMPLE_RATE)
        rate = SAMPLE_RATE
    except sd.PortAudioError:
        rate = round(sd.query_devices(device, "input")["default_samplerate"])

    block_size = round(rate / FPS)
    block_ms = 1000 * block_size / rate
    queue = Queue(maxsize=3)
    sequence = 0
    overflows = 0
    origin = None

    def collect(data, frames, timestamps, status):
        nonlocal sequence, overflows, origin
        adc = timestamps.inputBufferAdcTime
        if origin is None:
            origin = adc
        if status.input_overflow:
            overflows += 1
        packet = sequence, data[:, 0].copy(), adc, timestamps.currentTime
        sequence += 1
        try:
            queue.put_nowait(packet)
        except Full:
            try:
                queue.get_nowait()
            except Empty:
                pass
            queue.put_nowait(packet)

    rows = []
    expected = 0
    silence = np.zeros(block_size, dtype=np.float32)
    elapsed = 0.0
    with sd.InputStream(
        device=device, samplerate=rate, channels=1, dtype="float32",
        blocksize=block_size, callback=collect
    ) as stream:
        started = stream.time
        try:
            while duration is None or stream.time - started < duration:
                try:
                    index, samples, adc, delivery = queue.get(timeout=0.10)
                except Empty:
                    if stream.time - started > 3 and not rows:
                        raise ValueError("Microphone delivered no samples. Check permissions or use replay.")
                    if window:
                        window.show(portrait.image)
                        if window.closed:
                            break
                    continue

                pts_ms = 1000 * (adc - origin)
                while expected < index:
                    envelope.update(silence, rate)
                    estimated_pts = max(0.0, pts_ms - (index - expected) * block_ms)
                    rows.append(row_for(expected, 0, (None, None, None), estimated_pts, status="dropped"))
                    expected += 1
                energy = envelope.update(samples, rate)
                frame = portrait.render(energy[2])
                elapsed = stream.time - origin
                rows.append(row_for(index, len(samples), energy, pts_ms,
                                    1000 * (delivery - origin), 1000 * elapsed))
                expected = index + 1
                if window:
                    window.show(frame)
                    if window.closed:
                        break
        except KeyboardInterrupt:
            pass

    return rows, {
        "device_sample_rate": rate,
        "device_block_samples": block_size,
        "device_overflow_callbacks": overflows,
        "elapsed_s": elapsed,
    }

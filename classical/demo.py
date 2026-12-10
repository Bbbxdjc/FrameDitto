import json
import wave

import numpy as np
from PIL import Image, ImageDraw

from .audio import SAMPLE_RATE
from .portrait import write_landmarks


def make_demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    size = (512, 512)
    image = Image.new("RGB", size, "#d3e7e6")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((95, 375, 417, 558), radius=95, fill="#387e88")
    draw.rounded_rectangle((213, 330, 299, 430), radius=44, fill="#ae7359")
    draw.ellipse((129, 61, 383, 386), fill="#2b292d")
    for x in (142, 342):
        draw.ellipse((x, 221, x + 28, 282), fill="#b97c5c")
    draw.ellipse((152, 102, 360, 388), fill="#d49b78")
    draw.polygon([(151, 215), (149, 135), (195, 91), (312, 96), (355, 175), (294, 127),
                  (249, 150), (195, 159)], fill="#2b292d")
    for x in (204, 308):
        draw.line((x - 20, 206, x + 17, 204), fill="#543a34", width=5)
        draw.ellipse((x - 17, 225, x + 17, 243), fill="#f7eee3")
        draw.ellipse((x - 5, 226, x + 8, 242), fill="#363038")
        draw.ellipse((x - 3, 227, x + 1, 231), fill="white")
    draw.line([(256, 229), (245, 278), (255, 283), (268, 278)], fill="#ad7157", width=3)
    corners = [(218, 315), (294, 315)]
    rows = {
        "outer_upper": [(233, 309), (256, 306), (279, 309)],
        "inner_upper": [(233, 314), (256, 314), (279, 314)],
        "inner_lower": [(233, 316), (256, 317), (279, 316)],
        "outer_lower": [(233, 321), (256, 325), (279, 321)],
    }
    polygon = [corners[0], *rows["outer_upper"], corners[1], *reversed(rows["outer_lower"])]
    interior = [corners[0], *rows["inner_upper"], corners[1], *reversed(rows["inner_lower"])]
    draw.polygon(polygon, fill="#9f514f")
    draw.polygon(interior, fill="#431f2b")
    image.save(directory / "portrait.png")
    write_landmarks(directory / "mouth.json", size, corners, rows)

    duration = 3.173
    samples = np.zeros(round(SAMPLE_RATE * duration))
    events = [(0.24, 0.48, 0.020), (0.64, 0.83, 0.065), (0.88, 1.19, 0.14),
              (1.72, 1.91, 0.049), (2.03, 2.48, 0.18), (2.62, 2.77, 0.095)]
    for index, (start, stop, amplitude) in enumerate(events):
        first, last = (round(SAMPLE_RATE * value) for value in (start, stop))
        t = np.arange(last - first) / SAMPLE_RATE
        # Distinct level, duration and pitch per burst make the timing test unambiguous.
        pitch = 115 + 19 * index
        ramp = np.minimum(1.0, np.minimum(t, (last - first) / SAMPLE_RATE - t) / 0.012)
        carrier = np.sin(2 * np.pi * (pitch * t + 110 * t ** 2))
        samples[first:last] = amplitude * carrier * ramp
    with wave.open(str(directory / "bursts.wav"), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    (directory / "events.json").write_text(
        json.dumps({"duration_s": duration, "bursts": events}, indent=2) + "\n", encoding="utf-8"
    )

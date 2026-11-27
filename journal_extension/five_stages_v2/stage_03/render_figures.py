"""Render the Stage 3 lifecycle diagram and measured split-check cost curve."""
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
INK, MUTED, BLUE = "#132941", "#40566b", "#17688e"
TEAL, LINE, PAPER = "#097f78", "#c5d1d9", "#ffffff"


def font(size, bold=False):
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def label(draw, xy, value, size=24, color=INK, bold=False, anchor="la"):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def lifecycle():
    image = Image.new("RGB", (1400, 440), PAPER)
    d = ImageDraw.Draw(image)
    label(d, (32, 24), "Data integrity responsibilities", 38, bold=True)
    label(d, (34, 79), "A review queue creates a decision point before any change to a training copy.", 23, MUTED)
    boxes = [
        ("Ingest", ("Check source hashes", "Validate schema", "Check IDs and splits")),
        ("Review", ("Queue discrepancies", "Inspect source labels", "Record decisions")),
        ("Train", ("Freeze reviewed copy", "Match runs and splits", "Retain checkpoints")),
        ("Monitor", ("Track group coverage", "Log new discrepancies", "Reopen review as needed")),
    ]
    for index, (title, rows) in enumerate(boxes):
        left = 34 + index * 343
        d.rounded_rectangle((left, 145, left + 303, 328), radius=12, fill="#eff6fa", outline=LINE, width=2)
        label(d, (left + 18, 159), title, 30, BLUE, True)
        for k, value in enumerate(rows):
            label(d, (left + 18, 210 + k * 32), value, 21)
        if index < 3:
            d.line((left + 307, 235, left + 331, 235), fill=TEAL, width=4)
            d.polygon([(left + 329, 228), (left + 340, 235), (left + 329, 242)], fill=TEAL)
    label(d, (34, 366), "Measured here: ingest checks and simulated review queues. No label changes or paired retraining.", 22, MUTED)
    image.save(OUT / "lifecycle.png", dpi=(300, 300))


def curve():
    with (ROOT / "results" / "audit_scale.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    image = Image.new("RGB", (1400, 575), PAPER)
    d = ImageDraw.Draw(image)
    label(d, (34, 24), "Cost of split-manifest integrity checks", 38, bold=True)
    label(d, (34, 80), "5 prefixes of the same recorded manifest · Windows CPU · Python 3.12", 23, MUTED)
    for left, title, field, divisor, tick_size, color in [
        (105, "Median wall time (ms)", "median_wall_ms", 1, 2.5, BLUE),
        (813, "Peak traced Python memory (MiB)", "peak_traced_python_bytes", 1048576, 2, TEAL),
    ]:
        peak = max(float(r[field]) / divisor for r in rows)
        maximum = tick_size * math.ceil(peak * 1.15 / tick_size)
        top, height, width = 169, 281, 475
        bottom = top + height
        label(d, (left, 129), title, 24, INK, True)
        for step in range(5):
            tick = maximum * step / 4
            y = bottom - tick / maximum * height
            d.line((left, y, left + width, y), fill=LINE, width=1)
            label(d, (left - 13, y), f"{tick:g}", 19, MUTED, anchor="rm")
        d.line((left, top, left, bottom), fill=INK, width=2)
        d.line((left, bottom, left + width, bottom), fill=INK, width=2)
        for n in [0, 10000, 20000, 30000, 40000, 50000]:
            x = left + n / 50000 * width
            d.line((x, bottom, x, bottom + 7), fill=INK, width=2)
            label(d, (x, bottom + 19), f"{n // 1000}k" if n else "0", 19, MUTED, anchor="ma")
        points = [
            (left + int(r["records"]) / 50000 * width, bottom - (float(r[field]) / divisor) / maximum * height)
            for r in rows
        ]
        d.line(points, fill=color, width=5)
        for x, y in points:
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
        final = float(rows[-1][field]) / divisor
        label(d, (points[-1][0] - 11, points[-1][1] - 21), f"{final:.2f}", 21, color, True, anchor="rm")
        label(d, (left + width / 2, bottom + 55), "Manifest records", 20, MUTED, anchor="ma")
    label(d, (34, 534), "Time = median of 15 passes. Memory = separate traced pass, excluding process overhead.", 20, MUTED)
    image.save(OUT / "audit_scaling.png", dpi=(300, 300))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lifecycle()
    curve()

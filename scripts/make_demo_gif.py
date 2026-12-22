#!/usr/bin/env python3
"""Animated GIF of `usbf demo`: every B-mode frame with that frame's measured timings underneath.

    python3 scripts/make_demo_gif.py results/demo docs/results/demo.gif [--fps 15] [--scale 1.0]

The numbers drawn on each frame are read from demo.csv, row by row: GPU upload and kernel time
(CUDA events), CPU DAS time (v3, same process) and the CPU envelope/log/scan-conversion time. The
GIF's own playback rate is a display choice and says nothing about the frame rate.
"""
import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def fmt(v, digits=1):
    return "n/a" if v is None or math.isnan(v) else f"{v:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo_dir")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    d = Path(args.demo_dir)
    rows = list(csv.DictReader(open(d / "demo.csv", newline="")))
    f_big, f_small = font(12), font(11)
    frames = []
    for r in rows:
        im = Image.open(d / "frames" / f"frame_{int(r['frame']):03d}.pgm").convert("L")
        im = im.resize((round(im.width * args.scale), round(im.height * args.scale)), Image.BILINEAR)
        bar = 52
        canvas = Image.new("L", (im.width, im.height + bar), 0)
        canvas.paste(im, (0, 0))
        g = ImageDraw.Draw(canvas)
        num = lambda k: float(r[k]) if r[k] not in ("", "nan") else float("nan")
        up, k, cpu, post = num("gpu_upload_ms"), num("gpu_kernel_ms"), num("cpu_das_ms"), num("post_ms")
        dev = r["device"].split(" (")[0].replace("NVIDIA GeForce ", "")
        if math.isnan(k):
            line1 = f"DAS: host emulation of the CUDA kernel (no GPU timing)"
        else:
            line1 = f"{dev} DAS ({r['storage'].upper()}): kernel {fmt(k, 2)} ms + upload {fmt(up, 2)} ms"
        line2 = f"CPU DAS (AVX2): {fmt(cpu)} ms   envelope+log+scan conv. (CPU): {fmt(post)} ms"
        line3 = (f"{r['n_tx']} plane waves, {r['n_elem']} elements, {r['nx']}x{r['nz']} px   "
                 f"probe x = {float(r['probe_x_mm']):+.1f} mm")
        y = im.height + 4
        for text, f in ((line1, f_big), (line2, f_small), (line3, f_small)):
            g.text((6, y), text, fill=255, font=f)
            y += 16
        frames.append(canvas.convert("P"))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps), loop=0,
                   optimize=False)
    print(f"wrote {args.out}: {len(frames)} frames, {Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

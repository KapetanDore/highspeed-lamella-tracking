"""Export a session as contrast-stretched 8-bit JPEGs (input format for SAM 2).

Usage: .venv/bin/python scripts/export_frames.py CCW_snap1
"""

import sys

import imageio.v3 as iio

from common import analysis_dir, load_stack, to_uint8


def main(session: str):
    frames = to_uint8(load_stack(session))
    out = analysis_dir(session) / "jpg"
    out.mkdir(exist_ok=True)
    for i, frame in enumerate(frames):
        iio.imwrite(out / f"{i:05d}.jpg", frame, quality=95)
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])

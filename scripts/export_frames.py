"""Export a session as contrast-stretched 8-bit JPEGs (input format for SAM 2).

Usage: .venv/bin/python scripts/export_frames.py CCW_snap1
"""

import sys

import imageio.v3 as iio

from common import analysis_dir, load_stack, to_uint8


def main(session: str):
    """Write every frame of `session` to analysis/<session>/jpg/00000.jpg, 00001.jpg, ..."""
    raw_frames = load_stack(session)
    frames = to_uint8(raw_frames)
    jpg_dir = analysis_dir(session) / "jpg"
    jpg_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(frames):
        file_name = f"{index:05d}.jpg"  # 5 digits with leading zeros
        iio.imwrite(jpg_dir / file_name, frame, quality=95)
    print(f"{len(frames)} frames -> {jpg_dir}")


if __name__ == "__main__":
    main(sys.argv[1])

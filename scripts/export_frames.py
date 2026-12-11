# Izvoz seje v 8-bitne JPEG (en razteg kontrasta za celo sejo) -> jpg/.
# Uporaba: python scripts/export_frames.py SEJA

import sys

import imageio.v3 as iio

from common import analysis_dir, load_stack, short_name, to_uint8


def main(session: str):
    # Zapiše vsak posnetek seje `session` v analysis/<seja>/jpg/00000.jpg, 00001.jpg, ...
    raw_frames = load_stack(session)
    frames = to_uint8(raw_frames)
    jpg_dir = analysis_dir(session) / "jpg"
    jpg_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(frames):
        file_name = f"{index:05d}.jpg"  # 5 mest z vodilnimi ničlami
        iio.imwrite(jpg_dir / file_name, frame, quality=95)
    print(f"{len(frames)} frames -> {jpg_dir}")
    print(f"Next: python scripts/find_motion.py {session}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else short_name(None))

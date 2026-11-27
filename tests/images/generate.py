#!/usr/bin/env python3
"""Regenerate the committed image-ingestion fixtures.

Tests do not run this script. It is kept so the small binary fixtures can be
recreated and reviewed. Requires Pillow.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parent


def odd_png() -> None:
    image = Image.new("RGBA", (7, 5))
    pixels = image.load()
    for y in range(5):
        for x in range(7):
            pixels[x, y] = (x * 17 + 1, y * 31 + 2, (x * 7 + y * 11) % 256, 255)
    image.save(ROOT / "odd.png", optimize=True)


def alpha_png() -> None:
    image = Image.new("RGBA", (3, 2))
    pixels = image.load()
    alphas = [0, 64, 128, 192, 255, 32]
    for y in range(2):
        for x in range(3):
            pixels[x, y] = (200, 100, 50, alphas[y * 3 + x])
    image.save(ROOT / "alpha.png", optimize=True)


def png16(path: Path, width: int, height: int, pixel) -> None:
    rows = []
    for y in range(height):
        row = bytearray(b"\x00")
        for x in range(width):
            row += struct.pack(">HHH", *pixel(x, y))
        rows.append(bytes(row))
    payload = zlib.compress(b"".join(rows), 9)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", payload) + chunk(b"IEND", b""))


def odd16_png() -> None:
    png16(ROOT / "odd16.png", 5, 3,
          lambda x, y: (1000 + x * 10000 + y * 100,
                        2000 + x * 100 + y * 9000,
                        30000 + x * 700 + y * 1100))


def orientation_tiff() -> None:
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255),
        (0, 0, 0), (128, 128, 128), (255, 255, 0), (0, 255, 255),
        (255, 0, 255), (64, 32, 16), (16, 32, 64), (200, 150, 100),
    ]
    image = Image.new("RGB", (4, 3))
    image.putdata(colors)
    exif = Image.Exif()
    exif[274] = 6
    image.save(ROOT / "orientation6.tiff", exif=exif, compression="raw")


def orientation_png() -> None:
    image = Image.new("RGB", (4, 3))
    image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255),
                   (0, 0, 0), (128, 128, 128), (255, 255, 0), (0, 255, 255),
                   (255, 0, 255), (64, 32, 16), (16, 32, 64), (200, 150, 100)])
    exif = Image.Exif()
    exif[274] = 6
    image.save(ROOT / "orientation6.png", exif=exif)


def profile_png() -> None:
    image = Image.new("RGB", (4, 2))
    image.putdata([(0, 0, 0), (255, 255, 255), (128, 64, 32), (32, 64, 128),
                   (255, 0, 0), (0, 255, 0), (0, 0, 255), (200, 200, 200)])
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    image.save(ROOT / "profile.png", icc_profile=profile.tobytes())
    image.save(ROOT / "profile.jpg", icc_profile=profile.tobytes(), quality=95, subsampling=0)
    image.save(ROOT / "profile.tiff", icc_profile=profile.tobytes(), compression="raw")


def orientation_jpeg() -> None:
    image = Image.new("RGB", (8, 8))
    pixels = image.load()
    colors = [(230, 20, 20), (20, 200, 20), (20, 20, 220), (235, 235, 235)]
    for y in range(8):
        for x in range(8):
            pixels[x, y] = colors[(y // 4) * 2 + (x // 4)]
    exif = Image.Exif()
    exif[274] = 6
    image.save(ROOT / "orientation6.jpg", exif=exif, quality=95, subsampling=0)


def main() -> None:
    odd_png()
    alpha_png()
    odd16_png()
    orientation_tiff()
    orientation_png()
    profile_png()
    orientation_jpeg()
    for path in sorted(ROOT.glob("*.*")):
        if path.suffix in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}:
            with Image.open(path) as image:
                print(f"{path.name}: {image.size} {image.mode} orientation={image.getexif().get(274, 1)}")


if __name__ == "__main__":
    main()

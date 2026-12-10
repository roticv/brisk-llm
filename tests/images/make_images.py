#!/usr/bin/env python3
"""Writes the test images in this directory (synthetic, so freely usable):

  shapes.png        320x240  a red disc, a blue square and a green triangle on white
  text.png          416x120  "HELLO WORLD" in black block letters on yellow
  traffic.jpg       160x400  a traffic light: red, amber and green lamps on a dark body (tall)
  sunset.jpg        640x360  an orange sky over dark blue water with a yellow sun (wide)
  large.png         2600x1800 a checkerboard of blue and white with a red bar: above the encoder's max pixels
  tiny.png          12x9     a red and blue split: smaller than one patch
  gray_alpha.png    64x48    grey with an alpha channel (decoder coverage)

PNGs are written here (zlib only); the JPEGs go through macOS's sips from a PNG.
Run from the repo root: python3 tests/images/make_images.py
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def png(path, w, h, rows, color_type=2, depth=8):
    # rows: list of bytes, each already in the color type's layout
    raw = b"".join(b"\x00" + r for r in rows)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color_type, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def canvas(w, h, color):
    return [[list(color) for _ in range(w)] for _ in range(h)]


def rgb_rows(img):
    return [bytes(c for px in row for c in px) for row in img]


def disc(img, cx, cy, r, color):
    for y in range(len(img)):
        for x in range(len(img[0])):
            if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r:
                img[y][x] = list(color)


def rect(img, x0, y0, x1, y1, color):
    for y in range(max(0, y0), min(len(img), y1)):
        for x in range(max(0, x0), min(len(img[0]), x1)):
            img[y][x] = list(color)


def triangle(img, a, b, c, color):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    for y in range(len(img)):
        for x in range(len(img[0])):
            p = (x + 0.5, y + 0.5)
            s1, s2, s3 = side(a, b, p), side(b, c, p), side(c, a, p)
            if (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0):
                img[y][x] = list(color)


FONT = {
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    " ": ["00000"] * 7,
}


def text(img, s, x0, y0, scale, color):
    for i, ch in enumerate(s):
        glyph = FONT[ch]
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    rect(img, x0 + (i * 6 + gx) * scale, y0 + gy * scale,
                         x0 + (i * 6 + gx + 1) * scale, y0 + (gy + 1) * scale, color)


def jpeg(img, path, quality):
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "in.png")
        png(tmp, len(img[0]), len(img), rgb_rows(img))
        subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", str(quality), tmp, "--out", path],
                       check=True, stdout=subprocess.DEVNULL)


def main():
    img = canvas(320, 240, (255, 255, 255))
    disc(img, 70, 120, 50, (220, 30, 30))
    rect(img, 135, 75, 225, 165, (30, 60, 220))
    triangle(img, (270, 70), (230, 170), (310, 170), (30, 170, 50))
    png(os.path.join(HERE, "shapes.png"), 320, 240, rgb_rows(img))

    img = canvas(416, 120, (250, 220, 40))
    text(img, "HELLO WORLD", 12, 25, 6, (0, 0, 0))
    png(os.path.join(HERE, "text.png"), 416, 120, rgb_rows(img))

    img = canvas(160, 400, (235, 235, 235))
    rect(img, 30, 20, 130, 380, (40, 40, 45))
    disc(img, 80, 85, 38, (230, 20, 20))
    disc(img, 80, 200, 38, (245, 170, 20))
    disc(img, 80, 315, 38, (20, 200, 60))
    jpeg(img, os.path.join(HERE, "traffic.jpg"), 70)

    w, h = 640, 360
    img = [[[0, 0, 0] for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if y < 220:
                t = y / 220
                img[y][x] = [int(250 - 40 * t), int(150 - 60 * t), int(60 + 40 * t)]
            else:
                t = (y - 220) / 140
                img[y][x] = [int(20 + 10 * t), int(40 + 10 * t), int(110 - 50 * t)]
    disc(img, 420, 200, 45, (255, 230, 80))
    for y in range(220, 360):  # the sun's reflection on the water
        for x in range(400, 440):
            if (y // 6) % 2 == 0:
                img[y][x] = [200, 170, 70]
    jpeg(img, os.path.join(HERE, "sunset.jpg"), 60)

    w, h = 2600, 1800
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            if 820 <= y < 980 and 300 <= x < 2300:
                row += b"\xdc\x14\x14"
            elif ((x // 200) + (y // 200)) % 2 == 0:
                row += b"\x1e\x3c\xc8"
            else:
                row += b"\xff\xff\xff"
        rows.append(bytes(row))
    png(os.path.join(HERE, "large.png"), w, h, rows)

    img = canvas(12, 9, (220, 20, 20))
    rect(img, 6, 0, 12, 9, (20, 20, 220))
    png(os.path.join(HERE, "tiny.png"), 12, 9, rgb_rows(img))

    rows = []
    for y in range(48):
        rows.append(bytes(v for x in range(64) for v in ((x * 4) & 255, 255 if x < 32 else 128)))
    png(os.path.join(HERE, "gray_alpha.png"), 64, 48, rows, color_type=4)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""routes.json dagi har bir tugun uchun chop etishga tayyor AprilTag (tag36h11) belgilari.

    python dashboard/make_tags.py                  # tags/ papkasiga PNG + tags_A4.pdf
    python dashboard/make_tags.py --size-cm 10 --out tags

Chop etishda masshtab 100% ("Actual size"), "Fit to page" EMAS: qora kvadrat aniq --size-cm
bo'lishi kerak, aks holda Kinect masofani noto'g'ri hisoblaydi (kinect_robot config: tag_size).
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 300
A4 = (2480, 3508)            # 300 dpi da 210 x 297 mm


def font(px):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def make_tag(tag_id, side_px, label):
    """Oq hoshiya + belgi + ostida yozuv. side_px - qora kvadrat tomoni."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    gen = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    tag = gen(d, int(tag_id), side_px)
    margin = side_px // 5                      # oq hoshiya - aniqlash uchun shart
    text_h = side_px // 6
    img = Image.new("L", (side_px + 2 * margin, side_px + 2 * margin + text_h), 255)
    img.paste(Image.fromarray(tag), (margin, margin))
    draw = ImageDraw.Draw(img)
    f = font(text_h // 2)
    w = draw.textlength(label, font=f)
    draw.text(((img.width - w) / 2, side_px + margin + margin // 3), label, fill=0, font=f)
    # Kesish uchun ingichka kulrang chegara
    draw.rectangle([0, 0, img.width - 1, img.height - 1], outline=170, width=2)
    return img


def main():
    ap = argparse.ArgumentParser(description="routes.json uchun AprilTag belgilari")
    ap.add_argument("--routes", default=os.path.join(HERE, "routes.json"))
    ap.add_argument("--size-cm", type=float, default=10.0, help="qora kvadrat tomoni (sm)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "tags"))
    args = ap.parse_args()

    with open(args.routes, encoding="utf-8") as f:
        nodes = json.load(f)["nodes"]
    side = int(round(args.size_cm / 2.54 * DPI))
    os.makedirs(args.out, exist_ok=True)

    tags = []
    for nid, n in nodes.items():
        if n.get("tag") is None:
            continue
        label = "#%d  %s (%s)" % (n["tag"], n.get("name", nid), nid)
        img = make_tag(n["tag"], side, label)
        path = os.path.join(args.out, "tag_%02d_%s.png" % (n["tag"], nid))
        img.save(path, dpi=(DPI, DPI))
        tags.append(img)
        print("yozildi:", path)

    # A4 varaqlar: sig'ganicha ko'p, markazlab
    pages, page, y = [], None, 0
    gap = 60
    for img in tags:
        if page is None or y + img.height > A4[1] - gap:
            page = Image.new("L", A4, 255)
            pages.append(page)
            y = gap
        page.paste(img, ((A4[0] - img.width) // 2, y))
        y += img.height + gap
    if pages:
        pdf = os.path.join(args.out, "tags_A4.pdf")
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
        print("yozildi: %s (%d varaq). Chop etishda masshtab 100%%!" % (pdf, len(pages)))


if __name__ == "__main__":
    main()

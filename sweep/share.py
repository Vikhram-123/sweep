"""Ask friends: a shareable "which outfit?" image comparing two outfits.

The image is a 1080 x 1350 PNG (fits phone screens and social posts): option A and option B side
by side, each item as a product shot on white, with its name underneath. Save it from the app and
send it however you like.

TODO(voting): real voting links ("tap A or B") need Sweep to be reachable from your friends' phones,
i.e. hosted somewhere other than your Mac. When it is: give each comparison an id, add a public
vote page that records one vote per visitor, and show the tally next to the outfits here.
"""

from __future__ import annotations

import io

import numpy as np

W, H = 1080, 1350
MARGIN, GAP = 48, 36
BG, INK, MUTED = (250, 248, 244), (30, 30, 30), (120, 120, 120)
ACCENT = {"A": (52, 120, 246), "B": (240, 110, 70)}


def _font(size: int):
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def _fit(img, box_w: int, box_h: int):
    from PIL import Image

    im = img.copy()
    im.thumbnail((box_w, box_h), Image.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), (255, 255, 255))
    canvas.paste(im, ((box_w - im.width) // 2, (box_h - im.height) // 2))
    return canvas


def comparison_image(outfit_a: list[tuple[np.ndarray | None, str]], outfit_b: list[tuple[np.ndarray | None, str]],
                     title: str = "Which outfit?") -> bytes:
    """PNG bytes. Each outfit is [(RGB image or None, caption)], one entry per item."""
    from PIL import Image, ImageDraw

    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)
    d.text((W // 2, MARGIN + 10), title, font=_font(64), fill=INK, anchor="mt")
    d.text((W // 2, MARGIN + 92), "Reply A or B", font=_font(34), fill=MUTED, anchor="mt")
    top, bottom = MARGIN + 160, H - MARGIN - 40
    col_w = (W - 2 * MARGIN - GAP) // 2
    for k, (name, outfit) in enumerate((("A", outfit_a), ("B", outfit_b))):
        x0 = MARGIN + k * (col_w + GAP)
        d.rounded_rectangle((x0, top, x0 + col_w, bottom), radius=28, fill=(255, 255, 255), outline=ACCENT[name], width=6)
        d.text((x0 + col_w // 2, top + 24), name, font=_font(72), fill=ACCENT[name], anchor="mt")
        n = max(1, len(outfit))
        y, slot_h = top + 120, (bottom - top - 140) // n
        for img, caption in outfit:
            pic_h = slot_h - 48
            if img is not None:
                page.paste(_fit(Image.fromarray(img), col_w - 60, pic_h), (x0 + 30, y))
            else:
                d.rectangle((x0 + 30, y, x0 + col_w - 30, y + pic_h), fill=(238, 236, 232))
            d.text((x0 + col_w // 2, y + pic_h + 8), caption[:28], font=_font(30), fill=INK, anchor="mt")
            y += slot_h
    d.text((W // 2, H - MARGIN), "made with Sweep", font=_font(26), fill=MUTED, anchor="mb")
    buf = io.BytesIO()
    page.save(buf, format="PNG")
    return buf.getvalue()

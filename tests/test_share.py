import io

import numpy as np

from sweep.share import H, W, comparison_image


def test_comparison_image_is_a_phone_sized_png_with_both_outfits():
    red = np.zeros((120, 80, 3), np.uint8); red[..., 0] = 220
    blue = np.zeros((90, 160, 3), np.uint8); blue[..., 2] = 220
    png = comparison_image([(red, "red tee"), (None, "missing photo")], [(blue, "navy chinos")])
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    assert im.shape == (H, W, 3)
    left, right = im[:, : W // 2], im[:, W // 2:]
    is_red = lambda a: ((a[..., 0] > 200) & (a[..., 1] < 40) & (a[..., 2] < 40)).sum()
    is_blue = lambda a: ((a[..., 2] > 200) & (a[..., 0] < 40) & (a[..., 1] < 40)).sum()
    assert is_red(left) > 1000 and is_red(right) == 0       # A's item on the left
    assert is_blue(right) > 1000 and is_blue(left) == 0     # B's item on the right

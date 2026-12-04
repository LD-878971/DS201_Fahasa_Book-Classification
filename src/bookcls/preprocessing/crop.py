"""Locate the white margins around every cover -> image_boxes.csv.

Images are not rewritten: training crops to the stored box when it loads a cover.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

COLUMNS = ["sku", "width", "height", "left", "top", "right", "bottom"]


def content_box(image, white_threshold=245, min_fraction=0.002, min_side=0.2):
    """(left, top, right, bottom) of the picture without its outer white margins.

    Only margins are removed: white areas enclosed by the cover stay. The whole picture is kept
    when almost nothing but white would remain.
    """
    dark = np.asarray(image.convert("RGB")).min(axis=2) < white_threshold
    height, width = dark.shape
    columns = np.flatnonzero(dark.mean(axis=0) > min_fraction)
    rows = np.flatnonzero(dark.mean(axis=1) > min_fraction)
    if len(columns) and len(rows):
        left, right = int(columns[0]), int(columns[-1]) + 1
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        if right - left >= min_side * width and bottom - top >= min_side * height:
            return left, top, right, bottom
    return 0, 0, width, height


def run(ctx):
    cfg = ctx.config["preprocessing"]["crop"]
    skus = pd.read_csv(ctx.artifact("manifest"), dtype={"sku": str})["sku"].tolist()
    images = ctx.image_index()
    found = [s for s in skus if s.strip().upper() in images]
    if not found:
        raise FileNotFoundError("No images found: attach the image dataset.")

    def measure(sku):
        try:
            with Image.open(images[sku.strip().upper()]) as image:
                box = content_box(image, cfg["white_threshold"], cfg["min_fraction"], cfg["min_side"])
                return [sku, *image.size, *box]
        except OSError as error:    # an empty box means "do not crop"
            print(f"unreadable image {sku}: {error}")
            return [sku, 0, 0, 0, 0, 0, 0]

    with ThreadPoolExecutor(cfg["workers"]) as pool:
        table = pd.DataFrame(pool.map(measure, found), columns=COLUMNS)
    table.to_csv(ctx.artifact_out("image_boxes"), index=False, encoding="utf-8")

    ok = table[table.width > 0]
    kept_w = (ok.right - ok.left) / ok.width
    kept_h = (ok.bottom - ok.top) / ok.height
    print(f"covers={len(table)} without image={len(skus) - len(found)} "
          f"cropped={((kept_w < 1) | (kept_h < 1)).sum()}")
    print(f"median share kept: width={kept_w.median():.3f} height={kept_h.median():.3f} "
          f"area={(kept_w * kept_h).median():.3f}")
    return True

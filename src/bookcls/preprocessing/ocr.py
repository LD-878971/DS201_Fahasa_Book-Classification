"""Run OCR for one shard of the manifest (resumable)."""
import os

import pandas as pd
from tqdm import tqdm

BOX_COLS = ["box_id", "order", "group_id", "is_anchor", "near_anchor", "text",
            "area", "width", "height", "x_min", "x_max", "y_min", "y_max"]
MAIN_COLS = ["sku", "text_raw", "n_detected", "n_dropped", "n_kept", "status"]


def load_models(gpu):
    import easyocr
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    reader = easyocr.Reader(["vi", "en"], gpu=gpu)
    config = Cfg.load_config_from_name("vgg_transformer")
    config["cnn"]["pretrained"] = False
    config["device"] = "cuda:0" if gpu else "cpu"
    config["predictor"]["beamsearch"] = False
    return reader, Predictor(config)


def run(ctx):
    cfg = ctx.config["preprocessing"]["ocr"]
    shard = cfg["shard_id"]
    out_main = ctx.restore(f"ocr_shard{shard}.csv")
    out_box = ctx.restore(f"ocr_shard{shard}_boxes.csv")
    manifest = pd.read_csv(ctx.artifact("manifest"), dtype={"sku": str})
    todo = manifest[manifest["shard"] == shard]
    if todo.empty:
        raise ValueError(f"manifest has no rows for shard {shard}")
    done = set()
    if out_main.exists():
        d = pd.read_csv(out_main, dtype=str)
        done = set(d.loc[~d["status"].fillna("").str.startswith("error"), "sku"])
    todo = todo[~todo["sku"].isin(done)]
    limited = cfg["limit"] is not None and cfg["limit"] < len(todo)
    if limited:
        todo = todo.head(cfg["limit"])
    print(f"shard {shard}: to do {len(todo)}, already done {len(done)}")

    def flush(rows, box_rows):
        for path, data, cols in [(out_main, rows, MAIN_COLS), (out_box, box_rows, ["sku", *BOX_COLS])]:
            if data or not path.exists():
                pd.DataFrame(data, columns=cols).to_csv(path, mode="a", header=not path.exists(),
                                                        index=False, encoding="utf-8")
        rows.clear()
        box_rows.clear()

    rows, box_rows = [], []
    if len(todo):
        from . import ocr_core
        ocr_core.configure(cfg)
        images = ctx.image_index()
        absent = [s for s in todo["sku"] if s.strip().upper() not in images]
        if len(absent) == len(todo) and len(todo) > 1:
            raise FileNotFoundError("No image found for any SKU: attach the image dataset.")
        reader, vietocr = load_models(cfg["gpu"])
        for n, sku in enumerate(tqdm(todo["sku"], total=len(todo)), 1):
            path = images.get(sku.strip().upper(), "")
            try:
                out = ocr_core.extract_cover_text(path, reader, vietocr)
            except Exception as e:
                out = {"text": "", "boxes": [], "n_detected": 0, "n_dropped": 0,
                       "status": f"error:{type(e).__name__}"}
            rows.append({"sku": sku, "text_raw": out["text"], "n_detected": out["n_detected"],
                         "n_dropped": out["n_dropped"], "n_kept": len(out["boxes"]),
                         "status": out["status"]})
            box_rows += [{"sku": sku, **{k: b[k] for k in BOX_COLS}} for b in out["boxes"]]
            if n % cfg["flush_every"] == 0:
                flush(rows, box_rows)
    flush(rows, box_rows)
    return not limited

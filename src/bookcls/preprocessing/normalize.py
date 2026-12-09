"""Merge all OCR shards and normalise the text -> ocr_text_norm.csv"""
import pandas as pd

from . import text_cleaning as tc


def run(ctx):
    cfg = ctx.config["preprocessing"]["normalize"]
    tc.CASE_MODE, tc.SEP, tc.MIN_ALNUM_RATIO = cfg["case_mode"], cfg["separator"], cfg["min_alnum_ratio"]
    man = pd.read_csv(ctx.artifact("manifest"), dtype={"sku": str})
    man["key"] = man["sku"].str.strip().str.upper()

    raw_files = ctx.shards(r"ocr_shard\d+\.csv")
    box_files = ctx.shards(r"ocr_shard\d+_boxes\.csv")
    if not raw_files or not box_files:
        raise FileNotFoundError("No OCR shard files found.")
    read = lambda f: pd.read_csv(f, dtype={"sku": str}, keep_default_na=False)
    raw = pd.concat([read(f) for f in raw_files])
    boxes = pd.concat([read(f) for f in box_files])
    coverage = man["key"].isin(set(raw["sku"].str.strip().str.upper())).mean()
    print(f"raw files={len(raw_files)} box files={len(box_files)} coverage={coverage:.4f}")
    if coverage < cfg["min_coverage"]:
        print("OCR coverage too low: attach the outputs of the remaining OCR shards.")
        return False

    boxes["order"] = pd.to_numeric(boxes["order"], errors="coerce")
    boxes = boxes[boxes["order"] >= 0].drop_duplicates(["sku", "box_id"], keep="last")
    boxes["key"] = boxes["sku"].str.strip().str.upper()
    grouped = boxes.sort_values(["key", "order"]).groupby("key")["text"].apply(list)
    man["text_t1"] = man["key"].map(grouped.map(tc.build_text)).fillna("")

    # tier 2 dictionary is built from the TRAIN split only
    meta = pd.read_csv(ctx.artifact("labeled"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    meta["key"] = meta["sku"].str.strip().str.upper()
    train = meta[meta["key"].isin(set(man.loc[man["split"] == "train", "key"]))]
    reference = (train["title"] + " " + train["author"] + " " + train["publisher"]).tolist()
    fixer = tc.SyllableFixer(tc.build_freq(reference), min_freq=cfg["min_freq"],
                             dominance=cfg["dominance"], min_len=cfg["min_len"])
    man["text_t2"] = man["text_t1"].map(fixer.fix_text)

    print("empty ratio:", round((man["text_t1"] == "").mean(), 4),
          "| changed by tier 2:", round((man["text_t1"] != man["text_t2"]).mean(), 4))
    man[["sku", "text_t1", "text_t2"]].to_csv(ctx.artifact_out("text_norm"), index=False, encoding="utf-8")
    return True

"""Relabel by DDC class, sample, split and assign OCR shards -> manifest.csv"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .grouping import assign_split, cover_hashes, group_books


def label_from_ddc(ddc, taxonomy):
    entry = taxonomy["classes"].get(str(ddc).strip()[:1])
    return None if entry is None else entry["id"]


def clean_books(df, taxonomy):
    """Rows with a usable, unique SKU and a DDC class."""
    df = df.copy()
    df["sku"] = df["sku"].fillna("").astype(str).str.strip()
    df = df[~df["sku"].str.lower().isin(["", "nan"])]
    df = df.drop_duplicates("sku")
    df["label"] = df["ddc"].map(lambda d: label_from_ddc(d, taxonomy))
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df.sort_values("sku").reset_index(drop=True)


def random_split(df, cfg):
    """Book-by-book stratified split. Related books can land in different splits."""
    seed, ratio = cfg["seed"], cfg["split"]
    train, rest = train_test_split(df, train_size=ratio["train"], stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, train_size=ratio["val"] / (ratio["val"] + ratio["test"]),
                                 stratify=rest["label"], random_state=seed)
    return pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])


def grouped_split(df, cfg, hashes):
    """Stratified split that never separates a group (series, 13-digit code, cover file)."""
    df = df.copy()
    df["group"] = group_books(df, hashes, cfg["prefix_min_words"], cfg["prefix_min_books"],
                              cfg["similar_title"], cfg["similar_title_min_words"])
    df["split"] = assign_split(df["label"], df["group"], cfg["split"], cfg["seed"], cfg["max_eval_group"])
    return df


def make_manifest(df, cfg, hashes=None, previous=None):
    if cfg["split_strategy"] == "group":
        out = grouped_split(df, cfg, hashes)
    else:
        out = random_split(df, cfg)
    out = out.sort_values("sku").reset_index(drop=True)
    # books already OCR'd keep their shard, so old OCR outputs stay valid
    known = {} if previous is None else dict(zip(previous["sku"], previous["shard"]))
    spread = pd.Series(out.index % cfg["num_ocr_shards"], index=out.index)
    out["shard"] = out["sku"].map(known).fillna(spread).astype(int)
    columns = ["sku", "label", "split", "shard"]
    return out[columns + (["group"] if "group" in out else [])]


def run(ctx):
    cfg = ctx.config["preprocessing"]["manifest"]
    existing = ctx.artifact("sample", required=False)
    source = existing or ctx.artifact("matched_ddc")
    df = clean_books(pd.read_csv(source, dtype=str, encoding="utf-8-sig"), ctx.taxonomy)
    if not existing and cfg["sample_size"] < len(df):
        df, _ = train_test_split(df, train_size=cfg["sample_size"], stratify=df["label"],
                                 random_state=cfg["seed"])
        df = df.sort_values("sku")
    pinned = None if ctx.force else ctx.artifact("manifest", required=False)
    if pinned:      # never replace an existing split; only derive the matching sample file
        manifest = pd.read_csv(pinned, dtype={"sku": str})
        unknown = set(manifest["sku"]) - set(df["sku"])
        if unknown:
            raise ValueError(f"{len(unknown)} SKUs of {pinned} are missing from {source}")
        df = df[df["sku"].isin(set(manifest["sku"]))]
        print(f"reusing split from {pinned}")
    if not pinned:
        hashes = None
        if cfg["split_strategy"] == "group":
            images = ctx.image_index()
            has_image = df["sku"].str.upper().isin(images)
            if not has_image.any():
                raise FileNotFoundError("Grouping by cover needs the images: attach the image dataset.")
            print(f"dropping {(~has_image).sum()} books without a cover image")
            df = df[has_image]
            hashes = cover_hashes(df["sku"].tolist(), images)
        old = ctx.artifact("manifest", required=False)
        previous = pd.read_csv(old, dtype={"sku": str}) if old else None
        manifest = make_manifest(df, cfg, hashes, previous)
    print(f"source={source} rows={len(df)}")
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0))
    if not pinned:
        manifest.to_csv(ctx.artifact_out("manifest"), index=False, encoding="utf-8")
    df.to_csv(ctx.artifact_out("sample"), index=False, encoding="utf-8")
    return True

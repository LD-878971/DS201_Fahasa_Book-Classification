"""Relabel by DDC class, sample, split and assign OCR shards -> manifest.csv"""
import pandas as pd
from sklearn.model_selection import train_test_split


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


def make_manifest(df, cfg):
    seed, ratio = cfg["seed"], cfg["split"]
    train, rest = train_test_split(df, train_size=ratio["train"], stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, train_size=ratio["val"] / (ratio["val"] + ratio["test"]),
                                 stratify=rest["label"], random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    out = out.sample(frac=1, random_state=seed).reset_index(drop=True)
    out["shard"] = out.index % cfg["num_ocr_shards"]
    return out[["sku", "label", "split", "shard"]]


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
    print(f"source={source} rows={len(df)}")
    if not pinned:
        manifest = make_manifest(df, cfg)
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0))
    if not pinned:
        manifest.to_csv(ctx.artifact_out("manifest"), index=False, encoding="utf-8")
    df.to_csv(ctx.artifact_out("sample"), index=False, encoding="utf-8")
    return True

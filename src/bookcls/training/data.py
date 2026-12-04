"""Dataset and data loaders."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_frames(ctx):
    cfg = ctx.config["training"]
    man = pd.read_csv(ctx.artifact("manifest"), dtype={"sku": str})
    txt = pd.read_csv(ctx.artifact("text_norm"), dtype={"sku": str}, keep_default_na=False)
    df = man.merge(txt[["sku", cfg["text_column"]]], on="sku", how="left")
    df["text"] = df[cfg["text_column"]].fillna("")
    df["has_text"] = df["text"].map(lambda s: sum(c.isalnum() for c in s) >= cfg["min_alnum_has_text"])
    df["image_path"] = df["sku"].str.strip().str.upper().map(ctx.image_index())
    missing = df["image_path"].isna().sum()
    if missing == len(df):
        raise FileNotFoundError("No images found: attach the image dataset.")
    if missing:
        print(f"dropping {missing} rows without image")
        df = df[df["image_path"].notna()]
    df["box"] = crop_boxes(ctx, df["sku"]) if cfg["crop_borders"] else None
    df["y"] = df["label"].astype(int)
    n_classes = len(ctx.taxonomy["classes"])
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"train={len(tr)} val={len(va)} test={len(te)} classes={n_classes}")
    return tr, va, te, n_classes


def crop_boxes(ctx, skus):
    """One (left, top, right, bottom) per SKU from the crop stage; None when it must not be cropped."""
    table = pd.read_csv(ctx.artifact("image_boxes"), dtype={"sku": str})
    boxes = {r.sku: (r.left, r.top, r.right, r.bottom) if r.right > r.left else None
             for r in table.itertuples()}
    unknown = [s for s in skus if s not in boxes]
    if unknown:
        raise ValueError(f"{len(unknown)} covers have no crop box: run the crop stage again with --force.")
    return pd.Series([boxes[s] for s in skus], index=skus.index, dtype=object)


def crop_cover(image, box):
    """Cut the margins off, then stretch to a square so the whole cover fills the model input."""
    if box is None:
        return image
    if box != (0, 0, *image.size):
        image = image.crop(box)
    side = max(image.size)
    return image if image.size == (side, side) else image.resize((side, side), Image.BILINEAR)


def class_weights(train, n_classes):
    """(1 / frequency)^0.5, normalised to mean 1 over the classes present."""
    count = np.bincount(train["y"], minlength=n_classes).astype(float)
    w = np.where(count > 0, (1.0 / np.maximum(count, 1)) ** 0.5, 0.0)
    return torch.tensor(w / w[count > 0].mean(), dtype=torch.float32)


class CoverDataset(Dataset):
    def __init__(self, frame, transform, image_size):
        self.rows = frame[["image_path", "box", "text", "y", "has_text"]].values.tolist()
        self.transform, self.size = transform, image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, box, text, y, has_text = self.rows[i]
        try:
            image = crop_cover(Image.open(path).convert("RGB"), box)
        except Exception:
            image = Image.new("RGB", (self.size, self.size), (255, 255, 255))
        return self.transform(image), text, y, has_text


class Collate:
    def __init__(self, tokenizer, max_length):
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, batch):
        images, texts, ys, hs = zip(*batch)
        enc = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt")
        return {"image": torch.stack(images), "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"], "y": torch.tensor(ys),
                "has_text": torch.tensor(hs, dtype=torch.bool)}


def make_loader(frame, cfg, tokenizer, train):
    size = cfg["image_size"]
    if train:   # no horizontal flip: it would mirror the text
        tf = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                        T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
    else:
        tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return DataLoader(CoverDataset(frame, tf, size),
                      batch_size=cfg["batch_size" if train else "eval_batch_size"], shuffle=train,
                      num_workers=cfg["workers"], pin_memory=True,
                      collate_fn=Collate(tokenizer, cfg["max_length"]), drop_last=train)

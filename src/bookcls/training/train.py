"""Train with early stopping on val macro-F1 of the concat head; resumes automatically."""
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import T5Tokenizer

from .data import class_weights, load_frames, make_loader
from .metrics import HEADS, score
from .model import build_model, multi_loss
from .predict import predict


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_directory(cfg):
    """Debug runs get their own folder so a real run never resumes from their checkpoints."""
    suffix = "_debug" if cfg["debug_n"] else ""
    return f"runs/{cfg['run_name']}{suffix}"


def run(ctx):
    cfg = ctx.config["training"]
    debug = cfg["debug_n"]
    run_dir = run_directory(cfg)
    if debug:   # a smoke run always starts fresh
        last, best_path = ctx.out(f"{run_dir}/last.pt"), ctx.out(f"{run_dir}/best.pt")
        last.unlink(missing_ok=True)
    else:
        last = ctx.restore(f"{run_dir}/last.pt")
        best_path = ctx.restore(f"{run_dir}/best.pt")
    history = ctx.out(f"{run_dir}/history.csv")
    split_file = ctx.out(f"{run_dir}/split.txt")
    set_seed(cfg["seed"])
    device = "cuda"
    train_df, val_df, _, n_classes = load_frames(ctx)
    if debug:
        train_df = train_df.sample(min(debug, len(train_df)), random_state=0)
        val_df = val_df.sample(min(debug, len(val_df)), random_state=0)
    tokenizer = T5Tokenizer.from_pretrained(cfg["text_model"])
    train_loader = make_loader(train_df, cfg, tokenizer, train=True)
    val_loader = make_loader(val_df, cfg, tokenizer, train=False)
    model = build_model(cfg, n_classes).to(device)
    weights = class_weights(train_df, n_classes).to(device)

    backbone = list(model.vis.parameters()) + list(model.txt.parameters())
    ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr_backbone"]},
                             {"params": heads, "lr": cfg["lr_head"]}], weight_decay=cfg["weight_decay"])
    accum = cfg["accumulation"]
    total = cfg["epochs"] * (len(train_loader) // accum)

    def lr_lambda(step):   # linear warmup then cosine
        warm = max(1, int(cfg["warmup"] * total))
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler()
    start, best, bad, hist = 0, -1.0, 0, []
    split = ctx.split_digest()
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck.get("split") != split:   # resuming across splits would leak test books into training
            raise ValueError("The checkpoint was trained on another train/val/test split. "
                             "Detach that output or set a new training.run_name.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad, hist = ck["ep"] + 1, ck["best"], ck["bad"], ck["hist"]
        print(f"resume from epoch {start}, best={best:.4f}")

    split_file.write_text(split, encoding="utf-8")
    began = time.time()
    for epoch in range(start, cfg["epochs"]):
        if bad >= cfg["patience"]:
            break
        epoch_start = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        running, n = {k: 0.0 for k in HEADS}, 0
        for i, b in enumerate(train_loader):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(b["image"], b["input_ids"], b["attention_mask"], b["has_text"])
            loss, parts = multi_loss(out, b["y"], b["has_text"], weights,
                                     mask_text_loss=cfg["mask_text_loss"])
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            for k in running:
                running[k] += parts[k]
            n += 1
            if (i + 1) % 200 == 0:
                print(f"  ep{epoch} it{i + 1}/{len(train_loader)} "
                      + " ".join(f"{k}={running[k] / n:.3f}" for k in running), flush=True)

        logits, y, _ = predict(model, val_loader, device)
        row = {"epoch": epoch, **{f"loss_{k}": running[k] / n for k in HEADS}}
        for k in HEADS:
            row.update({f"val_{k}_{m}": v for m, v in score(y, logits[k].argmax(1)).items()})
        hist.append(row)
        pd.DataFrame(hist).to_csv(history, index=False)
        print(f"[epoch {epoch}] " + " | ".join(f"{k}: mF1={row[f'val_{k}_macro_f1']:.4f}" for k in HEADS))
        if row["val_m_macro_f1"] > best:
            best, bad = row["val_m_macro_f1"], 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
        torch.save({"ep": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "bad": bad, "hist": hist, "split": split}, f"{last}.tmp")
        os.replace(f"{last}.tmp", last)
        elapsed = time.time() - began + 1.1 * (time.time() - epoch_start)
        if bad < cfg["patience"] and elapsed / 3600 > cfg["max_hours"]:
            break
    finished = bad >= cfg["patience"] or len(hist) >= cfg["epochs"]
    return finished and not debug

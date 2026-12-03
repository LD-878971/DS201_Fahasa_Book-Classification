"""Save val/test logits, metric tables and the confusion matrix."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import T5Tokenizer

from .data import load_frames, make_loader
from .metrics import HEAD_NAMES, HEADS, load_logits, score
from .model import build_model
from .predict import predict


def summary(D):
    y = D["y"]
    rows = [{"head": HEAD_NAMES[h], **score(y, D[h].argmax(1))} for h in HEADS]
    ok = np.stack([D[h].argmax(1) == y for h in HEADS], 1)
    rows.append({"head": "Oracle", "acc": ok.any(1).mean()})
    return pd.DataFrame(rows).set_index("head")


def bootstrap_ci(y, p, n=1000, seed=0):
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        values.append(f1_score(y[i], p[i], average="macro"))
    return np.percentile(values, [2.5, 97.5])


def per_class(D):
    y, C = D["y"], D["m"].shape[1]
    out = {"support": np.bincount(y, minlength=C)}
    for h in HEADS:
        out[HEAD_NAMES[h]] = precision_recall_fscore_support(y, D[h].argmax(1), labels=range(C),
                                                             zero_division=0)[2]
    return pd.DataFrame(out).rename_axis("class")


def by_has_text(D):
    rows = []
    for flag in (True, False):
        m = D["has_text"] == flag
        if m.sum():
            rows += [{"has_text": flag, "n": int(m.sum()), "head": HEAD_NAMES[h],
                      **score(D["y"][m], D[h].argmax(1)[m])} for h in HEADS]
    return pd.DataFrame(rows)


def plot_confusion(D, path, h="m"):
    C = D[h].shape[1]
    cm = confusion_matrix(D["y"], D[h].argmax(1), labels=range(C)).astype(float)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(C), yticks=range(C), xlabel="Predicted", ylabel="True",
           title=f"Row-normalised confusion matrix - {HEAD_NAMES[h]}")
    for i in range(C):
        for j in range(C):
            if cm[i, j] > 0:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "#222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(ctx):
    cfg = ctx.config["training"]
    run_dir = f"runs/{cfg['run_name']}"
    best = ctx.find(f"{run_dir}/best.pt")
    if not best:
        raise FileNotFoundError(f"{run_dir}/best.pt not found: run the train stage first.")
    trained_on = ctx.find(f"{run_dir}/split.txt")
    if not trained_on or trained_on.read_text(encoding="utf-8").strip() != ctx.split_digest():
        raise ValueError(f"{best} was not trained on the current split: its test scores would be wrong.")
    _, val_df, test_df, n_classes = load_frames(ctx)
    tokenizer = T5Tokenizer.from_pretrained(cfg["text_model"])
    model = build_model(cfg, n_classes).to("cuda")
    model.load_state_dict(torch.load(best, map_location="cuda"))
    for name, frame in (("val", val_df), ("test", test_df)):
        logits, y, h = predict(model, make_loader(frame, cfg, tokenizer, train=False), "cuda")
        np.savez(ctx.out(f"{run_dir}/logits_{name}.npz"), y=y, has_text=h,
                 sku=frame["sku"].to_numpy().astype(str), **logits)
    D = load_logits(ctx.work_dir / f"{run_dir}/logits_test.npz")
    for name, table in (("summary", summary(D)), ("per_class", per_class(D)), ("by_has_text", by_has_text(D))):
        print(table.round(4))
        table.to_csv(ctx.out(f"{run_dir}/test_{name}.csv"))
    for h in HEADS:
        lo, hi = bootstrap_ci(D["y"], D[h].argmax(1))
        print(f"{HEAD_NAMES[h]:7s} macro-F1 95% CI [{lo:.4f}, {hi:.4f}]")
    plot_confusion(D, ctx.out(f"{run_dir}/confusion_matrix.png"))
    return True

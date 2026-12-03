"""Shared prediction and metric helpers."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

HEADS = ("v", "t", "m")
HEAD_NAMES = {"v": "Visual", "t": "Text", "m": "Concat"}


def score(y, p):
    return {"acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "weighted_f1": f1_score(y, p, average="weighted")}


def load_logits(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}

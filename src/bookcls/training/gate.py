"""Compare fixed heads, max-probability routing and a learned gate trained on val logits."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import HEADS as H, load_logits, score

def probs(D):   return np.stack([softmax(D[h], 1) for h in H], 1)            # [N, 3 kênh, C]
def head_pred(D): return np.stack([D[h].argmax(1) for h in H], 1)            # [N, 3]
def feats(D):
    P = probs(D); mx = P.max(2); ent = -(P * np.log(P + 1e-9)).sum(2)
    return np.concatenate([P.reshape(len(P), -1), mx, ent, D["has_text"][:, None].astype(float)], 1)
def route_label(D):
    """Kênh tốt nhất của mỗi mẫu = kênh gán xác suất cao nhất cho nhãn đúng."""
    P = probs(D)
    pt = np.take_along_axis(P, np.repeat(D["y"][:, None, None], 3, 1), 2)[:, :, 0]
    return pt.argmax(1)
def pick(D, chosen):
    return head_pred(D)[np.arange(len(chosen)), chosen]


def run(ctx):
    run_dir = f"runs/{ctx.config['training']['run_name']}"
    paths = [ctx.find(f"{run_dir}/logits_{s}.npz") for s in ("val", "test")]
    if not all(paths):
        raise FileNotFoundError("logits not found: run the evaluate stage first.")
    V, Te = map(load_logits, paths)
    res = {f"fixed {h.upper()}": (score(V["y"], head_pred(V)[:, i]), score(Te["y"], head_pred(Te)[:, i]))
           for i, h in enumerate(H)}
    best = int(np.argmax([res[f"fixed {h.upper()}"][0]["macro_f1"] for h in H]))   # chosen on val
    res[f"best head on val ({H[best].upper()})"] = res[f"fixed {H[best].upper()}"]
    res["max probability"] = (score(V["y"], pick(V, probs(V).max(2).argmax(1))),
                              score(Te["y"], pick(Te, probs(Te).max(2).argmax(1))))
    # learned gate: fitted on VAL only (train logits are overfitted)
    Xv, Xt, routes = feats(V), feats(Te), route_label(V)
    gate = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    chosen_val = cross_val_predict(gate, Xv, routes, cv=list(folds.split(Xv, V["y"])))
    gate.fit(Xv, routes)
    res["learned gate"] = (score(V["y"], pick(V, chosen_val)), score(Te["y"], pick(Te, gate.predict(Xt))))
    res["oracle (upper bound)"] = tuple({"acc": (head_pred(D) == D["y"][:, None]).any(1).mean()}
                                        for D in (V, Te))
    table = pd.concat({"val": pd.DataFrame({k: v[0] for k, v in res.items()}).T,
                       "test": pd.DataFrame({k: v[1] for k, v in res.items()}).T}, axis=1)
    print(table.round(4).to_string())
    table.to_csv(ctx.out(f"{run_dir}/gate_results.csv"))
    return True

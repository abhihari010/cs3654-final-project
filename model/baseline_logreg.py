"""
Baseline 2: logistic regression.

For each draft slot, predicts the champion from which champions appear elsewhere in the draft. Two versions:
  past: uses only the champions chosen before this slot (what is known during a live draft);
  full: uses all other 19 slots (the same information as the transformer's full-context evaluation).
The input is one yes/no feature per champion ("is this champion already in the draft?") plus which slot is being
predicted. One model is trained on every (game, slot) pair of the training set. The regularization strength C
is chosen on the validation set.

Usage:
  python baseline_logreg.py <past|full> <C>  -> runs/logreg_<mode>_C<C>/ (probs.npz, results.json)
  python baseline_logreg.py select           -> keeps the best C of each version (by validation top-1)
                                                -> results_logreg_past.json, results_logreg_full.json
baseline_logreg_grid.sh runs both steps for a range of C values.
Saved probabilities have shape (20 slots, games, champions), the same layout as train_mlm.py's probs.npz.
"""
import glob
import json
import os
import sys
import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from eval_utils import topk_accuracy

data = np.load("processed.npz", allow_pickle=True)
S = {s: data["sequences"][data["split"] == s] for s in ("train", "val", "test")}
V = len(json.load(open("vocab.json"))["vocab"])
N_SLOTS = 20
KS = (1, 3, 5)


def features(seqs, mode):
    """Rows in slot-major order: row = t * n_games + g. Targets = seqs.T.ravel()."""
    n = len(seqs)
    onehot = np.zeros((n, N_SLOTS, V), dtype=np.float32)
    onehot[np.arange(n)[:, None], np.arange(N_SLOTS)[None, :], seqs] = 1.0  # champ of each slot
    X = np.zeros((N_SLOTS, n, V + N_SLOTS), dtype=np.float32)
    for t in range(N_SLOTS):
        others = onehot[:, :t].sum(1) if mode == "past" else onehot.sum(1) - onehot[:, t]
        X[t, :, :V] = np.minimum(others, 1.0)  # multi-hot ([NONE] may repeat)
        X[t, :, V + t] = 1.0
    return X.reshape(N_SLOTS * n, -1), seqs.T.reshape(-1)


def acc(probs, seqs):
    """Top-k accuracy of slot-major probabilities (20, games, V) against the champions actually chosen."""
    rankings = np.argsort(-probs.reshape(-1, V), axis=1)[:, :max(KS)]
    return {k: float(v) for k, v in topk_accuracy(rankings, seqs.T.reshape(-1), ks=KS).items()}


if sys.argv[1] == "select":
    for mode in ("past", "full"):
        runs = [json.load(open(f)) for f in glob.glob(f"runs/logreg_{mode}_C*/results.json")]
        best = max(runs, key=lambda r: r["val"]["1"])
        best["val_grid"] = {r["C"]: r["val"]["1"] for r in sorted(runs, key=lambda r: r["C"])}
        json.dump(best, open(f"results_logreg_{mode}.json", "w"), indent=2)
        print(mode, "val top-1 by C:", best["val_grid"], "-> C =", best["C"], "test:", best["test"])
    sys.exit()

mode, C = sys.argv[1], float(sys.argv[2])
out = f"runs/logreg_{mode}_C{sys.argv[2]}"
os.makedirs(out, exist_ok=True)
Xtr, ytr = features(S["train"], mode)
t0 = time.time()
clf = LogisticRegression(solver="lbfgs", max_iter=2000, C=C).fit(Xtr, ytr)
res = {"mode": mode, "C": C, "fit_seconds": round(time.time() - t0, 1), "n_iter": int(clf.n_iter_.max())}
probs = {}
for split in ("val", "test"):
    X, _ = features(S[split], mode)
    p = np.zeros((len(X), V), dtype=np.float32)
    p[:, clf.classes_] = clf.predict_proba(X)  # classes never seen in train keep prob 0
    probs[split] = p.reshape(N_SLOTS, len(S[split]), V)
    res[split] = acc(probs[split], S[split])
np.savez_compressed(f"{out}/probs.npz", **probs)
json.dump(res, open(f"{out}/results.json", "w"), indent=2)
print(json.dumps(res))

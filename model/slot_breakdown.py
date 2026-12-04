"""
Per-slot / per-phase test accuracy, no retraining. Reads saved probabilities:
  B bagged ensemble  = mean of runs/p1_bagB_s*/probs.npz   (8 members, average softmax probs)
  E bagged ensemble  = mean of runs/p2_bagE_s*/probs.npz
  LogReg full-context (other 19 slots)   -> full protocol    (C chosen on val, results_logreg_full.json)
  LogReg past-only (slots before t)      -> causal protocol  (C chosen on val, results_logreg_past.json)
  Frequency (per-slot train counts; no context, identical under both protocols)
Writes slot_breakdown.csv.
"""
import csv
import glob
import json
import numpy as np

from eval_utils import write_section

data = np.load("processed.npz", allow_pickle=True)
train, test = (data["sequences"][data["split"] == s] for s in ("train", "test"))
vocab = json.load(open("vocab.json"))
V, COLS = len(vocab["vocab"]), [m["col"] for m in vocab["slot_meta"]]
KS = (1, 3, 5)
GROUPS = [("Ban phase 1 (slots 1-6)", range(0, 6)), ("Pick phase 1 (slots 7-12)", range(6, 12)),
          ("Ban phase 2 (slots 13-16)", range(12, 16)), ("Pick phase 2 (slots 17-20)", range(16, 20)),
          ("All bans", [*range(0, 6), *range(12, 16)]), ("All picks", [*range(6, 12), *range(16, 20)]),
          ("All slots", range(20))]


def ens(pattern, key):
    """Average the 8 members' saved probabilities (probs.npz) for one split/protocol key."""
    files = sorted(glob.glob(pattern))
    assert len(files) == 8, files
    return np.mean([np.load(f)[key] for f in files], axis=0)


def logreg(mode):
    """Saved test probabilities of the logistic regression with the C chosen on validation."""
    C = json.load(open(f"results_logreg_{mode}.json"))["C"]
    return np.load(f"runs/logreg_{mode}_C{C:g}/probs.npz")["test"], C


freq = np.zeros((20, len(test), V), dtype=np.float32)
for t in range(20):
    freq[t] += np.bincount(train[:, t], minlength=V)[None, :]  # same ranking for every game
lr_full, c_full = logreg("full")
lr_past, c_past = logreg("past")
MODELS = {
    "full": [("Frequency", freq), (f"LogReg full-context (C={c_full:g})", lr_full),
             ("B bagged ens", ens("runs/p1_bagB_s*/probs.npz", "test_full")),
             ("E bagged ens", ens("runs/p2_bagE_s*/probs.npz", "test_full"))],
    "causal": [("Frequency", freq), (f"LogReg past-only (C={c_past:g})", lr_past),
               ("B bagged ens", ens("runs/p1_bagB_s*/probs.npz", "test_causal")),
               ("E bagged ens", ens("runs/p2_bagE_s*/probs.npz", "test_causal"))],
}

# hits[k][slot, game] for each model; ties broken by argsort order (stable, lowest id first) as everywhere else
rows, md = [], []
for proto, models in MODELS.items():
    hits = {}
    for name, P in models:
        top = np.argsort(-P, axis=2, kind="stable")[:, :, :max(KS)]  # (20, N, 5)
        hits[name] = {k: (top[:, :, :k] == test.T[:, :, None]).any(2) for k in KS}
    units = [(g, list(s)) for g, s in GROUPS] + [(f"{i + 1:02d} {COLS[i][4:]}", [i]) for i in range(20)]
    title = "Full context" if proto == "full" else "Causal (live draft)"
    md += ["", f"**{title}** (test, 463 games; top-1 / top-3 / top-5 in %)", "",
           "| Slot / group | " + " | ".join(n for n, _ in models) + " |", "|---|" + "---|" * len(models)]
    for unit, slots in units:
        cells = []
        for name, _ in models:
            a = [100 * hits[name][k][slots].mean() for k in KS]
            rows.append({"protocol": proto, "unit": unit, "model": name, "n": len(slots) * len(test),
                         **{f"top{k}": round(x, 2) for k, x in zip(KS, a)}})
            cells.append(" / ".join(f"{x:.1f}" for x in a))
        md.append(f"| {unit} | " + " | ".join(cells) + " |")
        if unit == "All slots":
            md.append("| *per slot:* |" + " |" * len(models))

with open("slot_breakdown.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
write_section("SLOTS", "## Per-slot breakdown (no retraining)\n" + "\n".join(md))
print("\n".join(md))

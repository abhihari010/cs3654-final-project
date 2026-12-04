"""
Out-of-time test on the Worlds 2026 Main Event (72 games in 39 series, October 23 - November 9, 2026).

These games were played after every game in the training data and appear only in raw_match_data_worlds.csv, so
they show how the model does on future games. Nothing is trained or tuned on them. Evaluated: the phase 2 ensemble
and the frequency baseline, the same way as train_mlm.py (one prediction per slot per game). The final model's
Worlds results come from eval_locked.py 7.

Usage:
  python eval_worlds.py   -> results_worlds.json
Needs the phase 2 models (runs/p2_*, from train_ensembles.py).
"""
import json
import numpy as np
import pandas as pd
import torch
from eval_utils import scores_to_topk_accuracy, topk_accuracy, write_section
from recommend import MASK_ID, N_SLOTS, NONE_ID, SLOTS, P2_MEMBERS, VOCAB, load_models  # also chdirs to model/

df = pd.read_csv("../raw_match_data_worlds.csv", dtype={"patch": str})
df = df[df["tournament"] == "Worlds 2026 Main Event"].reset_index(drop=True)
stoi = {t: i for i, t in enumerate(VOCAB)}
cols = [s["col"] for s in SLOTS]
unseen = sorted({c for c in df[cols].values.ravel() if isinstance(c, str) and c not in stoi})
assert not unseen, f"champions not in the training vocab: {unseen}"  # would need a vocab rebuild
seqs = np.array([[stoi[v] if isinstance(v, str) else NONE_ID for v in r] for r in df[cols].values])
targets = seqs.T.reshape(-1)  # slot-major, same order as train_mlm.probs_accuracy

data = np.load("processed.npz", allow_pickle=True)
patches = set(pd.read_csv("../raw_match_data.csv", dtype={"patch": str})["patch"].dropna())
print(f"Worlds 2026 Main Event: {len(df)} games, {df['match_id'].nunique()} matches; "
      f"patches {sorted(df['patch'].unique())} (in training data: {sorted(set(df['patch']) & patches)})")

models = load_models(P2_MEMBERS, locked=False)  # phase 2 ensemble (config E)
seq_t = torch.tensor(seqs)


@torch.no_grad()
def ensemble_probs(causal):
    """Averaged ensemble probabilities for every Worlds game and slot; causal=True also hides later slots."""
    out = []
    for slot in range(N_SLOTS):
        batch = seq_t.clone()
        if causal:
            batch[:, slot:] = MASK_ID
        else:
            batch[:, slot] = MASK_ID
        out.append(np.mean([torch.softmax(m(batch)[:, slot], -1).numpy() for m in models], axis=0))
    return np.stack(out).reshape(-1, len(VOCAB))


train = data["sequences"][data["split"] == "train"]
freq_rank = [np.argsort(-np.bincount(train[:, s], minlength=len(VOCAB))) for s in range(N_SLOTS)]
freq = topk_accuracy([freq_rank[s] for s in range(N_SLOTS) for _ in range(len(seqs))], targets)

res = {
    "n_games": len(df),
    "frequency": freq,
    "E_ensemble_full": scores_to_topk_accuracy(ensemble_probs(False), targets),
    "E_ensemble_causal": scores_to_topk_accuracy(ensemble_probs(True), targets),
}
json.dump(res, open("results_worlds.json", "w"), indent=2)

f = lambda r: " / ".join(f"{100 * r[k]:.1f}" for k in (1, 3, 5))
body = f"""## Out-of-sample: Worlds 2026 Main Event ({len(df)} games, top-1 / top-3 / top-5 in %)

These games come from `../raw_match_data_worlds.csv` and were played after every training game. No model was trained or tuned on them.
In-distribution test numbers (463 games) are shown for comparison.

| Model | Worlds full | Worlds causal | Test full | Test causal |
|---|---|---|---|---|
| Frequency | {f(freq)} | {f(freq)} | 6.0 / 14.7 / 22.1 | 6.0 / 14.7 / 22.1 |
| E bagged ensemble of 8 | {f(res['E_ensemble_full'])} | {f(res['E_ensemble_causal'])} | 30.5 / 52.7 / 64.1 | 16.0 / 33.9 / 46.6 |

With 72 games x 20 slots = 1,440 predictions, one top-1 standard error is at least 1.2 points (more, since slots within a game are correlated)."""
write_section("worlds", body)
print(body)

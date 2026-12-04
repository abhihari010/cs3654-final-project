"""
Fearless filter, evaluated (no retraining).

In a fearless series a champion PICKED in an earlier game of the series can't be picked or banned again.
The data follows this exactly (0 of 46,220 picks reuse one). The filter sets those champions' scores to 0
before ranking, so it is a rule of the format, not something learned or tuned; nothing is chosen on test.

Models: the config E bagged ensemble (same 8 members as recommend.py) and the per-slot frequency baseline
(train counts), each with and without the filter, on the test set (463 games) and on the Worlds 2026 Main Event
(72 games, after all training data). Protocols and targets are identical to train_mlm.py / eval_worlds.py.

  python eval_fearless.py   -> results_fearless.json
"""
import json
import numpy as np
import pandas as pd
import torch
from eval_utils import scores_to_topk_accuracy, write_section
from recommend import MASK_ID, N_SLOTS, NONE_ID, SLOTS, P2_MEMBERS, VOCAB, is_ban, load_models  # also chdirs to model/

stoi = {t: i for i, t in enumerate(VOCAB)}
COLS = [s["col"] for s in SLOTS]
PICK_COLS = [c for slot, c in enumerate(COLS) if not is_ban(slot)]
K = (1, 3, 5)


def locked_sets(raw):
    """game_id -> champion ids picked in earlier games of the same series."""
    out = {}
    for _, g in raw.sort_values(["match_id", "game_in_series"]).groupby("match_id"):
        prev = set()
        for _, r in g.iterrows():
            out[r["game_id"]] = set(prev)
            prev |= {stoi[r[c]] for c in PICK_COLS}
    return out


def encode(df):
    """Encode the 20 draft columns of a DataFrame as champion ids ([NONE] for a skipped ban)."""
    return np.array([[stoi[v] if isinstance(v, str) else NONE_ID for v in r] for r in df[COLS].values])


@torch.no_grad()
def ensemble_probs(models, seqs, causal):
    """(slots, games, vocab), same masking as eval_worlds.py."""
    seq_t, out = torch.tensor(seqs), []
    for slot in range(N_SLOTS):
        batch = seq_t.clone()
        if causal:
            batch[:, slot:] = MASK_ID
        else:
            batch[:, slot] = MASK_ID
        out.append(np.mean([torch.softmax(m(batch)[:, slot], -1).numpy() for m in models], axis=0))
    return np.stack(out)


def acc(scores, seqs, sel):
    """Top-k accuracy over the selected games (boolean mask sel), all 20 slots."""
    return scores_to_topk_accuracy(scores[:, sel].reshape(-1, len(VOCAB)), seqs.T[:, sel].reshape(-1))


data = np.load("processed.npz", allow_pickle=True)
train = data["sequences"][data["split"] == "train"]
freq = np.stack([np.bincount(train[:, s], minlength=len(VOCAB)).astype(float) for s in range(N_SLOTS)])
freq += np.arange(len(VOCAB))[::-1] * 1e-9  # deterministic tie-break, as a ranking

raw_all = pd.read_csv("../raw_match_data_worlds.csv", dtype={"patch": str})  # superset of raw_match_data.csv
locked = locked_sets(raw_all)
by_id = raw_all.set_index("game_id")

test_ids = data["game_id"][data["split"] == "test"]
worlds = raw_all[raw_all["tournament"] == "Worlds 2026 Main Event"]
sets = {"test": (data["sequences"][data["split"] == "test"], test_ids),
        "worlds": (encode(worlds), worlds["game_id"].values)}

models = load_models(P2_MEMBERS, locked=False)  # phase 2 ensemble (config E)
res = {}
for name, (seqs, ids) in sets.items():
    mask = np.zeros((len(seqs), len(VOCAB)), bool)
    for i, g in enumerate(ids):
        mask[i, list(locked[g])] = True
    later = by_id.loc[ids, "game_in_series"].values > 1
    r = {"n_games": len(seqs), "n_game2plus": int(later.sum()),
         "mean_locked_game2plus": float(mask[later].sum(1).mean())}
    fq = np.repeat(freq[:, None, :], len(seqs), axis=1)
    variants = {"frequency": fq}
    for causal in (False, True):
        variants[f"E_{'causal' if causal else 'full'}"] = ensemble_probs(models, seqs, causal)
    for v, scores in variants.items():
        filt = scores.copy()
        filt[:, mask] = 0
        for sub, sel in (("all", np.ones(len(seqs), bool)), ("game2plus", later)):
            r[f"{v}_{sub}"] = acc(scores, seqs, sel)
            r[f"{v}_{sub}_filtered"] = acc(filt, seqs, sel)
        top1 = scores.argmax(-1)  # (slots, games)
        r[f"{v}_top1_locked_share"] = float(mask[np.arange(len(seqs))[None, :], top1].mean())
    res[name] = r
json.dump(res, open("results_fearless.json", "w"), indent=2)

f = lambda x: " / ".join(f"{100 * x[str(k)] if str(k) in x else 100 * x[k]:.1f}" for k in K)
lines = ["## Fearless filter (no retraining; top-1 / top-3 / top-5 in %)", "",
         "Champions picked in earlier games of the same series are removed before ranking (the format forbids them;",
         "0 of 46,220 picks in the data reuse one). Same models and protocol as above; nothing selected on test.", "",
         "| Set | Model | Full context | + filter | Causal (live draft) | + filter |", "|---|---|---|---|---|---|"]
for name, label in (("test", "Test (463 games)"), ("worlds", "Worlds 2026 (72 games)")):
    r = res[name]
    lines.append(f"| {label} | Frequency | {f(r['frequency_all'])} | {f(r['frequency_all_filtered'])} | "
                 f"{f(r['frequency_all'])} | {f(r['frequency_all_filtered'])} |")
    lines.append(f"| {label} | E bagged ensemble of 8 | {f(r['E_full_all'])} | **{f(r['E_full_all_filtered'])}** | "
                 f"{f(r['E_causal_all'])} | **{f(r['E_causal_all_filtered'])}** |")
lines += ["", "Games 2+ of a series only (game 1 is unchanged by construction):", "",
          "| Set | Games 2+ | Locked champions (mean) | E full | + filter | E causal | + filter |", "|---|---|---|---|---|---|---|"]
for name, label in (("test", "Test"), ("worlds", "Worlds 2026")):
    r = res[name]
    lines.append(f"| {label} | {r['n_game2plus']} of {r['n_games']} | {r['mean_locked_game2plus']:.1f} | "
                 f"{f(r['E_full_game2plus'])} | {f(r['E_full_game2plus_filtered'])} | "
                 f"{f(r['E_causal_game2plus'])} | {f(r['E_causal_game2plus_filtered'])} |")
lines += ["", "Share of the unfiltered E ensemble's top-1 suggestions that are locked champions: "
          + "; ".join(f"{name} full {100 * res[name]['E_full_top1_locked_share']:.1f}%, causal "
                      f"{100 * res[name]['E_causal_top1_locked_share']:.1f}%" for name in res) + "."]
write_section("fearless", "\n".join(lines))
print("\n".join(lines))

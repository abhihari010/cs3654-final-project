"""
Does feeding earlier games of the series into the model beat just filtering them out?

Compares the phase 5 ensemble (config E bagged, earlier-game picks as input; train_locked.py) with the phase 2
ensemble (same config without that input), both with and without the fearless filter, on test (from the members'
saved probs.npz) and on the Worlds 2026 Main Event (computed here). Phase 2 numbers come from eval_fearless.py.
The fair comparison is filtered vs filtered: the filter is free, so the new input has to add something beyond it.

  python eval_locked.py     -> phase 5: results_locked.json
  python eval_locked.py 6   -> phase 6 (phase 5 trained longer, train_locked_long.py): results_locked_p6.json
  python eval_locked.py 7|8 -> phases 7/8 (train_final.py): results_locked_p7|8.json  (7 = the final model)
If the members' saved probs.npz files are missing (they are not committed), test probabilities are computed from
the checkpoints instead, so `python eval_locked.py 7` works on a fresh clone and reproduces the README numbers.
Phases 5/6 were trained on locked.npz, where earlier-game picks are credited via blue_team/red_team (the MAP side);
phases 7/8 on locked_v2.npz, credited to the team in the draft columns (build_locked.py v2). Each phase is evaluated
on Worlds the way it was trained.
"""
import glob
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from eval_utils import scores_to_topk_accuracy, write_section
from recommend import MASK_ID, N_SLOTS, NONE_ID, SLOTS, VOCAB, is_ban, load_models, with_draft_teams  # also chdirs to model/

GAME1_NOTE = ('Game 1 of a series only (180 test games, earlier-game input empty; computed separately from the checkpoints): phase 2 full 39.7 / 63.1 / 73.3, causal 19.8 / 41.3 / 55.4; phase 5 full 44.1 / 66.0 / 75.4, causal 21.5 / 43.2 / 56.8. The model sees exactly the same input as phase 2 here, so this part of the gain is a training effect (game 2+ examples no longer carry unexplained gaps where locked champions are missing) or seed/bootstrap noise, not extra information.')
PHASE = sys.argv[1] if len(sys.argv) > 1 else "5"
PREFIX, SECTION, OUT_JSON = {"5": ("runs/p5_bagE_locked_s", "locked", "results_locked.json"),
                             "6": ("runs/p6_bagE_locked_long_s", "locked_p6", "results_locked_p6.json"),
                             "7": ("runs/p7_bagE_lockedv2_long_s", "locked_p7", "results_locked_p7.json"),
                             "8": ("runs/p8_bagE_lockedv2_roles_long_s", "locked_p8", "results_locked_p8.json")}[PHASE]
V2 = PHASE in ("7", "8")
NAME = f"Phase {PHASE}"
MEMBERS = sorted(glob.glob(f"{PREFIX}[0-9]"), key=lambda d: int(d[-1]))
assert len(MEMBERS) == 8, MEMBERS
stoi = {t: i for i, t in enumerate(VOCAB)}
COLS = [s["col"] for s in SLOTS]
PICK_COLS = [c for slot, c in enumerate(COLS) if not is_ban(slot)]


def acc(scores, seqs, sel):
    """Top-k accuracy over the selected games (boolean mask sel), all 20 slots."""
    return scores_to_topk_accuracy(scores[:, sel].reshape(-1, len(VOCAB)), seqs.T[:, sel].reshape(-1))


def evaluate(probs, seqs, lk_ids, lk_side, later):
    """Accuracy with and without the fearless filter (earlier-game champions zeroed out), on all games
    and on game 2+ of a series, plus how often the unfiltered top-1 is an illegal earlier-game champion."""
    mask = np.zeros((len(seqs), len(VOCAB)), bool)
    for i in range(len(seqs)):
        mask[i, lk_ids[i][lk_side[i] > 0]] = True
    r = {}
    for proto, p in probs.items():
        f = p.copy()
        f[:, mask] = 0
        for sub, sel in (("all", np.ones(len(seqs), bool)), ("game2plus", later)):
            r[f"E_{proto}_{sub}"] = acc(p, seqs, sel)
            r[f"E_{proto}_{sub}_filtered"] = acc(f, seqs, sel)
        r[f"E_{proto}_top1_locked_share"] = float(mask[np.arange(len(seqs))[None, :], p.argmax(-1)].mean())
    return r


models = load_models(MEMBERS, locked=True)


@torch.no_grad()
def ensemble_probs(seqs, lk_ids, lk_sides, causal):
    """Averaged ensemble probabilities for every game and slot (slot-major); causal=True also hides later slots.
    Games are batched by how many earlier-game champions they have, so no padding is needed."""
    counts = (lk_sides > 0).sum(1)
    out = np.zeros((N_SLOTS, len(seqs), len(VOCAB)), dtype=np.float32)
    for c in np.unique(counts):
        rows = np.flatnonzero(counts == c)
        seq_t, li, ls = torch.tensor(seqs[rows]), torch.tensor(lk_ids[rows, :c]), torch.tensor(lk_sides[rows, :c])
        for slot in range(N_SLOTS):
            b = seq_t.clone()
            if causal:
                b[:, slot:] = MASK_ID
            else:
                b[:, slot] = MASK_ID
            out[slot, rows] = np.mean([torch.softmax(m(b, li, ls)[:, slot], -1).numpy() for m in models], axis=0)
    return out


# --- test set: saved member probabilities if present, else computed from the checkpoints ----------------------
data = np.load("processed.npz", allow_pickle=True)
lk = np.load("locked_v2.npz" if V2 else "locked.npz")
te = data["split"] == "test"
test_seqs, test_ids, test_sides = data["sequences"][te], lk["locked_ids"][te], lk["locked_side"][te]
if all(os.path.exists(f"{d}/probs.npz") for d in MEMBERS):
    members = [np.load(f"{d}/probs.npz") for d in MEMBERS]
    test_probs = {p: np.mean([m[f"test_{p}"] for m in members], axis=0) for p in ("full", "causal")}
else:
    test_probs = {p: ensemble_probs(test_seqs, test_ids, test_sides, p == "causal") for p in ("full", "causal")}
res = {"members": MEMBERS, "test": evaluate(test_probs, test_seqs, test_ids, test_sides, lk["n_locked"][te] > 0)}

# --- Worlds 2026: build earlier-game tokens the same way as build_locked.py, then run the models --------------
raw = pd.read_csv("../raw_match_data_worlds.csv", dtype={"patch": str})
worlds = raw[raw["tournament"] == "Worlds 2026 Main Event"].sort_values(["match_id", "game_in_series"])
if V2:  # credit earlier picks to the team in the draft columns, as in locked_v2.npz
    worlds = with_draft_teams(worlds).assign(blue_team=lambda d: d.first_team, red_team=lambda d: d.second_team)
seqs, ids, sides = [], [], []
for _, g in worlds.groupby("match_id", sort=False):
    earlier = []
    for _, r in g.iterrows():
        seqs.append([stoi[v] if isinstance(v, str) else NONE_ID for v in r[COLS]])
        ids.append([c for c, _ in earlier] + [0] * (40 - len(earlier)))
        sides.append([1 if t == r["blue_team"] else 2 for _, t in earlier] + [0] * (40 - len(earlier)))
        earlier += [(stoi[r[c]], r["blue_team"] if "_blue_" in c else r["red_team"]) for c in PICK_COLS]
w_seqs, w_ids, w_sides = np.array(seqs), np.array(ids), np.array(sides)
res["worlds"] = evaluate({p: ensemble_probs(w_seqs, w_ids, w_sides, p == "causal") for p in ("full", "causal")},
                         w_seqs, w_ids, w_sides, (w_sides > 0).any(1))
json.dump(res, open(OUT_JSON, "w"), indent=2)

# --- report ---------------------------------------------------------------------------------------------------
old = json.load(open("results_fearless.json"))
f = lambda x: " / ".join(f"{100 * x[str(k)] if str(k) in x else 100 * x[k]:.1f}" for k in (1, 3, 5))
lines = [f"## Earlier games as model input ({NAME.lower()}) vs the fearless filter alone (top-1 / top-3 / top-5 in %)", "",
         f"{NAME} = config E bagged ensemble of 8 with the champions picked in earlier games of the series as extra",
         "input tokens (`LOCKED=1`)" + (", trained with a 200-epoch cap instead of 100" if PHASE == "6" else "") + "; identical config, seeds, bootstrap and split to phase 2. Filtered = locked champions",
         "removed before ranking. The fair comparison is the two filtered rows.", "",
         "| Set | Model | Full context | Causal (live draft) |", "|---|---|---|---|"]
for s, label in (("test", "Test (463)"), ("worlds", "Worlds 2026 (72)")):
    o, n = old[s], res[s]
    lines += [f"| {label} | Phase 2 (no input), unfiltered | {f(o['E_full_all'])} | {f(o['E_causal_all'])} |",
              f"| {label} | Phase 2 (no input) + filter | {f(o['E_full_all_filtered'])} | {f(o['E_causal_all_filtered'])} |",
              f"| {label} | {NAME} (earlier games as input), unfiltered | {f(n['E_full_all'])} | {f(n['E_causal_all'])} |",
              f"| {label} | **{NAME} (earlier games as input) + filter** | **{f(n['E_full_all_filtered'])}** | **{f(n['E_causal_all_filtered'])}** |"]
lines += ["", "Games 2+ of a series only, with the filter:", "",
          f"| Set | Phase 2 + filter, full | {NAME} + filter, full | Phase 2 + filter, causal | {NAME} + filter, causal |",
          "|---|---|---|---|---|"]
for s, label in (("test", "Test"), ("worlds", "Worlds 2026")):
    o, n = old[s], res[s]
    lines.append(f"| {label} | {f(o['E_full_game2plus_filtered'])} | {f(n['E_full_game2plus_filtered'])} | "
                 f"{f(o['E_causal_game2plus_filtered'])} | {f(n['E_causal_game2plus_filtered'])} |")
lines += ["", "Unfiltered top-1 suggestions that are locked champions: " + "; ".join(
    f"{s} phase 2 {100 * old[s]['E_causal_top1_locked_share']:.1f}% vs {NAME.lower()} {100 * res[s]['E_causal_top1_locked_share']:.1f}% (causal)"
    for s in ("test", "worlds")) + "."] + (["", GAME1_NOTE] if PHASE == "5" else [])
write_section(SECTION, "\n".join(lines))
print("\n".join(lines))

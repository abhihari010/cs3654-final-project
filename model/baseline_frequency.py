"""
Baseline 1: frequency-based recommender.

For each of the 20 draft slots (e.g. "blue_ban1", "red_pick3"), rank
champions by how often they were picked/banned in that exact slot in the
TRAINING games. At test time, predicting slot s always returns that same
training-derived ranking, regardless of what's happened in the draft so far.
This is the "most common champion for the current phase and side" baseline
described in the proposal.
"""
import json
import numpy as np
from eval_utils import topk_accuracy

data = np.load("processed.npz", allow_pickle=True)
sequences = data["sequences"]  # (605, 20)
split = data["split"]

with open("vocab.json") as f:
    vocab = json.load(f)
V = len(vocab["vocab"])
none_id = vocab["none_id"]

train_seq = sequences[split == "train"]
test_seq = sequences[split == "test"]

n_slots = sequences.shape[1]

# per-slot ranking of champion ids by training frequency (most common first)
slot_rankings = []
for slot in range(n_slots):
    counts = np.zeros(V, dtype=np.int64)
    vals, cnts = np.unique(train_seq[:, slot], return_counts=True)
    counts[vals] = cnts
    ranking = np.argsort(-counts)  # full ranking, most frequent first
    slot_rankings.append(ranking)

# evaluate on test set: for each game, for each slot, is the true champ in top-k
all_rankings = []
all_targets = []
for slot in range(n_slots):
    ranking = slot_rankings[slot]
    for val in test_seq[:, slot]:
        all_rankings.append(ranking)
        all_targets.append(val)

acc = topk_accuracy(all_rankings, all_targets, ks=(1, 3, 5))

print("Frequency baseline (per-slot most-common-champion), test set:")
for k, a in acc.items():
    print(f"  top-{k}: {a:.3f}")

# also report excluding the two [NONE] (skipped-ban) ground-truth slots,
# since those are a trivial 2/605*... edge case, not a real recommendation target
mask = np.array(all_targets) != none_id
acc_no_none = topk_accuracy(
    [r for r, m in zip(all_rankings, mask) if m],
    [t for t, m in zip(all_targets, mask) if m],
    ks=(1, 3, 5),
)
print("\nSame, excluding skipped-ban ([NONE]) targets:")
for k, a in acc_no_none.items():
    print(f"  top-{k}: {a:.3f}")

with open("results_frequency.json", "w") as f:
    json.dump({"all": acc, "excl_none": acc_no_none, "n_test_games": int(len(test_seq))}, f, indent=2)

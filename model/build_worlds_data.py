"""
Side experiment (phase 4): a copy of processed.npz with the 72 Worlds 2026 games added to the training set, to
see whether training on the newest games helps. Existing games, the vocabulary and the validation and test sets
(same games, same order) are unchanged, so results stay comparable with phase 2.

Usage:
  python build_worlds_data.py   -> processed_worlds.npz   (then: python train_with_worlds.py)
"""
import json
import numpy as np
import pandas as pd

V = json.load(open("vocab.json"))
stoi, cols, none_id = V["stoi"], [s["col"] for s in V["slot_meta"]], V["none_id"]

df = pd.read_csv("../raw_match_data_worlds.csv", dtype={"patch": str})
df = df[df["tournament"] == "Worlds 2026 Main Event"].reset_index(drop=True)
old = dict(np.load("processed.npz", allow_pickle=True))
assert not set(df["game_id"]) & set(old["game_id"]), "Worlds games already in processed.npz"
assert not set(df["match_id"]) & set(old["match_id"])
unseen = sorted({c for c in df[cols].values.ravel() if isinstance(c, str) and c not in stoi})
assert not unseen, f"champions not in vocab: {unseen}"

n = len(df)
new = {
    "sequences": np.array([[stoi[v] if isinstance(v, str) else none_id for v in r] for r in df[cols].values], dtype=np.int64),
    "split": np.array(["train"] * n),
    "patch": df["patch"].astype(str).values,
    "league": df["league"].astype(str).values,
    "game_id": df["game_id"].astype(str).values,
    "match_id": df["match_id"].astype(str).values,
    "blue_team_ids": np.zeros(n, dtype=np.int64),
    "red_team_ids": np.zeros(n, dtype=np.int64),
    "patch_ids": np.zeros(n, dtype=np.int64),
}
assert set(new) == set(old), set(old) ^ set(new)
out = {k: np.concatenate([old[k], new[k].astype(old[k].dtype)]) for k in old}
np.savez("processed_worlds.npz", **out)

for s in ("train", "val", "test"):
    print(f"{s}: {(old['split'] == s).sum()} -> {(out['split'] == s).sum()} games")
for s in ("val", "test"):
    assert np.array_equal(old["sequences"][old["split"] == s], out["sequences"][out["split"] == s])
print("val/test identical to processed.npz; saved processed_worlds.npz")

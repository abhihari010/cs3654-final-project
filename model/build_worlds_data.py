"""
processed.npz + the 72 Worlds 2026 Main Event games (from "../raw_match_data_worlds.csv"), all added to TRAIN.

Every existing row, split label and the vocab are unchanged; the new rows are appended at the end, so the
val and test sets (and their order) are byte-identical to processed.npz and results stay comparable.
Team/patch ids for the new rows are 0 ([UNK]): config E trains with USE_CONTEXT=0, so they are unused.

  python build_worlds_data.py   -> processed_worlds.npz   (train with DATA=processed_worlds.npz)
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

"""
Per-champion role prior for ROLES=1 (train_mlm.py): for every vocabulary token, the share of its TRAIN-split games
it was played Top / Jungle / Mid / Bot / Support (../roles_raw.csv from pull_roles.py). Val/test/Worlds games are
not used, and the prior is fixed per champion, so it is known during any draft and has no per-game leak (the role a
champion is actually played in is only known after the draft). [NONE], [MASK] and champions never picked in train
get zeros.

  python build_roles.py   -> role_prior.npy (V, 5) float32, columns in ROLES order
"""
import json
import numpy as np
import pandas as pd

ROLES = ["Top", "Jungle", "Mid", "Bot", "Support"]
V = json.load(open("vocab.json"))
stoi = V["stoi"]
data = np.load("processed.npz", allow_pickle=True)
train_games = set(data["game_id"][data["split"] == "train"])

rr = pd.read_csv("../roles_raw.csv")
rr = rr[rr.game_id.isin(train_games)]
counts = pd.crosstab(rr.champion, rr.role).reindex(columns=ROLES, fill_value=0)
prior = np.zeros((len(V["vocab"]), len(ROLES)), dtype=np.float32)
for champ, row in counts.iterrows():
    prior[stoi[champ]] = row.values / row.values.sum()
np.save("role_prior.npy", prior)

n_train = len(train_games)
print(f"role_prior.npy: {len(counts)} champions from {rr.game_id.nunique()} of {n_train} train games; "
      f"{int((prior.sum(1) == 0).sum()) - 2} champions never picked in train (zeros)")
flex = pd.DataFrame(prior, index=V["vocab"], columns=ROLES)
flex = flex[flex.sum(axis=1) > 0]
print("most role-flexible (max share):")
print(flex.assign(max_share=flex.max(axis=1)).sort_values("max_share").head(6).round(2).to_string())

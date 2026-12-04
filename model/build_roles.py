"""
Role experiment (phase 8): for each champion, the share of its training-set games in which it was played in each
role (Top / Jungle / Mid / Bot / Support), from roles_raw.csv. With ROLES=1, train_mlm.py adds these five numbers
to the champion's input. Only training games are used and the values are fixed per champion, so this is
information available during any draft (the role a champion will actually play is only known after the draft).
[NONE], [MASK] and champions never picked in training get zeros.

Usage:
  python build_roles.py   -> role_prior.npy (one row of 5 role shares per vocabulary entry)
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

"""
Earlier-game picks of the same series, per game, aligned row-for-row with processed.npz (model input for LOCKED=1).

In a fearless series every champion PICKED in an earlier game is locked for the rest of the series. For each game
we list those champions (up to 10 per earlier game, so at most 40) and which of THIS game's teams picked them:
side 1 = the team on blue in this game, 2 = the team on red, 0 = padding. Teams swap sides between games, so
the side is taken from the team name, not from the earlier game's side.

  python build_locked.py      -> locked.npz {locked_ids (N, 40), locked_side (N, 40), n_locked (N,)}   (phases 5, 6)
  python build_locked.py v2   -> locked_v2.npz, same layout, with each draft column's team taken from
                                 ../roles_raw.csv (pull_roles.py) instead of blue_team/red_team

Why v2: since 2026 ("First Selection") the team that drafts first is not always on the blue map side. The draft
columns follow draft order ("blue" = the team that bans and picks first), but blue_team/red_team follow the map
side, so in 1,521 games (64% of 2026, none of 2025) the names belong to the other columns. That mislabels 18% of
the side tokens in locked.npz. v2 uses the team that actually picked each champion (Leaguepedia scoreboard).
"""
import sys
import json
import numpy as np
import pandas as pd

MAX_LOCKED = 40
V = json.load(open("vocab.json"))
stoi, cols = V["stoi"], [s["col"] for s in V["slot_meta"]]
pick_cols = [c for c in cols if "_pick" in c]

data = np.load("processed.npz", allow_pickle=True)
raw = pd.read_csv("../raw_match_data_worlds.csv", dtype={"patch": str})  # superset of raw_match_data.csv
raw = raw.sort_values(["match_id", "game_in_series"])
V2 = sys.argv[1:] == ["v2"]
OUT = "locked_v2.npz" if V2 else "locked.npz"
if V2:  # team of each draft side, from the champions it picked
    rr = pd.read_csv("../roles_raw.csv").drop_duplicates(["game_id", "draft_side"]).set_index(["game_id", "draft_side"]).team
    raw["blue_team"] = [rr[(g, "blue")] for g in raw.game_id]  # blue/red = DRAFT side from here on
    raw["red_team"] = [rr[(g, "red")] for g in raw.game_id]

entries, unmatched = {}, 0
for _, g in raw.groupby("match_id"):
    earlier = []  # (champion id, team name that picked it)
    for _, r in g.iterrows():
        ids, sides = [], []
        for champ, team in earlier:
            side = 1 if team == r["blue_team"] else 2 if team == r["red_team"] else 0
            unmatched += side == 0
            ids.append(champ)
            sides.append(side or 1)  # name mismatch (never seen in practice): keep the lock, guess the side
        entries[r["game_id"]] = (ids, sides)
        earlier += [(stoi[r[c]], r["blue_team"] if "_blue_" in c else r["red_team"]) for c in pick_cols]

n = len(data["game_id"])
locked_ids = np.zeros((n, MAX_LOCKED), dtype=np.int64)
locked_side = np.zeros((n, MAX_LOCKED), dtype=np.int64)
n_locked = np.zeros(n, dtype=np.int64)
for i, gid in enumerate(data["game_id"]):
    ids, sides = entries[gid]
    assert len(ids) <= MAX_LOCKED, (gid, len(ids))
    locked_ids[i, :len(ids)], locked_side[i, :len(ids)], n_locked[i] = ids, sides, len(ids)
    assert not set(ids) & set(data["sequences"][i][[c in pick_cols for c in cols]].tolist()), gid  # fearless holds

np.savez(OUT, locked_ids=locked_ids, locked_side=locked_side, n_locked=n_locked)
print(f"{OUT}: games {n}; locked count -> games: {dict(zip(*np.unique(n_locked, return_counts=True)))}; "
      f"team-name mismatches {unmatched}")

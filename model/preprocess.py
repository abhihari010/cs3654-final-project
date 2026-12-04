"""
Turns raw_match_data.csv into the dataset the models train on:
  - drops one exhibition event and merges team names that changed over time (sponsor renames);
  - builds the vocabulary: every champion, plus [NONE] (a skipped ban) and [MASK] (a hidden slot);
  - encodes each game's 20 picks and bans, in the order they were made, as champion ids;
  - splits the games 80/10/10 into training, validation and test sets BY SERIES, so the games of one
    best-of-3 or best-of-5 series never end up in different sets.

Usage:
  python preprocess.py   -> processed.npz (the encoded games and their split), vocab.json (champion name <-> id)
"""
import json
import numpy as np
import pandas as pd

RNG_SEED = 3654
np.random.seed(RNG_SEED)

df = pd.read_csv("../raw_match_data.csv", dtype={"patch": str})  # str: keep "26.10" != "26.1"

# out of scope (exhibition event, not in the tier-1/international list)
df = df[df["tournament"] != "Demacia Cup Global Invitational 2026"].reset_index(drop=True)

# one name per org: case variant + sponsor renames (sequential date ranges,
# same league, never played each other -- checked before merging)
TEAM_NAME_MAP = {
    "Dplus KIA": "Dplus Kia",
    "BRION": "HANJIN BRION",
    "OKSavingsBank BRION": "HANJIN BRION",
    "DRX": "Kiwoom DRX",
    "DN Freecs": "DN SOOPers",
}
df["blue_team"] = df["blue_team"].replace(TEAM_NAME_MAP)
df["red_team"] = df["red_team"].replace(TEAM_NAME_MAP)
with open("team_name_map.json", "w") as f:
    json.dump(TEAM_NAME_MAP, f, indent=2)
print("Team name map:", TEAM_NAME_MAP)
print(f"Games after filtering: {len(df)}, missing patch: {df['patch'].isna().sum()} (-> [UNK])")

DRAFT_COLS = sorted(
    [c for c in df.columns if c.startswith("d") and c[1:3].isdigit()],
    key=lambda c: int(c[1:3]),
)
assert len(DRAFT_COLS) == 20, f"expected 20 draft slots, got {len(DRAFT_COLS)}"

NONE_TOKEN = "[NONE]"   # skipped ban
MASK_TOKEN = "[MASK]"   # hidden slot the model has to fill in during training

# --- build vocab -----------------------------------------------------------
champs = pd.unique(df[DRAFT_COLS].values.ravel())
champs = sorted([c for c in champs if isinstance(c, str)])  # drops NaN
vocab = [NONE_TOKEN, MASK_TOKEN] + champs
stoi = {tok: i for i, tok in enumerate(vocab)}
itos = {i: tok for tok, i in stoi.items()}

print(f"Vocab size: {len(vocab)} ({len(champs)} champions + 2 special tokens)")

# --- encode sequences --------------------------------------------------------
def encode_row(row):
    """One game's 20 draft columns -> 20 champion ids ([NONE] for a skipped ban)."""
    ids = []
    for col in DRAFT_COLS:
        v = row[col]
        if not isinstance(v, str):  # NaN -> skipped ban
            ids.append(stoi[NONE_TOKEN])
        else:
            ids.append(stoi[v])
    return ids

sequences = np.array([encode_row(r) for _, r in df.iterrows()], dtype=np.int64)
print(f"Sequences shape: {sequences.shape}")

# --- split by match_id (avoid leaking Bo3/Bo5 games across splits) ---------
match_ids = np.array(df["match_id"].unique().tolist(), dtype=object)
np.random.shuffle(match_ids)
n = len(match_ids)
n_train = int(n * 0.8)
n_val = int(n * 0.1)
train_matches = set(match_ids[:n_train])
val_matches = set(match_ids[n_train:n_train + n_val])
test_matches = set(match_ids[n_train + n_val:])

split = np.array([
    "train" if m in train_matches else ("val" if m in val_matches else "test")
    for m in df["match_id"]
])

for s in ("train", "val", "test"):
    print(f"  {s}: {(split == s).sum()} games")

# --- team / patch vocab for train_mlm.py's USE_CONTEXT conditioning -----------
# built from TRAIN games only; anything unseen (or a missing patch) -> [UNK]
UNK_TOKEN = "[UNK]"
tr = df[split == "train"]
team_vocab = [UNK_TOKEN] + sorted(set(tr["blue_team"]) | set(tr["red_team"]))
patch_vocab = [UNK_TOKEN] + sorted(tr["patch"].dropna().unique())
team_stoi = {t: i for i, t in enumerate(team_vocab)}
patch_stoi = {p: i for i, p in enumerate(patch_vocab)}
print(f"Teams: {len(team_vocab) - 1}, patches: {len(patch_vocab) - 1} (train only)")
for s in ("val", "test"):
    m = split == s
    unk_t = (~df.loc[m, "blue_team"].isin(team_stoi)).sum() + (~df.loc[m, "red_team"].isin(team_stoi)).sum()
    unk_p = (~df.loc[m, "patch"].isin(patch_stoi)).sum()
    print(f"  {s}: [UNK] team slots {unk_t}, [UNK] patches {unk_p}")

# --- slot metadata (which side/phase each column is) ------------------------
slot_meta = []
for col in DRAFT_COLS:
    name = col.split("_", 1)[1]  # e.g. "blue_ban1"
    side, phase = name.split("_")[0], name.split("_")[1]
    slot_meta.append({"col": col, "side": side, "phase": phase})

np.savez(
    "processed.npz",
    sequences=sequences,
    split=split,
    patch=df["patch"].astype(str).values,
    league=df["league"].astype(str).values,
    game_id=df["game_id"].astype(str).values,
    match_id=df["match_id"].astype(str).values,
    blue_team_ids=df["blue_team"].map(team_stoi).fillna(0).values.astype(np.int64),  # 0 = [UNK]
    red_team_ids=df["red_team"].map(team_stoi).fillna(0).values.astype(np.int64),
    patch_ids=df["patch"].map(patch_stoi).fillna(0).values.astype(np.int64),
)

with open("vocab.json", "w") as f:
    json.dump({
        "vocab": vocab,
        "stoi": stoi,
        "none_token": NONE_TOKEN,
        "mask_token": MASK_TOKEN,
        "none_id": stoi[NONE_TOKEN],
        "mask_id": stoi[MASK_TOKEN],
        "draft_cols": DRAFT_COLS,
        "slot_meta": slot_meta,
        "team_vocab": team_vocab,
        "team_stoi": team_stoi,
        "patch_vocab": patch_vocab,
        "patch_stoi": patch_stoi,
    }, f, indent=2)

print("\nSaved processed.npz and vocab.json")
print("Sample encoded game (row 0):")
print(list(zip(DRAFT_COLS, sequences[0])))

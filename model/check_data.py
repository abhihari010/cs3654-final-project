"""
Sanity checks on raw_match_data.csv, run before any training. Prints the number of games, duplicate games,
missing values, every champion name (to spot spelling variants), games per league and tournament, the date and
patch ranges, and any draft where a champion appears twice. Nothing is written.

Usage:
  python check_data.py
"""
import pandas as pd

pd.set_option("display.width", 200, "display.max_rows", 200)
df = pd.read_csv("../raw_match_data.csv", dtype={"patch": str})
DRAFT_COLS = sorted([c for c in df.columns if c.startswith("d") and c[1:3].isdigit()], key=lambda c: int(c[1:3]))

print(f"rows={len(df)} cols={df.shape[1]}  draft cols={len(DRAFT_COLS)}")
print("columns:", list(df.columns))
print(f"duplicate game_id: {df['game_id'].duplicated().sum()}")
print(f"unique match_id: {df['match_id'].nunique()}")

print("\nNaN per non-draft column:")
print(df.drop(columns=DRAFT_COLS).isna().sum()[lambda s: s > 0].to_string() or "  none")
print("\nNaN per draft column:")
print(df[DRAFT_COLS].isna().sum().to_string())

champs = pd.unique(df[DRAFT_COLS].values.ravel())
champs = sorted(c for c in champs if isinstance(c, str))
print(f"\nunique champions: {len(champs)}")
print("champion names (check for typos/variants):", champs)

print("\ngames per league:\n" + df["league"].value_counts().to_string())
print("\ngames per tournament:\n" + df["tournament"].value_counts().to_string())
print(f"\ndate range: {df['date_utc'].min()} -> {df['date_utc'].max()}")
patches = sorted(df["patch"].dropna().unique())  # plain string sort: some patches are non-numeric
print(f"patch range: {patches[0]} -> {patches[-1]}  ({len(patches)} patches)")
print("patches:", patches)
print("\nfearless value counts:\n" + df["fearless"].value_counts(dropna=False).to_string())
print("\nblue_win value counts:\n" + df["blue_win"].value_counts(dropna=False).to_string())
print("game_in_series value counts:\n" + df["game_in_series"].value_counts(dropna=False).sort_index().to_string())

# same champion twice in one draft
dups = []
for _, r in df.iterrows():
    vals = [v for v in r[DRAFT_COLS] if isinstance(v, str)]
    if len(vals) != len(set(vals)):
        dups.append((r["game_id"], sorted({v for v in vals if vals.count(v) > 1})))
print(f"\ngames with a repeated champion in one draft: {len(dups)}")
for g, c in dups[:20]:
    print("  ", g, c)

# games whose NaNs land on pick slots (only bans should ever be skipped)
pick_cols = [c for c in DRAFT_COLS if "pick" in c]
print(f"\ngames with NaN in a PICK slot: {df[pick_cols].isna().any(axis=1).sum()}")
print(f"games with any skipped ban: {df[DRAFT_COLS].isna().any(axis=1).sum()}")

# teams
teams = pd.concat([df["blue_team"], df["red_team"]])
print(f"\nunique teams: {teams.nunique()}, games per team: median {teams.value_counts().median():.0f}, min {teams.value_counts().min()}")
print(f"blue_team == red_team rows: {(df['blue_team'] == df['red_team']).sum()}")
print(f"winner not in (blue,red): {(~((df['winner'] == df['blue_team']) | (df['winner'] == df['red_team']))).sum()}")

# matches: same match_id spanning multiple tournaments/dates or team pairs
g = df.groupby("match_id")
print(f"match_ids spanning >1 tournament: {(g['tournament'].nunique() > 1).sum()}")
pair = df.apply(lambda r: frozenset((r['blue_team'], r['red_team'])), axis=1)
print(f"match_ids with >1 team pairing: {(pair.groupby(df['match_id']).nunique() > 1).sum()}")
print(f"games per match: {g.size().value_counts().sort_index().to_dict()}")
print(f"duplicate (match_id, game_in_series): {df.duplicated(['match_id', 'game_in_series']).sum()}")
# exact duplicate drafts (same 20 tokens, different game_id) would leak across splits
print(f"exact duplicate draft sequences: {df[DRAFT_COLS].astype(str).duplicated().sum()}")

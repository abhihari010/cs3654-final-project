"""
Downloads professional draft data from Leaguepedia (the League of Legends esports wiki) through its public query
API, and appends one row per game to leaguepedia_drafts.csv: the teams, date, patch, result and the 20 picks and
bans in the order they were made.

Usage:
  python pull_drafts.py list                 -> list the 2026 tournaments of the LCK, LPL, LEC and LCS
  python pull_drafts.py pull NAME [NAME ..]  -> download those tournaments and append them to the CSV
"""
import json, os, sys, time
import pandas as pd
import requests

API = "https://lol.fandom.com/api.php"
UA = {"User-Agent": "cs3654-draft-research/1.0 (academic LoL draft dataset; Cargo API, 1 req/s)"}
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leaguepedia_drafts.csv")
LEAGUES = ("Tencent LoL Pro League", "LoL Champions Korea",
           "LoL EMEA Championship", "League of Legends Championship Series")


def cargo(**p):
    """Run a Leaguepedia Cargo query, following pagination (500 rows per call) and retrying with backoff."""
    out, offset = [], 0
    while True:
        for attempt in range(8):
            r = requests.get(API, headers=UA, timeout=60, params=dict(
                action="cargoquery", format="json", limit=500, offset=offset, **p)).json()
            if r.get("error", {}).get("code") != "ratelimited":
                break
            print(f"rate limited, waiting {30 * 2 ** attempt}s", flush=True)
            time.sleep(30 * 2 ** attempt)
        if "error" in r:
            raise SystemExit(r["error"])
        rows = [x["title"] for x in r["cargoquery"]]
        out += rows
        time.sleep(1)
        if len(rows) < 500:
            return out
        offset += 500


# Fields pulled for each game.
SIDES = [f"Team{t}{k}{i}" for t in (1, 2) for k in ("Ban", "Pick") for i in range(1, 6)]
FIELDS = ",".join([f"PB.{c}" for c in SIDES] + [
    "PB.GameId", "PB.MatchId", "PB.GameInMatch", "PB.Team1", "PB.Team2",
    "SG.Patch", "SG.Tournament", "SG.DateTime_UTC=DateUTC", "SG.Winner",
    "T.League", "T.Region"])

# draft column -> Cargo field (Team1 = blue), true pick/ban order
ORDER = {
    "d01_blue_ban1": "Team1Ban1", "d02_red_ban1": "Team2Ban1", "d03_blue_ban2": "Team1Ban2",
    "d04_red_ban2": "Team2Ban2", "d05_blue_ban3": "Team1Ban3", "d06_red_ban3": "Team2Ban3",
    "d07_blue_pick1": "Team1Pick1", "d08_red_pick1": "Team2Pick1", "d09_red_pick2": "Team2Pick2",
    "d10_blue_pick2": "Team1Pick2", "d11_blue_pick3": "Team1Pick3", "d12_red_pick3": "Team2Pick3",
    "d13_red_ban4": "Team2Ban4", "d14_blue_ban4": "Team1Ban4", "d15_red_ban5": "Team2Ban5",
    "d16_blue_ban5": "Team1Ban5", "d17_red_pick4": "Team2Pick4", "d18_blue_pick4": "Team1Pick4",
    "d19_blue_pick5": "Team1Pick5", "d20_red_pick5": "Team2Pick5",
}


def to_row(x):
    """Return a CSV row dict, or None if the game is incomplete."""
    if any(not x.get(k) for k in ("GameId", "MatchId", "GameInMatch", "Team1", "Team2", "Patch", "DateUTC")):
        return None
    if x.get("Winner") not in ("1", "2"):
        return None
    for col, f in ORDER.items():
        v = x.get(f)
        if not v or ("pick" in col and v == "None"):
            return None  # missing draft data
    row = {
        "game_id": x["GameId"], "match_id": x["MatchId"], "date_utc": x["DateUTC"],
        "patch": x["Patch"], "league": x["League"], "region": x["Region"],
        "tournament": x["Tournament"], "game_in_series": int(x["GameInMatch"]),
        "blue_team": x["Team1"], "red_team": x["Team2"],
        "winner": x["Team1"] if x["Winner"] == "1" else x["Team2"],
        "blue_win": int(x["Winner"] == "1"),
    }
    # skipped ban "None" -> NaN
    row.update({c: (None if x[f] == "None" else x[f]) for c, f in ORDER.items()})
    return row


def fearless(g):
    """1 if no team picks the same champion twice within the series."""
    seen = {}
    for _, r in g.iterrows():
        for side in ("blue", "red"):
            team = r[f"{side}_team"]
            picks = {r[c] for c in ORDER if c.startswith("d") and f"{side}_pick" in c}
            if seen.setdefault(team, set()) & picks:
                return 0
            seen[team] |= picks
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "list":
        lg = ",".join(f'"{l}"' for l in LEAGUES)
        for t in cargo(tables="Tournaments", fields="Name,OverviewPage,League,DateStart,Date",
                       where=f'Tournaments.Year="2026" AND Tournaments.League IN ({lg})',
                       order_by="Tournaments.League,Tournaments.DateStart"):
            print(t["League"][:12].ljust(13), t["DateStart"], t["Date"], "|", t["Name"], "|", t["OverviewPage"])
        sys.exit()

    names = sys.argv[2:]
    old = pd.read_csv(CSV)
    cols = list(old.columns)
    tn = ",".join(f'"{n}"' for n in names)
    raw = cargo(tables="PicksAndBansS7=PB,ScoreboardGames=SG,Tournaments=T",
                join_on="PB.GameId=SG.GameId,SG.OverviewPage=T.OverviewPage",
                fields=FIELDS, where=f"T.Name IN ({tn})", order_by="SG.DateTime_UTC")
    json.dump(raw, open(CSV.replace("drafts.csv", "raw_spring.json"), "w"), indent=1)
    rows = [r for r in map(to_row, raw) if r]
    print(f"pulled {len(raw)}, complete {len(rows)}, dropped {len(raw) - len(rows)}")
    new = pd.DataFrame(rows)
    new = new.drop_duplicates("game_id")
    new = new[~new.game_id.isin(old.game_id)]
    new = new.sort_values(["date_utc", "game_id"])
    f = new.groupby("match_id").apply(fearless, include_groups=False)
    new["fearless"] = new.match_id.map(f)

    assert set(new.columns) == set(cols), set(new.columns) ^ set(cols)
    new = new[cols]
    out = pd.concat([old, new], ignore_index=True)
    assert out.game_id.is_unique
    picks = [c for c in cols if "_pick" in c]
    assert out[picks].notna().all().all()
    print("new rows by tournament:\n", new.tournament.value_counts().to_string())
    print("fearless in new rows:", new.fearless.value_counts().to_dict())
    print("NaN cells outside picks (new):", new[[c for c in cols if c not in picks]].isna().sum()[lambda s: s > 0].to_dict())
    out.to_csv(CSV, index=False)
    champs = pd.unique(out[list(ORDER)].values.ravel())
    print(f"TOTAL rows {len(out)} | dates {out.date_utc.min()} -> {out.date_utc.max()} | "
          f"unique champions {pd.Series(champs).dropna().nunique()}")

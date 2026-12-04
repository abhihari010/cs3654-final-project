"""
Downloads, for every game in our dataset, which team played each champion and in which role (Top, Jungle, Mid,
Bot, Support), from Leaguepedia's scoreboard tables. Writes roles_raw.csv, one row per player per game.

Every game is checked against our draft data: 10 players, each role once per team, and each team's five champions
equal to its five picks. The team information is used by build_locked.py v2 to credit each earlier-game pick to
the right team; the roles are used by build_roles.py for the role experiment (phase 8). A champion's role is only
known after the game, so the model never sees the role of a champion in the game it is predicting.

Usage:
  python pull_roles.py   -> roles_raw.csv (game_id, team, champion, role, draft_side, map_side)

Requests are paced at about one per second (500 rows each) and retried on errors, to respect the API.
"""
import json
import os
import time
import pandas as pd
import requests

from pull_drafts import API, UA, ORDER

OUT = "roles_raw.csv"
CACHE = "roles_cargo.json"
BATCH = 6  # tournament names per query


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


if __name__ == "__main__":
    games = pd.concat([pd.read_csv(f, dtype={"patch": str}) for f in ("raw_match_data.csv", "raw_match_data_worlds.csv")])
    games = games.drop_duplicates("game_id").set_index("game_id")
    names = sorted(games.tournament.unique())
    print(f"{len(games)} games in {len(names)} tournaments", flush=True)

    rows = json.load(open(CACHE)) if os.path.exists(CACHE) else []
    for i in range(0, len(names) if not rows else 0, BATCH):
        tn = ",".join('"' + n.replace('"', '\\"') + '"' for n in names[i:i + BATCH])
        got = cargo(tables="ScoreboardPlayers=SP,Tournaments=T", join_on="SP.OverviewPage=T.OverviewPage",
                    fields="SP.GameId,SP.Side,SP.Team,SP.Champion,SP.Role", where=f"T.Name IN ({tn})",
                    order_by="SP.GameId,SP.Side,SP.Role")
        rows += got
        print(f"  tournaments {i + 1}-{min(i + BATCH, len(names))}/{len(names)}: {len(got)} rows", flush=True)
    json.dump(rows, open(CACHE, "w"))  # raw Cargo rows; delete to pull again

    df = pd.DataFrame(rows).rename(columns={"GameId": "game_id", "Side": "side", "Team": "team",
                                            "Champion": "champion", "Role": "role"})
    df = df[df.game_id.isin(games.index)].drop_duplicates(["game_id", "side", "champion"])
    df["side"] = df.side.map({"1": "blue", "2": "red"})

    # --- checks against our drafts ---
    # Since 2026 ("First Selection") the team that drafts first is not always on the blue map side. Our draft
    # columns follow DRAFT order ("blue" = the team that bans and picks first), while ScoreboardPlayers.Side is the
    # MAP side. So match by champion (each appears once per game) and keep both: map_side from the scoreboard,
    # draft_side from which of our draft columns the champion is in.
    ok, problems = [], {}
    for gid, g in df.groupby("game_id"):
        r = games.loc[gid]
        draft_side = {r[c]: ("blue" if "_blue_" in c else "red") for c in ORDER if "_pick" in c}
        why = None
        if len(g) != 10:
            why = f"{len(g)} players"
        elif set(g.champion) != set(draft_side):
            why = f"champions differ from draft: {sorted(set(g.champion) ^ set(draft_side))}"
        else:
            for team, t in g.groupby("team"):
                if sorted(t.role) != sorted(["Top", "Jungle", "Mid", "Bot", "Support"]):
                    why = f"{team} roles {sorted(t.role)}"
                elif len({draft_side[c] for c in t.champion}) != 1:
                    why = f"{team}'s champions are split across both draft sides"
        if why:
            problems[gid] = why
        else:
            ok.append(gid)
    df = df[df.game_id.isin(ok)].rename(columns={"side": "map_side"})
    pick_side = {(gid, games.at[gid, c]): ("blue" if "_blue_" in c else "red")
                 for gid in ok for c in ORDER if "_pick" in c}
    df["draft_side"] = [pick_side[k] for k in zip(df.game_id, df.champion)]
    df = df.sort_values(["game_id", "draft_side", "role"])
    df[["game_id", "team", "champion", "role", "draft_side", "map_side"]].to_csv(OUT, index=False)
    flip = df[df.draft_side != df.map_side].game_id.unique()
    print(f"\ngames where the first-drafting team was on the red map side: {len(flip)} "
          f"(by year: {games.loc[flip].date_utc.str[:4].value_counts().to_dict()})")

    missing = games.index.difference(df.game_id.unique().tolist() + list(problems))
    print(f"\n{len(ok)} of {len(games)} games pass all checks -> {OUT} ({len(df)} rows)")
    print(f"{len(missing)} games have no ScoreboardPlayers rows; {len(problems)} fail a check")
    for gid, why in list(problems.items())[:15]:
        print(f"  {gid}: {why}")
    print("\nrole share per champion, most flexible (>= 30 games):")
    share = pd.crosstab(df.champion, df.role)
    share = share[share.sum(axis=1) >= 30]
    flex = (share.div(share.sum(axis=1), axis=0).max(axis=1)).sort_values().head(10)
    print(share.loc[flex.index].assign(main_share=flex.round(2)).to_string())

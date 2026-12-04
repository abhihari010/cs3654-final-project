"""
Web interface for the live-draft recommender: a FastAPI backend around model/recommend.py and a static page.

  python web/server.py            -> http://127.0.0.1:8000

The page keeps the series state (teams, sides, each game's draft) and asks the backend for the next slot's
suggestions. Model and rules are exactly recommend.py's: the phase 7 ensemble reads the champions picked in earlier
games of the series as input, and with fearless on those champions are removed before ranking.

API
  GET  /api/meta        champions (id, name, roles), the 20 draft slots, ids of [NONE] (skipped ban)
  POST /api/recommend   {"draft": [ids so far], "used": [[id, 1|2], ...], "fearless": true, "n": 5}
                        used = champions picked in earlier games; 1 = picked by the team on BLUE in this game,
                        2 = by the team on red. Returns the suggestions for slot len(draft); with "target": id,
                        also that champion's rank (replay: where the model had the pick that was actually made)
  GET  /api/series      Worlds 2026 Main Event series (played after all training data), for replay
  GET  /api/series/{id} one series: each game's draft in draft order, teams, map side, winner
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
import recommend as R  # noqa: E402  (chdirs to model/)

ROLE_ORDER = ["Top", "Jungle", "Mid", "Bot", "Support"]
CHAMPS = [i for i in range(len(R.VOCAB)) if i not in (R.MASK_ID, R.NONE_ID)]
MODELS = R.load_models()


def champion_roles(min_share=0.15):
    """Roles a champion was played in for at least min_share of its games (for the grid's role filter only;
    the model never sees this). Empty until pull_roles.py has written roles_raw.csv."""
    f = ROOT / "roles_raw.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    share = pd.crosstab(df.champion, df.role)
    share = share.div(share.sum(1), axis=0)
    return {c: [r for r in ROLE_ORDER if r in share.columns and share.at[c, r] >= min_share] for c in share.index}


def pretty(slot):
    # "blue ban1" -> "Ban 1". Side is shown by the column: blue = the team that drafts first, which since 2026
    # (First Selection) is not always the team on the blue map side.
    return re.sub(r"(\D)(\d)", r"\1 \2", R.slot_label(slot).split(" ", 1)[1]).capitalize()


ROLES = champion_roles()
META = {
    "champions": sorted(({"id": i, "name": R.VOCAB[i], "roles": ROLES.get(R.VOCAB[i], [])} for i in CHAMPS),
                        key=lambda c: c["name"]),
    "slots": [{"side": s["side"], "ban": R.is_ban(k), "label": pretty(k)} for k, s in enumerate(R.SLOTS)],
    "none_id": R.NONE_ID,
    "roles": ROLE_ORDER,
}

app = FastAPI(title="LoL draft recommender")


@app.middleware("http")
async def no_cache(request, call_next):
    resp = await call_next(request)  # the page is tiny; always revalidate so edits to static/ show up on reload
    resp.headers["Cache-Control"] = "no-cache"
    return resp


def worlds_series():
    """Worlds 2026 Main Event series (never trained on), each game in DRAFT order: first = the team that bans and
    picks first, with the map side it played on (since 2026 First Selection they can differ)."""
    df = pd.read_csv(ROOT / "raw_match_data_worlds.csv", dtype={"patch": str})
    df = R.with_draft_teams(df[df.tournament == R.REPLAY_EVENT]).sort_values(["date_utc", "game_in_series"])
    stoi = {t: i for i, t in enumerate(R.VOCAB)}
    cols = [s["col"] for s in R.SLOTS]
    out = {}
    for mid, g in df.groupby("match_id", sort=False):
        games = [{"first": r.first_team, "second": r.second_team, "first_on": r.first_on,
                  "winner": r.blue_team if int(r.winner) == 1 else r.red_team,  # winner: 1 = blue MAP side
                  "draft": [stoi[v] if isinstance(v, str) else R.NONE_ID for v in r[cols]]} for _, r in g.iterrows()]
        stage = mid.split("_", 1)[1].replace("_", " ")  # "Semifinals 2"
        out[mid] = {"id": mid, "stage": stage, "date": g.date_utc.iloc[0][:10],
                    "teams": sorted({games[0]["first"], games[0]["second"]}), "games": games}
    return out


SERIES = worlds_series()


class Req(BaseModel):
    """Request body of /api/recommend: the draft so far, earlier-game champions and options."""
    draft: list[int] = Field(default_factory=list, max_length=R.N_SLOTS - 1)
    used: list[tuple[int, int]] = Field(default_factory=list, max_length=200)
    fearless: bool = True
    n: int = Field(default=5, ge=1, le=20)
    target: int | None = None  # replay: also return this champion's rank among the legal suggestions


@app.get("/api/meta")
def meta():
    """Champion list, slot labels and other static data the page needs at startup."""
    return META


@app.post("/api/recommend")
def recommend(req: Req):
    """Validate the draft and return the model's top suggestions for the next slot."""
    valid = set(CHAMPS)
    for slot, t in enumerate(req.draft):
        if not (t in valid or (t == R.NONE_ID and R.is_ban(slot))):
            raise HTTPException(400, f"slot {slot + 1}: invalid champion id {t}")
    real = [t for t in req.draft if t != R.NONE_ID]
    if len(real) != len(set(real)):
        raise HTTPException(400, "a champion appears twice in the draft")
    if any(t not in valid or s not in (1, 2) for t, s in req.used):
        raise HTTPException(400, "used must be [champion id, 1|2] pairs")
    used = dict(req.used)
    slot = len(req.draft)
    order, p = R.ranked(MODELS, list(req.draft), used, fearless=req.fearless)
    hit = np.flatnonzero(order == req.target) if req.target is not None else []
    return {"slot": slot, "label": pretty(slot),
            "suggestions": [{"id": int(i), "name": R.VOCAB[i], "prob": float(p[i])} for i in order[:req.n]],
            "target_rank": int(hit[0]) + 1 if len(hit) else None,
            "target_prob": float(p[req.target]) if len(hit) else None}


@app.get("/api/series")
def series_list():
    """The Worlds 2026 series available for replay."""
    return [{k: s[k] for k in ("id", "stage", "date", "teams")} | {"n_games": len(s["games"])} for s in SERIES.values()]


@app.get("/api/series/{series_id:path}")
def series_detail(series_id: str):
    """Every game and draft of one Worlds 2026 series."""
    if series_id not in SERIES:
        raise HTTPException(404, "unknown series")
    return SERIES[series_id]


@app.get("/")
def index():
    """Serve the web page."""
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

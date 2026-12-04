"""
Interactive draft recommender: type each champion as it is picked or banned, and see the top
recommendations for the next slot, in chronological draft order.

Model: phase 7 ensemble (runs/p7_bagE_lockedv2_long_s1..8, train_final.py): phase 5 trained with a 200-epoch cap, on
earlier-game picks credited to the team that drafted them (locked_v2.npz):
config E bagged, which also reads the champions picked in
earlier games of the series and which of this game's two teams picked them (train_mlm.py LOCKED=1). Softmax
probabilities are averaged across members, with the current slot and all later slots masked (the causal
protocol). Champions already in the draft, [NONE] and [MASK] are never recommended; the rest are renormalized.

Fearless filter: in a fearless series, a champion PICKED in an earlier game cannot be picked or banned again
(0 of 46,220 picks in the data break this). Those champions are also removed before ranking. Test live-draft
top-1: phase 2 model 16.0%, + filter 19.7%; phase 5 model 20.7%, + filter 21.2%; phase 6 model 21.2%, + filter 21.4%;
phase 7 model 21.6%, + filter 22.0% (results_fearless.json, results_locked*.json).

  python recommend.py                    interactive series mode; commands:
                                           none                 skipped ban
                                           undo                 remove the last entry of this game
                                           used blue A, B, ...  champions the team on BLUE in this game picked in
                                           used red A, B, ...   earlier games (or RED); for joining mid-series
                                           unused A             unmark a champion
                                           quit
                                         after a full draft it offers the next game, carries its 10 picks forward
                                         and asks whether the teams swapped sides
  python recommend.py --replay           list the Worlds 2026 Main Event series available to replay
  python recommend.py --replay <text>    replay the series whose match id contains <text> (e.g. "Semifinals_2"):
                                         top 5 at every slot vs what was actually played, with and without the filter
  python recommend.py --check            self-check against the saved validation probabilities
"""
import difflib
import json
import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn

os.chdir(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)

MEMBERS = [f"runs/p7_bagE_lockedv2_long_s{s}" for s in range(1, 9)]  # reads earlier games (locked=True)
LOCKED_FILE = "locked_v2.npz"  # the earlier-game file MEMBERS were trained on (used by --check)
P6_MEMBERS = [f"runs/p6_bagE_locked_long_s{s}" for s in range(1, 9)]  # same, trained on locked.npz (map-side teams)
P5_MEMBERS = [f"runs/p5_bagE_locked_s{s}" for s in range(1, 9)]  # same model trained to a 100-epoch cap
P2_MEMBERS = [f"runs/p2_bagE_s{s}" for s in range(1, 9)]  # previous model, used by eval_fearless.py / eval_worlds.py
TOP_N = 5

with open("vocab.json") as f:
    V = json.load(f)
VOCAB, MASK_ID, NONE_ID, SLOTS = V["vocab"], V["mask_id"], V["none_id"], V["slot_meta"]
N_SLOTS = len(SLOTS)


class DraftMLM(nn.Module):
    """The transformer from train_mlm.py, rebuilt here so checkpoints can be loaded without training."""
    # Same layers as train_mlm.DraftMLM (config E, conditioning off); importing train_mlm would start training.
    # A mismatch fails at load_state_dict, and --check catches a wrong forward pass.
    def __init__(self, d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.1, locked=False, roles=False):
        super().__init__()
        self.locked = locked  # phase 5/6 models also read earlier-game picks (train_mlm.py LOCKED=1)
        if locked:
            self.side_emb = nn.Embedding(3, d_model)
        self.tok_emb = nn.Embedding(len(VOCAB), d_model)
        self.pos_emb = nn.Embedding(N_SLOTS, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(VOCAB))
        self.roles = roles  # phase 8: per-champion role prior (train_mlm.py ROLES=1, role_prior.npy)
        if roles:
            self.register_buffer("role_prior", torch.tensor(np.load("role_prior.npy"), dtype=torch.float32))
            self.role_proj = nn.Linear(self.role_prior.shape[1], d_model, bias=False)

    def embed(self, ids):
        e = self.tok_emb(ids)
        return e + self.role_proj(self.role_prior[ids]) if self.roles else e

    def forward(self, seq, lk_ids=None, lk_side=None):
        n = seq.size(1)
        x, pad = self.embed(seq) + self.pos_emb(torch.arange(n)), None
        if self.locked and lk_ids is not None and lk_ids.size(1):
            x = torch.cat([x, self.embed(lk_ids) + self.side_emb(lk_side)], dim=1)
            pad = torch.cat([torch.zeros_like(seq, dtype=torch.bool), lk_side == 0], dim=1)
        return self.head(self.ln(self.encoder(x, src_key_padding_mask=pad)[:, :n]))


def load_models(members=None, locked=None):
    """Default: the phase 7 ensemble. Pass P2_MEMBERS, locked=False for the previous one."""
    if members is None:
        members, locked = MEMBERS, True if locked is None else locked
    models = []
    for d in members:
        state = torch.load(f"{d}/mlm_best.pt")
        m = DraftMLM(locked=bool(locked), roles="role_proj.weight" in state)
        # team/patch embeddings exist in the checkpoint but were multiplied by 0 in training; the role prior is
        # rebuilt from role_prior.npy, so its saved copy must match
        if m.roles:
            assert torch.equal(state["role_prior"], m.role_prior), f"{d}: role_prior.npy differs from training"
        m.load_state_dict({k: v for k, v in state.items() if not k.startswith(("team_emb", "patch_emb"))})
        models.append(m.eval())
    return models


@torch.no_grad()
def next_probs(models, draft, used=None):
    """Ensemble probabilities for slot len(draft), given the draft so far.
    used = {champion id: 1 if the team on blue in THIS game picked it in an earlier game, 2 if the red team}."""
    slot = len(draft)
    seq = torch.tensor([draft + [MASK_ID] * (N_SLOTS - slot)])
    used = used or {}
    ids = torch.tensor([list(used)], dtype=torch.long)
    sides = torch.tensor([list(used.values())], dtype=torch.long)
    return np.mean([torch.softmax(m(seq, ids, sides)[0, slot], -1).numpy() for m in models], axis=0)


def norm(s):
    """Lowercase and strip everything but letters and digits, so "Kai'Sa" matches "kaisa"."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve(text):
    """Champion id for loose input (kaisa, "kai'sa", exact name, unique prefix); otherwise (None, message)."""
    q = norm(text)
    names = {norm(tok): i for i, tok in enumerate(VOCAB) if i != MASK_ID}
    if q in names:
        return names[q], None
    hits = [k for k in names if q and k.startswith(q)]
    if len(hits) == 1:
        return names[hits[0]], None
    options = hits or difflib.get_close_matches(q, names, n=5, cutoff=0.5)
    return None, f"Did you mean: {', '.join(VOCAB[names[k]] for k in options)}?" if options else f"Unknown champion: {text!r}"


def slot_label(slot):
    """Readable slot name, e.g. "blue ban1"."""
    return SLOTS[slot]["col"].split("_", 1)[1].replace("_", " ")


def is_ban(slot):
    """True if this slot (0-19) is a ban."""
    return SLOTS[slot]["phase"].startswith("ban")


def ranked(models, draft, used=None, fearless=True):
    """Legal champion ids for the next slot, best first, with renormalized probabilities.
    used = earlier-game picks ({id: side}, see next_probs): model input, and removed when fearless=True."""
    used = used or {}
    p = next_probs(models, draft, used)
    p[[MASK_ID, NONE_ID, *draft, *(used if fearless else ())]] = 0
    p /= p.sum()
    order = np.argsort(-p)
    return order[p[order] > 0], p


def recommendations(models, draft, used=None):
    """Top TOP_N (champion name, probability) pairs for the next slot."""
    order, p = ranked(models, draft, used)
    return [(VOCAB[i], float(p[i])) for i in order[:TOP_N]]


def game_picks(draft):
    """(champion id, 1 = blue / 2 = red) for each pick of a draft."""
    return [(t, 1 if "_blue_" in SLOTS[slot]["col"] else 2) for slot, t in enumerate(draft) if not is_ban(slot)]


def describe_used(used):
    """One-line summary of the champions each team already used in earlier games."""
    side = lambda s: ", ".join(sorted(VOCAB[i] for i, x in used.items() if x == s)) or "none"
    return f"Unavailable from earlier games ({len(used)}): blue team used {side(1)}; red team used {side(2)}"


def show(models, draft, used=None):
    """Print the top recommendations for the next slot of the draft."""
    slot = len(draft)
    if used and slot == 0:
        print(describe_used(used))
    print(f"\nSlot {slot + 1}/{N_SLOTS}, {slot_label(slot)}: top recommendations")
    for rank, (name, prob) in enumerate(recommendations(models, draft, used), 1):
        print(f"  {rank}. {name:<14} {prob:6.1%}")


def main():
    """Interactive series mode: read picks/bans from the keyboard and print recommendations after each one."""
    print("Loading 8 models...")
    models = load_models()
    print("Enter each champion in draft order. Commands: none (skipped ban), undo, used blue|red A, B, ..., "
          "unused A, quit.")
    game, used, draft = 1, {}, []
    print(f"\n=== Game {game} ===")
    show(models, draft, used)
    while True:
        try:
            text = input(f"{slot_label(len(draft))} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        cmd = text.lower()
        if cmd in ("quit", "exit", "q"):
            return
        if cmd == "undo":
            if draft:
                print(f"Removed {VOCAB[draft.pop()]}")
            show(models, draft, used)
            continue
        if cmd.startswith(("used ", "unused ")):
            verb, _, rest = text.partition(" ")
            side = None
            if verb.lower() == "used":
                team, _, rest = rest.strip().partition(" ")
                side = {"blue": 1, "red": 2}.get(team.lower())
                if side is None:
                    print("Say which team picked them, as seen in THIS game: used blue A, B or used red A, B")
                    continue
            for name in filter(None, (x.strip() for x in rest.split(","))):
                tok, err = resolve(name)
                if tok is None or tok == NONE_ID:
                    print(err or f"{name!r} is not a champion")
                elif side:
                    used[tok] = side
                else:
                    used.pop(tok, None)
            if draft:  # show() prints it at the start of a game
                print(describe_used(used))
            show(models, draft, used)
            continue
        tok, err = resolve(text)
        if tok is None:
            print(err)
        elif tok == NONE_ID and not is_ban(len(draft)):
            print("This is a pick slot, so it can't be skipped.")
        elif tok in draft and tok != NONE_ID:
            print(f"{VOCAB[tok]} is already in this draft.")
        else:
            if tok in used:
                print(f"Note: {VOCAB[tok]} was picked earlier in this series (fearless); entering it anyway.")
            draft.append(tok)
            if len(draft) == N_SLOTS:
                print("\nDraft complete: " + ", ".join(VOCAB[i] for i in draft))
                try:
                    more = input("Next game in this series? (y/n) > ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    more = "n"
                if not more.startswith("y"):
                    return
                used.update(game_picks(draft))
                try:
                    same = input("Same team on blue as last game? (y/n) > ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    return
                if same.startswith("n"):
                    used = {t: 3 - s for t, s in used.items()}
                game, draft = game + 1, []
                print(f"\n=== Game {game} ===")
            show(models, draft, used)


def with_draft_teams(df):
    """Add first_team / second_team: the teams in the "blue" / "red" DRAFT columns (from ../roles_raw.csv).
    Since 2026 (First Selection) the first-drafting team is often on the red map side, while blue_team / red_team
    follow the map side, so they can't be used to tell who picked a champion. first_on = that team's map side."""
    import pandas as pd
    rr = pd.read_csv("../roles_raw.csv").drop_duplicates(["game_id", "draft_side"]).set_index(["game_id", "draft_side"])
    df = df.copy()
    df["first_team"] = [rr.team[(g, "blue")] for g in df.game_id]
    df["second_team"] = [rr.team[(g, "red")] for g in df.game_id]
    df["first_on"] = [rr.map_side[(g, "blue")] for g in df.game_id]
    return df


REPLAY_CSV = "../raw_match_data_worlds.csv"
REPLAY_EVENT = "Worlds 2026 Main Event"  # played after all training data


def replay(query):
    """List the Worlds 2026 series, or replay one slot by slot and save the transcript to replays/."""
    import pandas as pd
    df = pd.read_csv(REPLAY_CSV, dtype={"patch": str})
    df = with_draft_teams(df[df["tournament"] == REPLAY_EVENT])
    series = df.groupby("match_id", sort=False).agg(games=("game_id", "size"), date=("date_utc", "min"),
                                                     blue=("blue_team", "first"), red=("red_team", "first"))
    if not query:
        print(f"{REPLAY_EVENT} series (replay with: python recommend.py --replay <part of match id>):")
        for mid, r in series.sort_values("date").iterrows():
            print(f"  {mid.split('/')[-1]:<22} {r.date[:10]}  {r.blue} vs {r.red}, {r.games} game{'s' if r.games > 1 else ''}")
        return
    hits = [m for m in series.index if query.lower() in m.lower()]
    if len(hits) != 1:
        print(f"{len(hits)} series match {query!r}; run --replay with no argument to list them.")
        return
    stoi = {t: i for i, t in enumerate(VOCAB)}
    cols = [s["col"] for s in SLOTS]
    games = df[df["match_id"] == hits[0]].sort_values("game_in_series")
    models = load_models()
    out = [f"Replay: {hits[0]}",
           f"Model: phase 7 ensemble ({len(MEMBERS)} members, config E bagged, reads the champions picked in earlier",
           "games of the series), live-draft protocol: each slot is predicted from the earlier slots of that game",
           "and the earlier games. Not trained or tuned on this event.",
           "Columns: actual champion | its rank among the model's legal suggestions (with the fearless filter) |",
           "top 5 with the filter (* = the actual pick) | how many of the UNFILTERED top 5 were illegal",
           "(picked earlier in the series)."]
    picked_by, tot = {}, {"f1": 0, "f5": 0, "u1": 0, "u5": 0, "n": 0}  # champion id -> team name
    for _, g in games.iterrows():
        seq = [stoi[v] if isinstance(v, str) else NONE_ID for v in g[cols]]
        used = {t: 1 if team == g.first_team else 2 for t, team in picked_by.items()}
        second_on = "red" if g.first_on == "blue" else "blue"
        out += ["", f"=== Game {g.game_in_series}: {g.first_team} (drafts first, {g.first_on} side) vs {g.second_team} "
                    f"({second_on} side), winner {g.blue_team if int(g.winner) == 1 else g.red_team}, patch {g.patch} ===",
                describe_used(used)]
        hit = {"f1": 0, "f5": 0, "u1": 0, "u5": 0}
        for slot, actual in enumerate(seq):
            order, p = ranked(models, seq[:slot], used)
            uorder, _ = ranked(models, seq[:slot], used, fearless=False)
            if actual == NONE_ID:
                out.append(f"  {slot + 1:02d} {slot_label(slot):<10} (skipped ban)")
                continue
            rank = int(np.flatnonzero(order == actual)[0]) + 1 if actual in order else None
            urank = int(np.flatnonzero(uorder == actual)[0]) + 1 if actual in uorder else None
            hit["f1"] += rank == 1; hit["f5"] += bool(rank and rank <= 5)
            hit["u1"] += urank == 1; hit["u5"] += bool(urank and urank <= 5)
            illegal = sum(int(i) in used for i in uorder[:TOP_N])
            top = ", ".join(f"{'*' if i == actual else ''}{VOCAB[i]} {p[i]:.0%}" for i in order[:TOP_N])
            out.append(f"  {slot + 1:02d} {slot_label(slot):<10} {VOCAB[actual]:<13} "
                       f"{'#' + str(rank) if rank else 'n/a':>4}  | {top} | {illegal} illegal")
        n = sum(v != NONE_ID for v in seq)
        out.append(f"  Game {g.game_in_series}: top-1 {hit['f1']}/{n} with filter ({hit['u1']} without), "
                   f"top-5 {hit['f5']}/{n} ({hit['u5']} without)")
        for k in hit:
            tot[k] += hit[k]
        tot["n"] += n
        picked_by.update((t, g.first_team if s == 1 else g.second_team) for t, s in game_picks(seq))
    n = tot["n"]
    out += ["", f"Series total ({n} slots): top-1 {tot['f1']} ({tot['f1'] / n:.0%}) with filter vs {tot['u1']} ({tot['u1'] / n:.0%}) without; "
                f"top-5 {tot['f5']} ({tot['f5'] / n:.0%}) vs {tot['u5']} ({tot['u5'] / n:.0%})."]
    text = "\n".join(out)
    print(text)
    os.makedirs("replays", exist_ok=True)
    path = f"replays/worlds2026_{hits[0].split('_', 1)[1].lower()}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nSaved to model/{path}")


def check():
    """Self-test: name lookup, and the live prediction path reproduces the probabilities saved in training."""
    assert VOCAB[resolve("kaisa")[0]] == "Kai'Sa" and VOCAB[resolve("VI")[0]] == "Vi"  # exact beats prefix
    assert resolve("none")[0] == NONE_ID and resolve("mask")[0] is None and resolve("zzzzzz")[0] is None
    assert resolve("k")[0] is None  # ambiguous prefix

    # the live path must reproduce the causal probabilities training saved for a validation game that has
    # earlier games in its series (so the earlier-game input is exercised too)
    data = np.load("processed.npz", allow_pickle=True)
    val = np.flatnonzero(data["split"] == "val")
    models = load_models()
    have_saved = os.path.exists(LOCKED_FILE) and all(os.path.exists(f"{d}/probs.npz") for d in MEMBERS)
    if have_saved:
        lk = np.load(LOCKED_FILE)
        # prefer a game whose earlier-game sides differ between locked.npz and locked_v2.npz, so a model paired
        # with the wrong file fails here
        cand = np.flatnonzero(lk["n_locked"][val] > 0)
        if LOCKED_FILE != "locked.npz" and os.path.exists("locked.npz"):
            diff = (np.load("locked.npz")["locked_side"][val] != lk["locked_side"][val]).any(1)
            cand = np.flatnonzero(diff) if diff.any() else cand
        j = int(cand[0])
        n = int(lk["n_locked"][val[j]])
        used = dict(zip(lk["locked_ids"][val[j], :n].tolist(), lk["locked_side"][val[j], :n].tolist()))
        game = data["sequences"][val[j]].tolist()
        saved = np.mean([np.load(f"{d}/probs.npz")["val_causal"][:, j] for d in MEMBERS], axis=0)
    else:  # probs.npz / locked.npz are gitignored; compare with a batched causal pass instead
        game = data["sequences"][val[0]].tolist()
        used = dict(game_picks(data["sequences"][val[1]].tolist()))
        with torch.no_grad():
            seq = torch.tensor([game] * N_SLOTS)
            for s in range(N_SLOTS):
                seq[s, s:] = MASK_ID
            ids = torch.tensor([list(used)] * N_SLOTS)
            sides = torch.tensor([list(used.values())] * N_SLOTS)
            saved = np.mean([torch.softmax(m(seq, ids, sides), -1).numpy()[np.arange(N_SLOTS), np.arange(N_SLOTS)]
                             for m in models], axis=0)
    for slot in range(N_SLOTS):
        np.testing.assert_allclose(next_probs(models, game[:slot], used), saved[slot], atol=1e-4)

    picked = [i for i in game if i != NONE_ID][:5]
    names = [name for name, _ in recommendations(models, picked)]
    assert not {VOCAB[i] for i in picked} & set(names) and "[NONE]" not in names and "[MASK]" not in names
    locked = {i: 1 for i in [i for i in game if i != NONE_ID][5:10]}
    names = [name for name, _ in recommendations(models, [], locked)]
    assert not {VOCAB[i] for i in locked} & set(names)
    print(f"check passed: {N_SLOTS} slots match {'saved val' if have_saved else 'batched'} probabilities "
          f"({len(used)} earlier-game champions as input); illegal and fearless-locked champions are filtered")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--replay" in sys.argv:
        args = sys.argv[sys.argv.index("--replay") + 1:]
        replay(" ".join(args))
    else:
        main()

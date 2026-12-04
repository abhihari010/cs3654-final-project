# LoL Pro Draft Prediction

CS 3654 final project, Fall 2026. **Team:** Abhishek Hari, Chris Danh, Brandon Tran.

## Overview

### Background

League of Legends is a 5v5 team game where each player controls a "champion", picked from a pool of over 160.
Before every pro game the two teams go through a draft. Each team bans 5 champions, which nobody can play, and
picks 5 champions for its own players, for 20 actions in a fixed order. Teams try to pick champions that work well
together and counter the other team, and they ban whatever the other team is best at. All the games in our data
also use fearless rules. In a best-of-3 or best-of-5 series, a champion that was picked in one game can't be
picked or banned again for the rest of the series, so each draft depends on the earlier games.

### Problem

We wanted to see how well you can predict the next pick or ban using only what is known at that point in the
draft. For each of the 20 actions the model ranks every champion, and we check how often the champion that was
actually chosen is ranked first (top-1 accuracy), or is in the top 3 or top 5. We test two settings. In a live
draft the model only sees the actions made so far, like it would during a real game. In full context it also sees
the actions that come after, which is easier and mostly useful as a reference point.

### Approach

A draft is a short ordered sequence of champions, similar to how a sentence is a sequence of words, so we adapted
BERT, a transformer model from natural language processing. During training some actions in a draft are hidden
and the model learns to fill them in from the rest. We train 8 of these models on different random resamples of
the data and average their predictions, which works better than any one model alone. Because of the fearless
rules, the model also gets the champions used in earlier games of the series as input, and champions that can't
legally be picked are removed from its suggestions. We compare it against two simpler baselines: always guessing
the most common champion for that draft action, and a logistic regression on the champions already in the draft.

The dataset has 4,622 pro games from January 2025 to October 2026, from the LPL, LCK, LEC, LCP and LCS / LTA
leagues and the MSI, Worlds and First Stand international events, collected from Leaguepedia. We made every
design decision using a validation set, and we report results on a separate test set and on the 2026 World
Championship, which happened after all of our training data.

### Findings

- In a live draft, the final model's first guess is right 22.0% of the time, and the real pick or ban is in its
  top 5 56.7% of the time. The most-common-champion baseline gets 6.0% and 22.1%, and logistic regression gets
  10.7% and 34.7%.
- The earlier games in a series help a lot. Giving the model the champions already used in the series raised
  live-draft top-1 accuracy from 16.0% to 21.6%. Just removing those champions from the suggestions only got to
  19.7%.
- On the 2026 World Championship, which the model never saw, it gets 16.8% top-1 and 47.5% top-5 in a live
  draft, compared with 3.0% and 15.9% for the frequency baseline.
- Not everything we added helped. Giving the model the two teams and the game patch, or each champion's usual
  role, made validation accuracy worse, so the final model doesn't use them.

We also built a website on top of the final model that suggests picks and bans during a live draft and can replay
series from the 2026 World Championship.

## Run the website locally

```bash
pip install -r requirements.txt   # tested with Python 3.12
python web/server.py              # then open http://127.0.0.1:8000
```

The trained model is included in the repo, so no training is needed. Stop the server with Ctrl+C.

- **Live draft:** click champions to fill each pick/ban slot in order; the panel shows the model's top 5 for the
  current slot. Search and role filters, skip ban and undo are in the toolbar.
- **Series mode:** the fearless toggle greys out champions picked in earlier games of the series; "Next game"
  starts the next game (optionally swapping which team drafts first).
- **Replay:** pick a Worlds 2026 series from the top bar and step through it (Back / Next / Play, or arrow keys and
  space). Each slot shows the model's top 5, what the pros actually picked and the rank the model gave it.

Champion portraits load from Riot's Data Dragon; without internet, initials are shown instead.

## How it works

### 1. Data

Each row of `raw_match_data.csv` is one game: the teams, patch, date, series info, and the 20 draft actions in the
order they happen (3 bans each, 6 picks, 2 more bans each, then the last 4 picks). `preprocess.py` removes one
exhibition event, which takes us from 4,693 to 4,622 games, and merges teams that were renamed. It then turns each
draft into a list of 20 IDs. The vocabulary is the 165 champions in the data plus two special tokens, `[NONE]` for
a skipped ban and `[MASK]` for a hidden slot.

We split the data 80/10/10 by series instead of by game. That gives 3,713 training, 446 validation and 463 test
games from 1,800 series. Splitting by series matters because games in the same series are closely related, so the
model should never be tested on a series it trained on.

### 2. Model

The model is a small BERT-style transformer encoder with 4 layers, 128-dimensional embeddings and 4 attention
heads, about 590K parameters in total. Each of the 20 slots is represented by a champion embedding plus a position
embedding, so the model knows whether a slot is a ban or a pick and which team is making it. In the final model,
the champions picked in earlier games of the series are added as up to 40 extra input tokens, each tagged with
which of the two teams picked it. These extra tokens are only input and are never predicted. A linear layer on
top gives a probability for every champion at every slot.

### 3. Training (`train_mlm.py`)

Training works like BERT's masked language modeling. Some slots are replaced with `[MASK]` and the model is
trained, with cross-entropy loss, to predict the champions in those slots. With config E's "mixed" masking, half
the training examples hide 3 random slots, and the other half hide one slot and everything after it, which is
exactly the situation in a live draft.

We use the AdamW optimizer with a learning rate of 1e-3, weight decay of 0.01 and a batch size of 64. The learning
rate warms up over 3 epochs and then follows a cosine decay, for at most 200 epochs. After every epoch the model
is scored on the validation set using the average of its full-context and live-draft top-1 accuracy, and the best
epoch is saved. Training stops after 8 epochs without improvement, but never before epoch 20. The test set is
only used once, after training is finished.

### 4. Ensemble

We train 8 models the same way, each on a different bootstrap resample of the training series (seeds 1 to 8), and
average their predicted probabilities. The average is more accurate than any of the 8 models on its own.

### 5. Making a recommendation (`recommend.py`, also used by the website)

To suggest the next pick or ban, the current slot and all later slots are masked, and the model gets the draft so
far plus the champions from earlier games in the series. The 8 models' probabilities are averaged. Then we remove
champions that can't be chosen: ones already in this draft, the special tokens, and in a fearless series anything
picked in an earlier game. The remaining probabilities are rescaled to add up to 1 and the top 5 are shown.

### 6. Evaluation

For every test game and every one of its 20 slots, we check whether the champion that was actually chosen is the
model's first guess, in its top 3, or in its top 5. In full context the model sees the other 19 slots, and in a
live draft it only sees the earlier ones. Every choice, including the config, the number of epochs and which phase
became the final model, was made using the validation set. Two ideas were dropped because they made validation
accuracy worse: giving the model team and patch information (`USE_CONTEXT=1`), and each champion's role
distribution (phase 8).

## Results

Test set of 463 games. Each cell is top-1 / top-3 / top-5 accuracy in %.

| Model | Full context | Live draft |
|---|---|---|
| Frequency (most-picked champion) | 6.0 / 14.7 / 22.1 | 6.0 / 14.7 / 22.1 |
| Logistic regression | 19.6 / 36.7 / 46.8 | 10.7 / 24.5 / 34.7 |
| Transformer, config E ensemble of 8 (phase 2) | 30.5 / 52.7 / 64.1 | 16.0 / 33.9 / 46.6 |
| + earlier games of the series as input (phase 7) | 42.4 / 62.8 / 72.4 | 21.6 / 42.5 / 55.1 |
| **+ fearless filter (final model)** | **43.3 / 64.6 / 74.4** | **22.0 / 43.8 / 56.7** |

The ensemble rows average 8 models trained on different resamples of the training data. "Earlier games as input"
means the model also gets the champions already picked in the series, and the fearless filter removes those
champions from the suggestions since the rules don't allow them anyway. The filter is just the game's rule, not
something the model learned.

On the 72 games of the 2026 World Championship, played after all of our training data, the final model gets
36.7 / 55.4 / 65.8 with full context and 16.8 / 37.2 / 47.5 in a live draft. The frequency baseline gets
3.0 / 10.7 / 15.9 there.

Every reported number is saved in `model/results_*.json`.

## Experiment phases

We improved the transformer over several numbered phases, and the script and result file names refer to them.
Each phase is an ensemble of 8 models.

| Phase | What changed | Trained by |
|---|---|---|
| 1 | Config B, 8 bootstrap resamples | `train_ensembles.py` |
| 2 | Config E, 8 bootstrap resamples | `train_ensembles.py` |
| 3 | Config B, 8 random seeds on the full training set (no resampling) | `train_ensembles.py` |
| 4 | Phase 2 with the Worlds 2026 games added to training (side experiment) | `train_with_worlds.py` |
| 5 | Phase 2 + champions from earlier games of the series as input ("locked" champions) | `train_locked.py` |
| 6 | Phase 5 with a 200-epoch cap instead of 100 | `train_locked_long.py` |
| 7 | Phase 6 with each locked champion credited to the team that actually picked it (final model) | `train_final.py` |
| 8 | Phase 7 + each champion's typical role as input (made it worse, not used) | `train_final.py` |

Config B and config E were the two best hyperparameter settings from our first round of tuning. Both use a batch
size of 64, a learning rate of 1e-3 with 3 warmup epochs and cosine decay, and small random starting weights,
N(0, 0.02). Config E also uses pre-LayerNorm layers and the mixed masking described above, which made it better
at live-draft prediction, so every later phase builds on it.

## Glossary

Terms that appear in the code and its comments:

| Term | Meaning |
|---|---|
| Slot | One of the 20 draft actions, numbered in the order they happen (for example `d07_blue_pick1`). "Blue" and "red" in slot names mean the team that drafts first and second |
| Full context | Evaluation where only the predicted slot is hidden; the model sees the other 19 slots |
| Live draft / causal | Evaluation where the predicted slot and every later slot are hidden, as during a real draft |
| Top-k accuracy | How often the champion actually chosen is among the model's k highest-ranked suggestions |
| MLM | Masked language model: the BERT-style training method of hiding slots and predicting them |
| Ensemble / members / bagged | 8 models whose predicted probabilities are averaged; each one is a *member*. *Bagged* means each member was trained on a bootstrap resample |
| Bootstrap resample | A random sample of the training series, drawn with replacement, so each member sees slightly different data |
| Config B / E | The two best hyperparameter settings from the initial sweep (see Experiment phases) |
| Phase | One numbered experiment, each an ensemble of 8 (see Experiment phases); phase 7 is the final model |
| Locked champions / earlier-game input | Champions picked in earlier games of the same series; the final model reads them as input |
| Fearless filter | Removing locked champions from the suggestions, because the rules forbid picking them again |
| First Selection | A 2026 rule that lets a team choose between drafting first and choosing its map side, so the team that drafts first is not always on the blue side of the map |
| Validation / test set | 10% of series each: validation is used to make every design decision, test only to report final results |
| Slot-major | Layout of saved predictions: an array of shape (20 slots, games, champions) |
| `probs.npz`, `mlm_best.pt`, `results.json` | A trained model's saved predictions, its weights, and its scores |

## Files

### Data collection and data (repo root)

| File | What it is |
|---|---|
| `pull_drafts.py` | Downloads pro drafts from the Leaguepedia API (`python pull_drafts.py list`, then `pull NAME ...`) and appends them to `leaguepedia_drafts.csv` |
| `leaguepedia_drafts.csv` | Raw output of `pull_drafts.py` |
| `raw_match_data.csv` | The cleaned dataset everything trains on, provided by Chris Danh (built from the same Leaguepedia drafts): one row per game with teams, patch, date and the 20 draft slots `d01_blue_ban1` ... `d20_red_pick5` in draft order |
| `raw_match_data_worlds.csv` | The same plus the 72 Worlds 2026 games, which are only used for testing and replays |
| `pull_roles.py` | Downloads which team played each champion and in which role -> `roles_raw.csv` |
| `roles_raw.csv` | Role and team of every champion played, per game. Used to credit earlier-game picks to the right team (phase 7) and for the role experiment (phase 8) |
| `requirements.txt` | Python packages |

### `model/`: data preparation

| File | What it is |
|---|---|
| `check_data.py` | Sanity checks on `raw_match_data.csv` (duplicates, missing values, champion name variants, champions repeated within a draft) |
| `preprocess.py` | Turns the CSV into champion ID sequences and the 80/10/10 train/validation/test split -> `processed.npz`, `vocab.json` |
| `processed.npz` | The prepared dataset that every training and evaluation script reads |
| `vocab.json` | Champion name ↔ ID mapping; the model's input and output are these IDs |
| `build_locked.py` | For each game, lists the champions picked in earlier games of the same series -> `locked.npz` (phases 5–6) or, with `v2`, `locked_v2.npz` (phases 7–8) |
| `build_roles.py` | Each champion's share of games played in each role -> `role_prior.npy` (phase 8 only) |
| `build_worlds_data.py` | `processed.npz` with the Worlds games added to training -> `processed_worlds.npz` (phase 4 only) |

### `model/`: baselines

| File | What it is |
|---|---|
| `baseline_frequency.py` | Predicts the most-picked champions for each slot -> `results_frequency.json` |
| `baseline_logreg.py` | Logistic regression on the champions already in the draft (`past`) or in all other slots (`full`) |
| `baseline_logreg_grid.sh` | Runs `baseline_logreg.py` for several regularization values and keeps the best on validation -> `results_logreg_past.json`, `results_logreg_full.json` |

### `model/`: training

| File | What it is |
|---|---|
| `train_mlm.py` | Trains one transformer (masked language model over the 20 draft slots). Every setting is an environment variable, listed at the top of the file |
| `train_ensembles.py` | Trains phases 1–3 by calling `train_mlm.py` 8 times per phase; also holds the shared settings and job runner the other `train_*.py` scripts import |
| `train_with_worlds.py`, `train_locked.py`, `train_locked_long.py`, `train_final.py` | Phases 4, 5, 6 and 7–8 (see the table above) |
| `train_learning_curve.py` | Trains on 25 / 50 / 75 / 100 % of the training data to see if more data would help -> `learning_curve.csv`, `learning_curve.png`, `results_learning_curve.json` |
| `runs/p7_bagE_lockedv2_long_s1` ... `s8` | The final model: 8 checkpoints (`mlm_best.pt`) with their training results |

### `model/`: evaluation and results

| File | What it is |
|---|---|
| `eval_utils.py` | Shared top-k accuracy helpers |
| `ensemble.py` | Averages the 8 models of a phase -> `results_phase1.json` ... `results_phase8.json`; `python ensemble.py final` builds the baseline vs phases 1–3 comparison -> `results_final.json` |
| `eval_fearless.py` | Phase 2 with the fearless filter, on test and Worlds -> `results_fearless.json` |
| `eval_worlds.py` | Phase 2 and the frequency baseline on the 72 Worlds games -> `results_worlds.json` |
| `eval_locked.py` | Phases 5–8 with the fearless filter, on test and Worlds (`python eval_locked.py 7` for the final model) -> `results_locked.json`, `results_locked_p6.json`, `results_locked_p7.json`, `results_locked_p8.json` |
| `slot_breakdown.py` | Accuracy per draft slot for phases 1–2 and the baselines -> `slot_breakdown.csv` |

### `model/`: recommender

| File | What it is |
|---|---|
| `recommend.py` | Loads the final model and ranks champions for the next slot. Run it for a command-line draft, `--replay` to step through a Worlds series, or `--check` to verify the model loads correctly. The website uses it too |
| `replays/worlds2026_semifinals_2.txt` | Saved replay of one Worlds semifinal (4 games): for every slot, the model's top 5 and the rank it gave the pros' choice |

### `web/`: website

| File | What it is |
|---|---|
| `server.py` | FastAPI server: serves the page and an API that calls `recommend.py` |
| `static/index.html`, `static/app.js`, `static/style.css` | The draft board, series mode and replay viewer |

## Reproducing the results

All commands run from the `model/` folder. Seeds and the data split are fixed, so results should match exactly
on the same library versions (small differences are possible on other hardware or versions).

**Check the reported numbers with the included model (about 3 minutes, no training):**

```bash
cd model
python build_locked.py v2         # earlier-game champions per game -> locked_v2.npz
python eval_locked.py 7           # final model with/without the fearless filter, test + Worlds -> results_locked_p7.json
python recommend.py --check       # the live recommender reproduces the model's saved predictions
```

`eval_locked.py 7` prints the final model's rows of the results table (test: 43.3 / 64.6 / 74.4 full context,
22.0 / 43.8 / 56.7 live draft with the filter) and the Worlds 2026 numbers.

**Retrain everything from scratch** (CPU; each 8-model phase takes a few hours):

```bash
cd model
python check_data.py              # optional sanity checks on raw_match_data.csv
python preprocess.py              # raw_match_data.csv -> processed.npz, vocab.json (identical to the committed copy)
python baseline_frequency.py      # frequency baseline            -> results_frequency.json
bash baseline_logreg_grid.sh      # logistic regression baselines -> results_logreg_past.json, results_logreg_full.json

# Final model (phase 7) and the role experiment (phase 8).
# Training skips models that already have results.json, so move the included final model out of the way first:
mv runs/p7_bagE_lockedv2_long_s* /some/backup/folder/
python build_locked.py v2         # -> locked_v2.npz
python build_roles.py             # -> role_prior.npy (phase 8)
python train_final.py             # -> runs/p7_*, runs/p8_*, results_phase7.json, results_phase8.json
python eval_locked.py 7           # -> results_locked_p7.json (8 for phase 8)

# Earlier phases (only needed to reproduce the comparison rows)
python train_ensembles.py         # phases 1-3 -> results_phase1-3.json
python ensemble.py final          # baselines vs phases 1-3 -> results_final.json
python eval_fearless.py           # phase 2 + fearless filter -> results_fearless.json
python eval_worlds.py             # phase 2 on Worlds 2026 -> results_worlds.json
python build_locked.py            # -> locked.npz (phases 5-6)
python train_locked.py            # phase 5 -> results_phase5.json; then: python eval_locked.py
python train_locked_long.py       # phase 6 -> results_phase6.json; then: python eval_locked.py 6
python build_worlds_data.py       # -> processed_worlds.npz
python train_with_worlds.py       # phase 4 -> results_phase4.json
python train_learning_curve.py    # -> learning_curve.csv / .png, results_learning_curve.json
python slot_breakdown.py          # per-slot accuracy (needs phases 1-2 and the logistic regression runs)
```

Training a single model by hand: `python train_mlm.py`, configured with the environment variables documented at
the top of `train_mlm.py` (for example `OUT=runs/my_run EPOCHS=50 python train_mlm.py`). Each run writes
`mlm_best.pt`, `results.json` and `probs.npz` to its `OUT` folder.

## Credits

- Draft, role and team data come from [Leaguepedia](https://lol.fandom.com/), licensed under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- Champion portraits on the website are loaded from Riot Games' Data Dragon.
- This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone
  officially involved in producing or managing Riot Games properties. Riot Games and all associated properties are
  trademarks or registered trademarks of Riot Games, Inc.

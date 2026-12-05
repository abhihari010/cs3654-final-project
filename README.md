# LoL Pro Draft Prediction

CS 3654 final project, Fall 2026. Team: Abhishek Hari, Chris Danh, Brandon Tran.

A transformer model that predicts the next pick or ban in professional League of Legends drafts, with a website
that recommends champions during a live draft.

## Contents

1. [Overview](#overview)
2. [Running the project](#running-the-project)
3. [Method](#method)
4. [Results](#results)
5. [Reproducing the results](#reproducing-the-results)
6. [Repository structure](#repository-structure)
7. [Glossary](#glossary)
8. [Credits](#credits)

## Overview

### Background

League of Legends is a team-based game in which two teams of five players compete
against each other, with each player controlling a champion selected from a pool
of more than 160. Before each professional game, teams participate in a draft,
taking turns banning and picking champions. Each team bans five champions,
preventing either team from selecting them, and picks five champions for its own
players, resulting in 20 draft actions in a fixed order. Teams use the draft to
build effective champion combinations, counter opposing picks, and prevent
opponents from playing their strongest champions.

All games in our dataset follow fearless drafting rules. In a best-of-three or
best-of-five series, a champion picked in one game cannot be picked or banned
in any subsequent game of that series. This introduces an additional layer of
complexity, as teams must consider not only the current draft but also the
champions selected in previous games.

### Problem

The goal of this project is to determine how accurately the next champion pick
or ban can be predicted using the information available at a given point in the
draft. For each of the 20 draft actions, the model ranks all champions based on
their predicted likelihood of being selected. We measure performance using
top-1, top-3, and top-5 accuracy, which indicate how often the actual champion
selection appears among the model's highest-ranked predictions.

We evaluate the model under two settings:

- **Live-draft:** The model only has access to the picks and bans that have
  already occurred, reflecting the conditions of an actual draft.
- **Full-context:** The model also has access to the actions that occur after
  the slot being predicted. This provides additional information and serves
  as a reference point for evaluating the model's performance.

### Approach

A champion draft can be represented as an ordered sequence of champions,
similar to how a sentence is represented as a sequence of words. Based on
this similarity, we adapt BERT, a transformer model originally developed for
natural language processing. During training, we hide certain draft actions
and train the model to predict the missing champions using the available
context.

We train eight models on different randomly resampled versions of the
training data and average their predictions to improve overall performance.
To account for fearless drafting, we provide the model with information
about champions picked in earlier games of the series and exclude
unavailable champions from its predictions.

We compare our model against two baselines:

- **Frequency baseline:** Predicts champions based on how frequently they
  are selected at each draft position.
- **Logistic regression:** Predicts champions based on the picks and bans
  already present in the draft.

Our dataset consists of 4,622 professional games collected from Leaguepedia
between January 2025 and October 2026. It includes games from the LPL, LCK,
LEC, LCP, and LCS/LTA, as well as international tournaments such as MSI,
Worlds, and First Stand.

All model design decisions were based on performance on a validation set.
We report final results on a test set and separately evaluate
the model on the 2026 World Championship, which took place after all games
in the training set.

### Main Results

- In the live-draft setting, the final model achieves **22.0% top-1 accuracy
  and 56.7% top-5 accuracy**, outperforming both the frequency baseline
  (6.0% and 22.1%) and logistic regression (10.7% and 34.7%).

- Incorporating champions picked in earlier games of a series improves
  live-draft top-1 accuracy from 16.0% to 21.6%. In comparison, simply
  excluding unavailable champions from predictions achieves 19.7%,
  demonstrating the value of providing this information directly to the
  model.

- On the 2026 World Championship, the model achieves 16.8% top-1 and 47.5%
  top-5 accuracy in the live-draft setting, compared to 3.0% and 15.9% for
  the frequency baseline. This demonstrates that the model continues to
  outperform the baseline on games played after the training period.

- Adding team information, patch information, and champion role
  information did not improve performance. These features decreased
  validation accuracy and were therefore excluded from the final model.

## Running the project

### Website

```bash
pip install -r requirements.txt   # tested with Python 3.12
python web/server.py              # then open http://127.0.0.1:8000
```

The trained model is included in the repository, so no training is required. Stop the server with Ctrl+C. The
website has three modes:

- Live draft: click champions to fill each ban and pick in order, and the panel shows the model's top 5 for the
  current slot. The toolbar has search, role filters, a skip-ban button and undo.
- Series mode: with the fearless toggle on, champions picked in earlier games of the series are greyed out.
  "Next game" starts the next game of the series and can swap which team drafts first.
- Replay: choose a 2026 World Championship series from the top bar and step through it with Back / Next / Play
  or the arrow keys and space bar. Each slot shows the model's top 5, the champion the professional team chose,
  and the rank the model gave that champion.

Champion portraits are loaded from Riot's Data Dragon. Without an internet connection, initials are shown instead.

### Command-line recommender

```bash
cd model
python recommend.py                         # type each pick or ban as it happens to get suggestions
python recommend.py --replay                # list the 2026 World Championship series
python recommend.py --replay Semifinals_2   # replay one series slot by slot (saved to model/replays/)
```

## Method

### Data

Each row of `raw_match_data.csv` is one game: the teams, patch, date, series information and the 20 draft actions
in the order they occur (3 bans per team, 6 picks, 2 more bans per team, then the last 4 picks). `preprocess.py`
removes one exhibition event, which reduces the data from 4,693 to 4,622 games, and merges teams that changed
their names. It then encodes each draft as a sequence of 20 IDs. The vocabulary contains the 165 champions that
appear in the data and two special tokens: `[NONE]` for a skipped ban and `[MASK]` for a hidden slot.

The data is split 80/10/10 by series rather than by game, giving 3,713 training, 446 validation and 463 test games
from 1,800 series. Games in the same series are closely related, so splitting by series ensures the model is
never evaluated on a series it was trained on.

### Model

The model is a small BERT-style transformer encoder with 4 layers, 128-dimensional embeddings and 4 attention
heads, about 590,000 parameters in total. Each of the 20 slots is represented by a champion embedding plus a
position embedding, so the model knows whether a slot is a ban or a pick and which team makes it. In the final
model, the champions picked in earlier games of the series are added as up to 40 extra input tokens, each marked
with the team that picked it. These tokens are used only as input and are never predicted. A linear output layer
produces a probability for every champion at every slot.

### Training

Training follows BERT's masked language modeling objective (`train_mlm.py`). Some slots are replaced with
`[MASK]`, and the model is trained with cross-entropy loss to predict the champions in those slots. Config E uses
"mixed" masking: half of the training examples hide 3 random slots, and the other half hide one slot and every
slot after it, which matches the live-draft setting.

We use the AdamW optimizer with a learning rate of 1e-3, weight decay of 0.01 and a batch size of 64. The learning
rate increases over the first 3 epochs and then follows a cosine decay, for at most 200 epochs. After each epoch,
the model is evaluated on the validation set using the average of its full-context and live-draft top-1 accuracy,
and the best epoch is kept. Training stops after 8 epochs without improvement, but not before epoch 20. The test
set is used only once, after training.

### Configurations

Before training any ensembles, we compared five training configurations. Each one was trained as a single model
(seed 3654, at most 60 epochs) and compared on the validation set. Each configuration adds one change to an
earlier one, so the effect of every change can be seen on its own.

| Config | Settings | Validation, full context | Validation, live draft |
|---|---|---|---|
| Control | Batch size 128, learning rate 3e-4 with cosine decay and no warmup, embeddings initialized from N(0, 1), post-LayerNorm, one hidden slot per example | 11.9 / 24.2 / 32.4 | 6.7 / 16.5 / 24.8 |
| B | Control with batch size 64, learning rate 1e-3, 3 warmup epochs before the cosine decay, and embeddings initialized from N(0, 0.02) | 24.1 / 42.9 / 54.3 | 10.2 / 21.0 / 28.9 |
| C | B with pre-LayerNorm | 19.7 / 37.1 / 48.8 | 9.3 / 19.1 / 26.6 |
| D | C with mixed masking, hiding 1 random slot in the random half | 10.9 / 23.2 / 32.5 | 8.5 / 20.3 / 29.2 |
| E | C with mixed masking, hiding 3 random slots in the random half | 20.8 / 39.3 / 51.0 | 12.4 / 27.0 / 37.3 |

Each cell shows top-1 / top-3 / top-5 accuracy in %. The changes are:

- Optimization settings (B): a smaller batch, a higher learning rate, a short warmup in which the learning rate
  increases gradually over the first 3 epochs, and smaller starting values for the embeddings. Together these
  roughly doubled full-context accuracy compared with the control.
- Pre-LayerNorm (C): layer normalization is applied before each attention and feed-forward block instead of after
  it. This is a common way to make transformer training more stable. On its own it lowered accuracy here.
- Mixed masking (D, E): half of the training examples hide random slots as before, and the other half hide one
  slot and every slot after it, so the model practices the live-draft setting directly. Hiding 3 random slots (E)
  worked much better than hiding 1 (D) in both settings.

B had the best average of the two settings, and E had the best live-draft accuracy. We trained both as ensembles
of 8 (phases 1 and 2). On validation, the config B ensemble was slightly better with full context (31.6% vs 30.0%
top-1), and the config E ensemble was clearly better in a live draft (15.9% vs 13.1% top-1). Since the
recommender is used during live drafts, all later phases build on config E.

A separate run of config B with the two teams and the game patch as extra input (`USE_CONTEXT=1`) scored lower
than the same configuration without them at every point we compared, so team and patch information is not used.

### Ensemble

The final model is an ensemble of 8 models trained in the same way, each on a different bootstrap resample of the
training series (seeds 1 to 8). Their predicted probabilities are averaged, which gives higher accuracy than any
individual model.

### Making a recommendation

To recommend the next pick or ban (`recommend.py`, which the website also uses), the current slot and all later
slots are masked, and the model receives the draft so far and the champions from earlier games in the series.
The 8 models' probabilities are averaged. Champions that cannot be chosen are then removed: those already in the
draft, the special tokens, and in a fearless series any champion picked in an earlier game. The remaining
probabilities are rescaled to sum to 1, and the top 5 are shown.

### Evaluation

For every test game and each of its 20 slots, we check whether the champion that was actually chosen is the
model's top suggestion, in its top 3, or in its top 5. In the full-context setting the model sees the other 19
slots, and in the live-draft setting it only sees the earlier ones. All modeling choices, including the
configuration, the number of training epochs and the choice of final model, were made on the validation set. Two
additions were tested and dropped because they lowered validation accuracy: team and patch information
(`USE_CONTEXT=1`) and each champion's role distribution (phase 8).

## Results

Test set of 463 games. Each cell shows top-1 / top-3 / top-5 accuracy in %.

| Model | Full context | Live draft |
|---|---|---|
| Frequency (most-picked champion) | 6.0 / 14.7 / 22.1 | 6.0 / 14.7 / 22.1 |
| Logistic regression | 19.6 / 36.7 / 46.8 | 10.7 / 24.5 / 34.7 |
| Transformer, config E ensemble of 8 (phase 2) | 30.5 / 52.7 / 64.1 | 16.0 / 33.9 / 46.6 |
| + earlier games of the series as input (phase 7) | 42.4 / 62.8 / 72.4 | 21.6 / 42.5 / 55.1 |
| **+ fearless filter (final model)** | **43.3 / 64.6 / 74.4** | **22.0 / 43.8 / 56.7** |

The fearless filter removes champions picked in earlier games of the series from the suggestions. It applies the
rules of the format and is not learned.

On the 72 games of the 2026 World Championship, which were played after all training data, the final model scores
36.7 / 55.4 / 65.8 with full context and 16.8 / 37.2 / 47.5 in the live-draft setting. The frequency baseline
scores 3.0 / 10.7 / 15.9. All reported numbers are saved in `model/results_*.json`.

### Experiment phases

The transformer was developed over several numbered phases, and the names of the training scripts and result
files refer to them. Each phase is an ensemble of 8 models.

| Phase | What changed | Trained by |
|---|---|---|
| 1 | Config B, 8 bootstrap resamples | `train_ensembles.py` |
| 2 | Config E, 8 bootstrap resamples | `train_ensembles.py` |
| 3 | Config B, 8 random seeds on the full training set (no resampling) | `train_ensembles.py` |
| 4 | Phase 2 with the 2026 World Championship games added to training (side experiment) | `train_with_worlds.py` |
| 5 | Phase 2 + champions from earlier games of the series as input ("locked" champions) | `train_locked.py` |
| 6 | Phase 5 with a 200-epoch limit instead of 100 | `train_locked_long.py` |
| 7 | Phase 6 with each locked champion credited to the team that actually picked it (final model) | `train_final.py` |
| 8 | Phase 7 + each champion's typical role as input (lowered accuracy, not used) | `train_final.py` |

Configs B and E are described under [Configurations](#configurations).

## Reproducing the results

All commands run from the `model/` folder. Seeds and the data split are fixed, so results should match exactly
with the same library versions. Small differences are possible on other hardware or library versions.

### Checking the reported numbers with the included model

This takes about 3 minutes and requires no training.

```bash
cd model
python build_locked.py v2         # earlier-game champions per game -> locked_v2.npz
python eval_locked.py 7           # final model with/without the fearless filter, test + Worlds -> results_locked_p7.json
python recommend.py --check       # the live recommender reproduces the model's saved predictions
```

`eval_locked.py 7` prints the final model's rows of the results table (test set: 43.3 / 64.6 / 74.4 with full
context and 22.0 / 43.8 / 56.7 in the live-draft setting, with the filter) and the 2026 World Championship results.

### Retraining from scratch

Training runs on the CPU, and each 8-model phase takes a few hours.

```bash
cd model
python check_data.py              # optional sanity checks on raw_match_data.csv
python preprocess.py              # raw_match_data.csv -> processed.npz, vocab.json (identical to the committed copy)
python baseline_frequency.py      # frequency baseline            -> results_frequency.json
bash baseline_logreg_grid.sh      # logistic regression baselines -> results_logreg_past.json, results_logreg_full.json

# Final model (phase 7) and the role experiment (phase 8).
# Training skips models that already have results.json, so move the included final model elsewhere first:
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

To train a single model, run `python train_mlm.py` with the settings described at the top of that file, which
are passed as environment variables (for example `OUT=runs/my_run EPOCHS=50 python train_mlm.py`). Each run saves
`mlm_best.pt`, `results.json` and `probs.npz` to its `OUT` folder.

## Repository structure

### Data collection and data (repository root)

| File | Description |
|---|---|
| `pull_drafts.py` | Downloads professional drafts from the Leaguepedia API (`python pull_drafts.py list`, then `pull NAME ...`) and appends them to `leaguepedia_drafts.csv` |
| `leaguepedia_drafts.csv` | Raw output of `pull_drafts.py` |
| `raw_match_data.csv` | The cleaned dataset used for training, provided by Chris Danh and built from the same Leaguepedia drafts: one row per game with teams, patch, date and the 20 draft slots `d01_blue_ban1` to `d20_red_pick5` in draft order |
| `raw_match_data_worlds.csv` | The same data plus the 72 games of the 2026 World Championship, used only for evaluation and replays |
| `pull_roles.py` | Downloads which team played each champion and in which role, and writes `roles_raw.csv` |
| `roles_raw.csv` | Role and team of every champion played in each game. Used to credit earlier-game picks to the correct team (phase 7) and for the role experiment (phase 8) |
| `requirements.txt` | Required Python packages |

### `model/`: data preparation

| File | Description |
|---|---|
| `check_data.py` | Sanity checks on `raw_match_data.csv`: duplicates, missing values, champion name variants and champions repeated within a draft |
| `preprocess.py` | Encodes the drafts as champion ID sequences and creates the 80/10/10 split -> `processed.npz`, `vocab.json` |
| `processed.npz` | The prepared dataset read by every training and evaluation script |
| `vocab.json` | Mapping between champion names and the IDs the model uses |
| `build_locked.py` | Lists the champions picked in earlier games of the same series for each game -> `locked.npz` (phases 5-6), or `locked_v2.npz` with `v2` (phases 7-8) |
| `build_roles.py` | Each champion's share of games played in each role -> `role_prior.npy` (phase 8 only) |
| `build_worlds_data.py` | `processed.npz` with the 2026 World Championship games added to training -> `processed_worlds.npz` (phase 4 only) |

### `model/`: baselines

| File | Description |
|---|---|
| `baseline_frequency.py` | Suggests the most frequently chosen champions for each slot -> `results_frequency.json` |
| `baseline_logreg.py` | Logistic regression on the champions already in the draft (`past`) or in all other slots (`full`) |
| `baseline_logreg_grid.sh` | Runs `baseline_logreg.py` with several regularization strengths and keeps the best on validation -> `results_logreg_past.json`, `results_logreg_full.json` |

### `model/`: training

| File | Description |
|---|---|
| `train_mlm.py` | Trains one transformer. All settings are environment variables, documented at the top of the file |
| `train_ensembles.py` | Trains phases 1-3 by running `train_mlm.py` 8 times per phase. Also defines the shared settings and job runner used by the other `train_*.py` scripts |
| `train_with_worlds.py`, `train_locked.py`, `train_locked_long.py`, `train_final.py` | Train phases 4, 5, 6 and 7-8 (see Experiment phases) |
| `train_learning_curve.py` | Trains on 25%, 50%, 75% and 100% of the training data to test whether more data would help -> `learning_curve.csv`, `learning_curve.png`, `results_learning_curve.json` |
| `runs/p7_bagE_lockedv2_long_s1` to `s8` | The final model: 8 saved models (`mlm_best.pt`) and their training results |

### `model/`: evaluation and results

| File | Description |
|---|---|
| `eval_utils.py` | Shared top-k accuracy functions |
| `ensemble.py` | Averages the 8 models of a phase -> `results_phase1.json` to `results_phase8.json`. `python ensemble.py final` builds the comparison of the baselines and phases 1-3 -> `results_final.json` |
| `eval_fearless.py` | Phase 2 with the fearless filter, on the test set and the 2026 World Championship -> `results_fearless.json` |
| `eval_worlds.py` | Phase 2 and the frequency baseline on the 72 games of the 2026 World Championship -> `results_worlds.json` |
| `eval_locked.py` | Phases 5-8 with the fearless filter, on the test set and the 2026 World Championship (`python eval_locked.py 7` for the final model) -> `results_locked.json`, `results_locked_p6.json`, `results_locked_p7.json`, `results_locked_p8.json` |
| `slot_breakdown.py` | Accuracy for each draft slot, for phases 1-2 and the baselines -> `slot_breakdown.csv` |

### `model/`: recommender

| File | Description |
|---|---|
| `recommend.py` | Loads the final model and ranks champions for the next slot. Runs an interactive draft, `--replay` steps through a 2026 World Championship series, and `--check` verifies that the model loads and predicts correctly. The website uses the same code |
| `replays/worlds2026_semifinals_2.txt` | Saved replay of one 2026 World Championship semifinal (4 games), with the model's top 5 and the rank it gave the professional team's choice at every slot |

### `web/`: website

| File | Description |
|---|---|
| `server.py` | FastAPI server that serves the web page and an API built on `recommend.py` |
| `static/index.html`, `static/app.js`, `static/style.css` | The draft board, series mode and replay viewer |

## Glossary

Terms used in the code and its comments.

| Term | Meaning |
|---|---|
| Slot | One of the 20 draft actions, numbered in the order they occur (for example `d07_blue_pick1`). "Blue" and "red" in slot names refer to the team that drafts first and second |
| Full context | Evaluation setting in which only the predicted slot is hidden, so the model sees the other 19 slots |
| Live draft / causal | Evaluation setting in which the predicted slot and every later slot are hidden, as during a real draft |
| Top-k accuracy | How often the champion actually chosen is among the model's k highest-ranked suggestions |
| MLM | Masked language model, the BERT-style training method of hiding slots and predicting them |
| Ensemble, member, bagged | An ensemble averages the predicted probabilities of 8 models, each called a member. Bagged means each member was trained on a bootstrap resample |
| Bootstrap resample | A random sample of the training series drawn with replacement, so each member sees slightly different data |
| Config B / E | The two best training configurations from the initial comparison (see Configurations) |
| Phase | One numbered experiment, each an ensemble of 8 models (see Experiment phases). Phase 7 is the final model |
| Locked champions, earlier-game input | Champions picked in earlier games of the same series, which the final model receives as input |
| Fearless filter | Removing locked champions from the suggestions, since the rules do not allow them to be picked again |
| First Selection | A 2026 rule that lets a team choose between drafting first and choosing its side of the map, so the team that drafts first is not always on the blue side |
| Validation / test set | 10% of the series each. The validation set is used for every design decision, and the test set only for reporting final results |
| Slot-major | The layout of saved predictions: an array of shape (20 slots, games, champions) |
| `probs.npz`, `mlm_best.pt`, `results.json` | A trained model's saved predictions, its weights, and its scores |

## Credits

- Draft, role and team data come from [Leaguepedia](https://lol.fandom.com/), licensed under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- Champion portraits on the website are loaded from Riot Games' Data Dragon.
- This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone
  officially involved in producing or managing Riot Games properties. Riot Games and all associated properties are
  trademarks or registered trademarks of Riot Games, Inc.

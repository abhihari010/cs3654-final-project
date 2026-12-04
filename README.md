# LoL Pro Draft Prediction

CS 3654 final project, Fall 2026. **Team:** Abhishek Hari, Chris Danh, Brandon Tran.

Predicts the next pick or ban in professional League of Legends drafts. The model is a BERT-style masked
transformer over the 20 draft slots in chronological order, trained on 4,622 pro games (January 2025 to October 2026:
LPL, LCK, LEC, LCP, LCS / LTA, MSI, Worlds and First Stand, from Leaguepedia). It is compared against frequency and logistic-regression baselines,
and comes with a web interface for live drafting and replaying Worlds 2026.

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

**1. Data.** Each game is one row of `raw_match_data.csv`: teams, patch, date, series info and the 20 draft actions
in the order they happen (ban, ban, … pick, pick, …, 6 bans, 6 picks, 4 bans, 4 picks). `preprocess.py` drops one
exhibition event (4,693 → 4,622 games), merges renamed teams, and turns each draft into 20 IDs from a vocabulary of
165 champions plus two special tokens: `[NONE]` for a skipped ban and `[MASK]` for a hidden slot. Games are split
80/10/10 **by series** (1,800 series → 3,713 train / 446 validation / 463 test games), so the model is never
tested on a game whose series it saw in training.

**2. Model.** A small transformer encoder (4 layers, 128-dimensional, 4 attention heads, about 590K parameters) in
the style of BERT. Each of the 20 slots is a champion embedding plus a slot-position embedding, so the model
knows which slot is a ban or a pick and which team makes it. For the final model, the champions picked in earlier
games of the same series are appended as extra tokens (up to 40), each with an embedding for which of this game's
two teams picked it; they are inputs only, not predicted. A linear layer on top outputs a probability for every
champion at every slot.

**3. Training** (`train_mlm.py`). Hidden-slot prediction: some slots are replaced by `[MASK]` and the model learns
to fill them in (cross-entropy loss on the hidden slots only). With config E's mixed masking, half of the examples
hide 3 random slots, and the other half hide one slot and everything after it, which is exactly the live-draft
situation. AdamW (learning rate 1e-3, weight decay 0.01, batch 64), 3 warmup epochs then cosine decay, up to 200
epochs. After every epoch the model is scored on validation (mean of full-context and live-draft top-1); the best
epoch is kept, and training stops after 8 epochs without improvement (never before epoch 20). The test set is
only used once, at the end.

**4. Ensemble.** 8 models are trained the same way, each on a different bootstrap resample of the training series
(`BOOTSTRAP=1`, seeds 1–8). Their probabilities are averaged, which is more accurate than any single model.

**5. Recommending** (`recommend.py`, also used by the website). For the next slot, the slot and everything after it
are masked, the draft so far and the earlier-game champions are fed in, and the 8 models' probabilities are
averaged. Champions already in this draft, `[NONE]`, `[MASK]` and (in fearless series) champions picked in earlier
games are removed, the rest are renormalized, and the top 5 are shown.

**6. Evaluation.** For every test game and every one of its 20 slots, we check whether the champion actually
chosen is the model's top 1, in its top 3 or in its top 5. *Full context* shows the model all other 19 slots;
*live draft* shows only the earlier slots. All choices (configs, epochs, which phase is final) were made on
validation. Tried and dropped because validation got worse: team and patch embeddings (`USE_CONTEXT=1`) and the
per-champion role input (phase 8).

## Results

Test set: 463 games, top-1 / top-3 / top-5 accuracy in %. **Full context** hides only the predicted slot;
**live draft** also hides every later slot, as in a real draft.

| Model | Full context | Live draft |
|---|---|---|
| Frequency (most-picked champion) | 6.0 / 14.7 / 22.1 | 6.0 / 14.7 / 22.1 |
| Logistic regression | 19.6 / 36.7 / 46.8 | 10.7 / 24.5 / 34.7 |
| Transformer, config E ensemble of 8 (phase 2) | 30.5 / 52.7 / 64.1 | 16.0 / 33.9 / 46.6 |
| + earlier games of the series as input (phase 7) | 42.4 / 62.8 / 72.4 | 21.6 / 42.5 / 55.1 |
| **+ fearless filter (final model)** | **43.3 / 64.6 / 74.4** | **22.0 / 43.8 / 56.7** |

- **Ensemble of 8:** 8 models trained on bootstrap resamples of the training matches, probabilities averaged.
- **Earlier games as input:** in fearless series a champion can't be played twice, so the champions already picked
  in the series are extra input tokens, tagged with the team that picked them.
- **Fearless filter:** those champions are also removed from the suggestions. It is a rule of the format, not a
  trained component.
- **Worlds 2026** (72 games played after all training data, never trained on): the final model scores
  36.7 / 55.4 / 65.8 with full context and 16.8 / 37.2 / 47.5 in a live draft (frequency baseline: 3.0 / 10.7 / 15.9).
- Adding each champion's typical role (top / jungle / mid / bot / support) as input made validation accuracy
  worse, so the final model doesn't use it.

Every reported number is saved in `model/results_*.json`.

## Experiment phases

The transformer was improved in numbered phases; script and result names refer to them. Each phase is an
ensemble of 8 models.

| Phase | What changed | Trained by |
|---|---|---|
| 1 | Config B, 8 bootstrap resamples | `train_ensembles.py` |
| 2 | Config E, 8 bootstrap resamples | `train_ensembles.py` |
| 3 | Config B, 8 random seeds on the full training set (no resampling) | `train_ensembles.py` |
| 4 | Phase 2 with the Worlds 2026 games added to training (side experiment) | `train_with_worlds.py` |
| 5 | Phase 2 + champions from earlier games of the series as input ("locked" champions) | `train_locked.py` |
| 6 | Phase 5 with a 200-epoch cap instead of 100 | `train_locked_long.py` |
| **7** | **Phase 6 with each locked champion credited to the team that actually picked it: final model** | `train_final.py` |
| 8 | Phase 7 + each champion's typical role as input (made it worse, not used) | `train_final.py` |

**Config B / E** are the two best hyperparameter settings from an initial sweep. Both use batch 64, learning rate
1e-3 with 3 warmup epochs then cosine decay, and N(0, 0.02) weight init. E adds pre-LayerNorm layers and mixed
masking (half the examples hide 3 random slots, half hide every slot from a random point on, like a live draft),
which makes it better at live-draft prediction.

## Files

**Data collection and data** (repo root)

| File | What it is |
|---|---|
| `pull_drafts.py` | Downloads pro drafts from the Leaguepedia API (`python pull_drafts.py list`, then `pull NAME ...`) and appends them to `leaguepedia_drafts.csv` |
| `leaguepedia_drafts.csv` | Raw output of `pull_drafts.py` |
| `raw_match_data.csv` | The cleaned dataset everything trains on, provided by Chris Danh (built from the same Leaguepedia drafts): one row per game with teams, patch, date and the 20 draft slots `d01_blue_ban1` … `d20_red_pick5` in draft order |
| `raw_match_data_worlds.csv` | The same plus the 72 Worlds 2026 games, which are only used for testing and replays |
| `pull_roles.py` | Downloads which team played each champion and in which role → `roles_raw.csv` |
| `roles_raw.csv` | Role and team of every champion played, per game. Used to credit earlier-game picks to the right team (phase 7) and for the role experiment (phase 8) |
| `requirements.txt` | Python packages |

**`model/`: data preparation**

| File | What it is |
|---|---|
| `check_data.py` | Sanity checks on `raw_match_data.csv` (duplicates, missing values, champion name variants, champions repeated within a draft) |
| `preprocess.py` | Turns the CSV into champion ID sequences and the 80/10/10 train/validation/test split → `processed.npz`, `vocab.json` |
| `processed.npz` | The prepared dataset that every training and evaluation script reads |
| `vocab.json` | Champion name ↔ ID mapping; the model's input and output are these IDs |
| `build_locked.py` | For each game, lists the champions picked in earlier games of the same series → `locked.npz` (phases 5–6) or, with `v2`, `locked_v2.npz` (phases 7–8) |
| `build_roles.py` | Each champion's share of games played in each role → `role_prior.npy` (phase 8 only) |
| `build_worlds_data.py` | `processed.npz` with the Worlds games added to training → `processed_worlds.npz` (phase 4 only) |

**`model/`: baselines**

| File | What it is |
|---|---|
| `baseline_frequency.py` | Predicts the most-picked champions for each slot → `results_frequency.json` |
| `baseline_logreg.py` | Logistic regression on the champions already in the draft (`past`) or in all other slots (`full`) |
| `baseline_logreg_grid.sh` | Runs `baseline_logreg.py` for several regularization values and keeps the best on validation → `results_logreg_past.json`, `results_logreg_full.json` |

**`model/`: training**

| File | What it is |
|---|---|
| `train_mlm.py` | Trains one transformer (masked language model over the 20 draft slots). Every setting is an environment variable, listed at the top of the file |
| `train_ensembles.py` | Trains phases 1–3 by calling `train_mlm.py` 8 times per phase; also holds the shared settings and job runner the other `train_*.py` scripts import |
| `train_with_worlds.py`, `train_locked.py`, `train_locked_long.py`, `train_final.py` | Phases 4, 5, 6 and 7–8 (see the table above) |
| `train_learning_curve.py` | Trains on 25 / 50 / 75 / 100 % of the training data to see if more data would help → `learning_curve.csv`, `learning_curve.png`, `results_learning_curve.json` |
| `runs/p7_bagE_lockedv2_long_s1` … `s8` | The final model: 8 checkpoints (`mlm_best.pt`) with their training results |

**`model/`: evaluation and results**

| File | What it is |
|---|---|
| `eval_utils.py` | Shared top-k accuracy helpers |
| `ensemble.py` | Averages the 8 models of a phase → `results_phase1.json` … `results_phase8.json`; `python ensemble.py final` builds the baseline vs phases 1–3 comparison → `results_final.json` |
| `eval_fearless.py` | Phase 2 with the fearless filter, on test and Worlds → `results_fearless.json` |
| `eval_worlds.py` | Phase 2 and the frequency baseline on the 72 Worlds games → `results_worlds.json` |
| `eval_locked.py` | Phases 5–8 with the fearless filter, on test and Worlds (`python eval_locked.py 7` for the final model) → `results_locked.json`, `results_locked_p6.json`, `results_locked_p7.json`, `results_locked_p8.json` |
| `slot_breakdown.py` | Accuracy per draft slot for phases 1–2 and the baselines → `slot_breakdown.csv` |

**`model/`: recommender**

| File | What it is |
|---|---|
| `recommend.py` | Loads the final model and ranks champions for the next slot. Run it for a command-line draft, `--replay` to step through a Worlds series, or `--check` to verify the model loads correctly. The website uses it too |
| `replays/worlds2026_semifinals_2.txt` | Saved replay of one Worlds semifinal (4 games): for every slot, the model's top 5 and the rank it gave the pros' choice |

**`web/`: website**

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

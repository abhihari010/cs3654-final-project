"""
Trains one transformer that predicts champions in a draft. All other training scripts call this file.

A draft is 20 slots (each team's 5 bans and 5 picks) in the order they happen. The model is trained like BERT
(Devlin et al., 2019): some slots are replaced by a [MASK] token and the model learns to guess the hidden
champions from the rest of the draft.

Two evaluations, both making one prediction for every slot of every game:
  - full context: only the predicted slot is hidden, so the model sees the other 19 slots, including later ones.
    This is directly comparable to the baselines.
  - live draft (called "causal" in the code): the predicted slot and every later slot are hidden, so the model
    only sees what is known at that moment of a real draft.

After every epoch the model is scored on the validation set (average of the two top-1 accuracies) and the best
version is saved. Training stops after PATIENCE epochs without improvement (never before MIN_EPOCHS). The test
set is used once, at the end, with the saved best version.

Settings are environment variables, so several trainings with different settings can run in parallel, e.g.
  OUT=runs/my_run SEED=1 python train_mlm.py
The final model used BATCH=64 LR=1e-3 WARMUP=3 INIT002=1 PRELN=1 MASKING=mixed MASK_K=3 BOOTSTRAP=1 EPOCHS=200
LOCKED=1 LOCKED_FILE=locked_v2.npz (set by train_ensembles.py and train_final.py).

  OUT=<dir>       output folder: mlm_best.pt (best model), results.json (scores), probs.npz (predictions)
  SEED=<int>      random seed (default 3654)
  THREADS=<int>   CPU threads (default 2)
  EPOCHS=<int>    maximum number of epochs (default 60)
  BATCH=<int>     batch size (default 128)
  LR=<float>      peak learning rate (default 3e-4)
  WARMUP=<int>    epochs of linear learning-rate warmup before it decays along a cosine curve (default 0)
  INIT002=1       start all embeddings with small random values, N(0, 0.02), instead of N(0, 1)
  PRELN=1         layer normalization before each transformer sub-layer instead of after ("pre-LN")
  MASKING=single  hide one random slot per example (default)
         =mixed   half of the examples hide MASK_K random slots; the other half pick a slot t and hide it and
                  every later slot, like a live draft (the loss is computed on slot t only)
  MASK_K=<int>    slots hidden in the random half (default 1)
  BOOTSTRAP=1     train on a random resample of the training series, drawn with replacement (for ensembles)
  USE_CONTEXT=1   also give the model the two teams and the patch (tried; made validation worse, not used)
  LOCKED=1        also give the model the champions picked in earlier games of the series (build_locked.py):
                  one extra input per champion = its champion embedding + an embedding of which team picked it.
                  Empty positions are ignored, and batches group games with the same number of earlier-game
                  champions (0/10/20/30/40) so little time is spent on empty positions.
  LOCKED_FILE=<f> which earlier-game file LOCKED=1 reads (default locked.npz; the final model uses locked_v2.npz)
  ROLES=1         add each champion's role shares (role_prior.npy from build_roles.py) to its input through a
                  linear layer (phase 8; made validation worse, not used)
  DATA=<file>     dataset file (default processed.npz; processed_worlds.npz adds Worlds 2026 to training)
  TRAIN_FRAC=<f>  train on only this fraction of the training series (learning curve; smaller sets are subsets
                  of larger ones for the same SEED)
  STEPS=<int>     train for a fixed number of optimizer steps instead of EPOCHS (learning curve): warmup over
                  WARMUP_STEPS (default 180), validation every EVAL_EVERY steps (default 600), stop after 8
                  checks without improvement
  EVAL_TEST=0     skip the test set (used while comparing configs, which is done on validation only)
  EVAL_ONLY=1     no training: load OUT/mlm_best.pt and evaluate it
Resuming: OUT/ckpt_last.pt (model, optimizer, schedule, random state, epoch) is saved every epoch; if it exists
when the script starts, training continues from it.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from eval_utils import topk_accuracy

SEED = int(os.environ.get("SEED", 3654))
BOOTSTRAP = os.environ.get("BOOTSTRAP") == "1"
OUT = os.environ.get("OUT", "runs/single")
EPOCHS = int(os.environ.get("EPOCHS", 60))
BATCH_SIZE = int(os.environ.get("BATCH", 128))
LR = float(os.environ.get("LR", 3e-4))
WARMUP = int(os.environ.get("WARMUP", 0))
INIT002 = os.environ.get("INIT002") == "1"
PRELN = os.environ.get("PRELN") == "1"
MASKING = os.environ.get("MASKING", "single")
MASK_K = int(os.environ.get("MASK_K", 1))
assert MASKING in ("single", "mixed")
EVAL_TEST = os.environ.get("EVAL_TEST", "1") == "1"  # sweep runs: 0 (val only)
EVAL_ONLY = os.environ.get("EVAL_ONLY") == "1"  # skip training, load OUT/mlm_best.pt
PATIENCE = 8  # evaluations without val improvement
STEPS = int(os.environ.get("STEPS", 0))  # >0: optimizer-step budget instead of EPOCHS (EVAL_EVERY steps between evals)
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", 180))  # step mode only
MIN_EPOCHS = 20  # no early stop before this: val sits on the most-frequent-champion plateau for the first epochs
os.makedirs(OUT, exist_ok=True)

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = np.load(os.environ.get("DATA", "processed.npz"), allow_pickle=True)
sequences = data["sequences"]
split = data["split"]
match_id_all = data["match_id"]
blue_team_ids_all = data["blue_team_ids"]
red_team_ids_all = data["red_team_ids"]
patch_ids_all = data["patch_ids"]

with open("vocab.json") as f:
    vocab = json.load(f)
V = len(vocab["vocab"])
MASK_ID = vocab["mask_id"]
NONE_ID = vocab["none_id"]
N_SLOTS = sequences.shape[1]
N_TEAMS = len(vocab["team_vocab"])
N_PATCHES = len(vocab["patch_vocab"])

CONTEXT_ENABLED = os.environ.get("USE_CONTEXT") == "1"
ROLES = os.environ.get("ROLES") == "1"
LOCKED = os.environ.get("LOCKED") == "1"
if LOCKED:
    _lk = np.load(os.environ.get("LOCKED_FILE", "locked.npz"))
    assert len(_lk["n_locked"]) == len(sequences), "locked.npz is not aligned with the data file"
    locked_ids_all, locked_side_all, n_locked_all = _lk["locked_ids"], _lk["locked_side"], _lk["n_locked"]
else:  # no locked tokens: width-0 arrays keep every code path identical to before
    locked_ids_all = np.zeros((len(sequences), 0), dtype=np.int64)
    locked_side_all = np.zeros((len(sequences), 0), dtype=np.int64)
    n_locked_all = np.zeros(len(sequences), dtype=np.int64)


def subset(idx):
    """Tensors (sequences, blue team, red team, patch) for the games selected by idx."""
    return (
        torch.tensor(sequences[idx], dtype=torch.long),
        torch.tensor(blue_team_ids_all[idx], dtype=torch.long),
        torch.tensor(red_team_ids_all[idx], dtype=torch.long),
        torch.tensor(patch_ids_all[idx], dtype=torch.long),
    )


def locked_subset(idx):
    """(locked ids, locked sides, counts) for the given rows."""
    return (torch.tensor(locked_ids_all[idx], dtype=torch.long), torch.tensor(locked_side_all[idx], dtype=torch.long),
            np.asarray(n_locked_all[idx]))

train_idx = np.flatnonzero(split == "train")
if BOOTSTRAP:
    # resample whole matches so a series stays together; val/test untouched
    rng = np.random.default_rng(SEED)
    train_matches = np.unique(match_id_all[train_idx])
    sampled = rng.choice(train_matches, size=len(train_matches), replace=True)
    games_of = {m: train_idx[match_id_all[train_idx] == m] for m in train_matches}
    train_idx = np.concatenate([games_of[m] for m in sampled])
    print(f"Bootstrap: {len(np.unique(sampled))}/{len(train_matches)} unique train matches, {len(train_idx)} games")
TRAIN_FRAC = float(os.environ.get("TRAIN_FRAC", 1.0))
if TRAIN_FRAC < 1.0:
    # learning curve: first TRAIN_FRAC of a seed-fixed permutation of train matches -> nested across sizes
    train_matches = np.unique(match_id_all[train_idx])
    keep = np.random.default_rng(SEED).permutation(train_matches)[:round(TRAIN_FRAC * len(train_matches))]
    train_idx = train_idx[np.isin(match_id_all[train_idx], keep)]
    print(f"TRAIN_FRAC {TRAIN_FRAC}: {len(keep)}/{len(train_matches)} train matches, {len(train_idx)} games")

train_seq, train_blue, train_red, train_patch = subset(train_idx)
val_seq, val_blue, val_red, val_patch = subset(split == "val")
test_seq, test_blue, test_red, test_patch = subset(split == "test")
train_lk = locked_subset(train_idx)
val_lk = locked_subset(split == "val")
test_lk = locked_subset(split == "test")

print(f"Device: {DEVICE}, threads: {torch.get_num_threads()}, seed: {SEED}, context: {CONTEXT_ENABLED}, bootstrap: {BOOTSTRAP}")
print(f"batch {BATCH_SIZE}, lr {LR}, warmup {WARMUP}, init002 {INIT002}, preln {PRELN}, masking {MASKING}, mask_k {MASK_K}")
print(f"Vocab size: {V}, slots: {N_SLOTS}, teams: {N_TEAMS}, patches: {N_PATCHES}")
print(f"Train/val/test games: {len(train_seq)}/{len(val_seq)}/{len(test_seq)}")
print(f"Locked earlier-game picks as input: {LOCKED} ({os.environ.get('LOCKED_FILE', 'locked.npz') if LOCKED else '-'}), role prior: {ROLES}")


# -----------------------------------------------------------------------------
# Dataset: dynamic masking (k slots per example), re-sampled each epoch
# -----------------------------------------------------------------------------
class DraftMLMDataset(Dataset):
    """Training examples: each draft with some slots replaced by [MASK] (see MASKING) and the hidden
    champions as targets (-100 elsewhere, ignored by the loss). A new mask is drawn every time a game is used."""
    def __init__(self, seqs, blue, red, patch, lk, k=MASK_K):
        self.seqs, self.blue, self.red, self.patch, self.k = seqs, blue, red, patch, k
        self.lk_ids, self.lk_side = lk[0], lk[1]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx].clone()
        target_full = torch.full((N_SLOTS,), -100, dtype=torch.long)  # -100 = ignored by CE loss
        if MASKING == "mixed" and torch.rand(1).item() < 0.5:
            # causal-style example: slot t and everything after it hidden, loss on t only
            t = torch.randint(N_SLOTS, (1,)).item()
            target_full[t] = seq[t]
            seq[t:] = MASK_ID
        else:
            k = min(self.k, N_SLOTS)
            mask_positions = torch.randperm(N_SLOTS)[:k]
            target_full[mask_positions] = seq[mask_positions]
            seq[mask_positions] = MASK_ID
        return seq, target_full, self.blue[idx], self.red[idx], self.patch[idx], self.lk_ids[idx], self.lk_side[idx]


def collate(batch):
    """Stack examples into a batch, trimming earlier-game padding to the longest list in the batch."""
    out = [torch.stack([b[i] for b in batch]) for i in range(7)]
    width = int((out[6] > 0).sum(1).max()) if out[6].numel() else 0  # trim padding to this batch's longest
    out[5], out[6] = out[5][:, :width], out[6][:, :width]
    return tuple(out)


class BucketSampler(torch.utils.data.Sampler):
    """Shuffled batches drawn from games with the same locked count, so padding stays near zero. Bucket order is
    shuffled too, so an epoch still mixes game-1 and later-game batches."""
    def __init__(self, counts, batch_size):
        self.groups = [np.flatnonzero(counts == c) for c in np.unique(counts)]
        self.batch_size = batch_size

    def __iter__(self):
        batches = []
        for g in self.groups:
            g = np.random.permutation(g)
            batches += [g[i:i + self.batch_size].tolist() for i in range(0, len(g), self.batch_size)]
        for b in np.random.permutation(len(batches)):
            yield batches[b]

    def __len__(self):
        return sum(-(-len(g) // self.batch_size) for g in self.groups)


# -----------------------------------------------------------------------------
# Model: small transformer encoder, conditioned on team/patch context
# -----------------------------------------------------------------------------
class DraftMLM(nn.Module):
    """Transformer encoder over the 20 draft slots (+ optional earlier-game tokens); outputs champion
    logits for every slot."""
    def __init__(self, vocab_size, n_slots, n_teams, n_patches,
                 d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(n_slots, d_model)
        self.team_emb = nn.Embedding(n_teams, d_model)  # shared for blue/red side
        self.patch_emb = nn.Embedding(n_patches, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=PRELN,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        if LOCKED:  # 0 = padding, 1 = picked by this game's blue team, 2 = by its red team
            self.side_emb = nn.Embedding(3, d_model)
        if INIT002:
            for emb in (self.tok_emb, self.pos_emb, self.team_emb, self.patch_emb) + ((self.side_emb,) if LOCKED else ()):
                nn.init.normal_(emb.weight, std=0.02)
        if ROLES:  # created last: every weight above starts exactly as in the run without roles (same seed)
            self.register_buffer("role_prior", torch.tensor(np.load("role_prior.npy"), dtype=torch.float32))
            assert self.role_prior.shape[0] == vocab_size, "role_prior.npy does not match the vocabulary"
            self.role_proj = nn.Linear(self.role_prior.shape[1], d_model, bias=False)
            if INIT002:
                nn.init.normal_(self.role_proj.weight, std=0.02)

    def embed(self, ids):
        e = self.tok_emb(ids)
        return e + self.role_proj(self.role_prior[ids]) if ROLES else e

    def forward(self, seq, blue_id, red_id, patch_id, lk_ids=None, lk_side=None):
        n = seq.size(1)
        positions = torch.arange(n, device=seq.device).unsqueeze(0)
        context = self.team_emb(blue_id) + self.team_emb(red_id) + self.patch_emb(patch_id)  # (B, d_model)
        if not CONTEXT_ENABLED:
            context = context * 0.0
        x = self.embed(seq) + self.pos_emb(positions) + context.unsqueeze(1)
        pad = None
        if LOCKED and lk_ids is not None and lk_ids.size(1):
            x = torch.cat([x, self.embed(lk_ids) + self.side_emb(lk_side)], dim=1)
            pad = torch.cat([torch.zeros_like(seq, dtype=torch.bool), lk_side == 0], dim=1)
        x = self.emb_dropout(x)
        x = self.encoder(x, src_key_padding_mask=pad)
        x = self.ln(x[:, :n])
        return self.head(x)  # (B, n_slots, vocab_size)


model = DraftMLM(V, N_SLOTS, N_TEAMS, N_PATCHES).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model params: {n_params:,}")

_train_ds = DraftMLMDataset(train_seq, train_blue, train_red, train_patch, train_lk)
if LOCKED:
    train_loader = DataLoader(_train_ds, batch_sampler=BucketSampler(train_lk[2], BATCH_SIZE), collate_fn=collate)
else:
    train_loader = DataLoader(_train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
SPE = len(train_loader)  # optimizer steps per epoch over THIS training set
if STEPS:  # fixed optimizer-step budget (learning curve): warmup + cosine over STEPS, eval every EVAL_EVERY steps
    TOTAL, EVAL_EVERY, WARM, PATIENCE_EVALS, MIN_EVALS = STEPS, int(os.environ.get("EVAL_EVERY", 600)), WARMUP_STEPS, PATIENCE, 0
else:      # epoch budget: eval every epoch, as before
    TOTAL, EVAL_EVERY, WARM, PATIENCE_EVALS, MIN_EVALS = EPOCHS * SPE, SPE, WARMUP * SPE, PATIENCE, MIN_EPOCHS
if WARM == 0 and not STEPS:  # control: per-epoch cosine, as in the original run
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    STEP_PER_BATCH = False
else:  # per-step linear warmup, then cosine decay to 0 at TOTAL steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / WARM if s < WARM else 0.5 * (1 + np.cos(np.pi * (s - WARM) / max(1, TOTAL - WARM))))
    STEP_PER_BATCH = True
loss_fn = nn.CrossEntropyLoss(ignore_index=-100)


def slot_probs(model, seqs, blue, red, patch, lk, causal=False):
    """One prediction per slot per game. Returns softmax probs (N_SLOTS, N, V).
    causal=False: mask only the target slot (full bidirectional context).
    causal=True:  mask the target slot AND every slot after it (live draft).
    lk = (locked ids, sides, counts); games are run in groups of equal locked count (no padding), same result."""
    model.eval()
    out = np.zeros((N_SLOTS, len(seqs), V), dtype=np.float32)
    seqs, blue, red, patch = seqs.to(DEVICE), blue.to(DEVICE), red.to(DEVICE), patch.to(DEVICE)
    with torch.no_grad():
        for c in np.unique(lk[2]):
            rows = torch.tensor(np.flatnonzero(lk[2] == c))
            ids, side = lk[0][rows, :c].to(DEVICE), lk[1][rows, :c].to(DEVICE)
            for slot in range(N_SLOTS):
                batch = seqs[rows].clone()
                if causal:
                    batch[:, slot:] = MASK_ID
                else:
                    batch[:, slot] = MASK_ID
                logits = model(batch, blue[rows], red[rows], patch[rows], ids, side)[:, slot, :]
                out[slot, rows.numpy()] = torch.softmax(logits, dim=-1).cpu().numpy()
    return out


def probs_accuracy(probs, seqs, ks=(1, 3, 5)):
    """Top-k over all (slot, game) pairs; targets in the same slot-major order."""
    targets = seqs.numpy().T.reshape(-1)
    rankings = np.argsort(-probs.reshape(-1, probs.shape[-1]), axis=1)[:, :max(ks)]
    return topk_accuracy(rankings, targets, ks=ks)


if not EVAL_ONLY:
    print(f"\nTraining... {TOTAL} steps ({TOTAL / SPE:.1f} epochs of {SPE} steps), eval every {EVAL_EVERY} steps")
    best_val_acc, best_step, step, n_evals, prev_time = -1.0, 0, 0, 0, 0.0  # best_val_acc = mean(full, causal) val top-1
    CKPT = os.path.join(OUT, "ckpt_last.pt")  # full training state, rewritten at every eval -> resume after a kill
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"]); np.random.set_state(ck["np_rng"])
        best_val_acc, best_step, step, n_evals, prev_time = (ck["best_val_acc"], ck["best_step"], ck["step"],
                                                             ck["n_evals"], ck["elapsed"])
        # Note: resume restarts the interrupted epoch's shuffle (fresh permutation); exact for evals at epoch ends
        print(f"RESUMED from {CKPT}: step {step}, best val mean {best_val_acc:.4f} (step {best_step})")
    t0 = time.time() - prev_time
    stop = step >= TOTAL
    total_loss, n_batches = 0.0, 0
    while not stop:
        model.train()
        for seq, tgt, blue, red, patch, lk_ids, lk_side in train_loader:
            seq, tgt, blue, red, patch = seq.to(DEVICE), tgt.to(DEVICE), blue.to(DEVICE), red.to(DEVICE), patch.to(DEVICE)
            loss = loss_fn(model(seq, blue, red, patch, lk_ids.to(DEVICE), lk_side.to(DEVICE)).view(-1, V), tgt.view(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if STEP_PER_BATCH:
                sched.step()
            total_loss, n_batches, step = total_loss + loss.item(), n_batches + 1, step + 1
            if step % EVAL_EVERY and step < TOTAL:
                continue
            if not STEP_PER_BATCH:  # epoch-mode control: per-epoch scheduler (eval happens at each epoch end)
                sched.step()
            n_evals += 1
            val_full = probs_accuracy(slot_probs(model, val_seq, val_blue, val_red, val_patch, val_lk), val_seq, ks=(1,))[1]
            val_causal = probs_accuracy(slot_probs(model, val_seq, val_blue, val_red, val_patch, val_lk, causal=True), val_seq, ks=(1,))[1]
            val_acc = (val_full + val_causal) / 2
            improved = val_acc > best_val_acc
            if improved:
                best_val_acc, best_step = val_acc, step
                torch.save(model.state_dict(), os.path.join(OUT, "mlm_best.pt"))  # on disk now, survives a kill
            print(f"  step {step:6d}/{TOTAL} (epoch {step / SPE:6.1f})  train_loss={total_loss / n_batches:.3f}"
                  f"  val_full={val_full:.4f}  val_causal={val_causal:.4f}  val_mean={val_acc:.4f}"
                  f"{' *' if improved else ''}  ({time.time() - t0:.0f}s)", flush=True)
            total_loss, n_batches = 0.0, 0
            since_best = (step - best_step) // EVAL_EVERY
            early = n_evals >= MIN_EVALS and since_best >= PATIENCE_EVALS
            stop = early or step >= TOTAL
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                        "step": TOTAL if stop else step, "n_evals": n_evals, "stopped_at": step,
                        "best_val_acc": best_val_acc, "best_step": best_step, "elapsed": time.time() - t0}, CKPT + ".tmp")
            os.replace(CKPT + ".tmp", CKPT)  # atomic: a kill mid-write never leaves a corrupt checkpoint
            if early:
                print(f"  early stop: no val improvement for {PATIENCE_EVALS} evals")
            if stop:
                break
    stopped_at = torch.load(CKPT, weights_only=False)["stopped_at"]
    best_epoch = round(best_step / SPE, 1) if STEPS else best_step // SPE

    train_time = time.time() - t0
    print(f"\nTraining done in {train_time:.0f}s. Best val mean top-1: {best_val_acc:.4f} (step {best_step}, epoch {best_epoch})")

    model.load_state_dict(torch.load(os.path.join(OUT, "mlm_best.pt")))

    results = {
        "n_train_games": int(len(train_seq)),
        "n_params": n_params,
        "use_context": CONTEXT_ENABLED,
        "bootstrap": BOOTSTRAP,
        "train_frac": TRAIN_FRAC,
        "seed": SEED,
        "best_epoch": best_epoch,  # epochs over THIS training set (fractional in step mode)
        "epochs_run": round(stopped_at / SPE, 1) if STEPS else stopped_at // SPE,
        "best_step": best_step, "steps_run": stopped_at, "step_budget": TOTAL, "steps_per_epoch": SPE,
        "best_val_mean_top1": best_val_acc,
        "batch_size": BATCH_SIZE,
        "lr": LR, "warmup": WARMUP, "init002": INIT002, "preln": PRELN, "masking": MASKING, "mask_k": MASK_K,
        "locked": LOCKED,
        "locked_file": os.environ.get("LOCKED_FILE", "locked.npz") if LOCKED else None,
        "roles": ROLES,
        "train_seconds": round(train_time, 1),
    }
else:  # EVAL_ONLY: reuse the checkpoint + training record from an earlier run
    model.load_state_dict(torch.load(os.path.join(OUT, "mlm_best.pt")))
    with open(os.path.join(OUT, "results.json")) as f:
        results = json.load(f)

probs = {
    "val_full": slot_probs(model, val_seq, val_blue, val_red, val_patch, val_lk),
    "val_causal": slot_probs(model, val_seq, val_blue, val_red, val_patch, val_lk, causal=True),
}
results["val_full_context"] = probs_accuracy(probs["val_full"], val_seq)
results["val_causal"] = probs_accuracy(probs["val_causal"], val_seq)
print("\n=== VAL (chosen checkpoint) ===")
print("  full context:", {k: round(v, 4) for k, v in results["val_full_context"].items()})
print("  causal      :", {k: round(v, 4) for k, v in results["val_causal"].items()})

if EVAL_TEST:
    probs["test_full"] = slot_probs(model, test_seq, test_blue, test_red, test_patch, test_lk)
    probs["test_causal"] = slot_probs(model, test_seq, test_blue, test_red, test_patch, test_lk, causal=True)
    results["full_context"] = probs_accuracy(probs["test_full"], test_seq)
    results["causal_live_draft"] = probs_accuracy(probs["test_causal"], test_seq)
    results["n_test_games"] = int(len(test_seq))
    print("\n=== TEST (chosen checkpoint) ===")
    print("  full context:", {k: round(v, 4) for k, v in results["full_context"].items()})
    print("  causal      :", {k: round(v, 4) for k, v in results["causal_live_draft"].items()})

np.savez_compressed(os.path.join(OUT, "probs.npz"), **{k: v.astype(np.float32) for k, v in probs.items()})
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {OUT}/mlm_best.pt, results.json, probs.npz (test evaluated: {EVAL_TEST})")

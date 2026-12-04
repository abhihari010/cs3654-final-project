"""
Learning curve: does the model keep improving with more training data?

Trains config E on 25%, 50%, 75% and 100% of the training series, 3 seeds each (each smaller set is contained in
the larger ones). Every run gets the same number of training steps (12,000), so models trained on less data are
not also handicapped by fewer updates. The validation and test sets are the same for all runs.

Usage:
  python train_learning_curve.py   -> learning_curve.csv, learning_curve.png, results_learning_curve.json
If interrupted, run it again: finished runs are skipped and the rest resume where they stopped.
"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_ensembles import run_jobs, log, E_EXTRA
from eval_utils import write_section

FRACS, SEEDS, KS = (1.0, 0.75, 0.5, 0.25), (1, 2, 3), ("1", "3", "5")
BUDGET = dict(STEPS="12000", EVAL_EVERY="600", WARMUP_STEPS="180")
METRICS = {"val_full": "val_full_context", "val_causal": "val_causal",
           "test_full": "full_context", "test_causal": "causal_live_draft"}
RESTART = "cd model && python -u train_learning_curve.py > runs/curve2.stdout 2>&1"
out = lambda f, s: f"runs/curve2_f{f:g}_s{s}"


def report(failed):
    """Collect each training-fraction's runs into rows of mean / std accuracy and flag runs that peaked late."""
    rows, flags = [], []
    for f in sorted(FRACS):
        rs = [json.load(open(f"{out(f, s)}/results.json")) for s in SEEDS if out(f, s) not in failed]
        row = {"train_frac": f, "n_seeds": len(rs), "n_train_games_mean": float(np.mean([r["n_train_games"] for r in rs])),
               "best_steps": [r["best_step"] for r in rs], "best_epochs": [r["best_epoch"] for r in rs],
               "steps_run": [r["steps_run"] for r in rs]}
        for r in rs:
            if r["best_step"] > 0.9 * r["step_budget"]:
                flags.append(f"{f:.0%} seed {r['seed']}: peaked at step {r['best_step']} of {r['step_budget']}")
        for name, key in METRICS.items():
            for k in KS:
                v = 100 * np.array([r[key][k] for r in rs])
                row[f"{name}_top{k}_mean"] = round(float(v.mean()), 2)
                row[f"{name}_top{k}_std"] = round(float(v.std(ddof=1)), 2) if len(v) > 1 else float("nan")
        rows.append(row)
    json.dump({"rows": rows, "late_peak_flags": flags}, open("results_learning_curve.json", "w"), indent=2)
    with open("learning_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = [r["n_train_games_mean"] for r in rows]
    for ax, proto, title in ((axes[0], "full", "Full context"), (axes[1], "causal", "Causal (live draft)")):
        for k, color in zip(KS, ("#1f5fbf", "#2e9e5b", "#c0632a")):
            for split, ls, mk in (("test", "-", "o"), ("val", "--", "s")):
                ax.errorbar(x, [r[f"{split}_{proto}_top{k}_mean"] for r in rows],
                            yerr=[r[f"{split}_{proto}_top{k}_std"] for r in rows],
                            color=color, ls=ls, marker=mk, ms=4, capsize=3, label=f"{split} top-{k}")
        ax.set_title(f"{title}: config E, 12k steps, 3 seeds (mean ± std)")
        ax.set_xlabel("training games")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("learning_curve.png", dpi=150)

    # verdict rule (set by the user): 50% -> 100% top-1 gain > 2 points AND > seed std, on BOTH protocols
    r50, r100 = rows[sorted(FRACS).index(0.5)], rows[sorted(FRACS).index(1.0)]
    verdict = {}
    for split in ("val", "test"):
        checks = []
        for proto in ("full", "causal"):
            m = f"{split}_{proto}_top1"
            gain, std = r100[f"{m}_mean"] - r50[f"{m}_mean"], max(r50[f"{m}_std"], r100[f"{m}_std"])
            checks.append((proto, gain, std, gain > 2 and gain > std))
        verdict[split] = checks
    return rows, flags, verdict


def markdown(rows, flags, verdict, failed):
    """Readable markdown summary of the learning curve."""
    md = ["## Follow-up C: learning curve, equal gradient-step budget (config E, conditioning OFF, no bootstrap)", "",
          "**Setup.**",
          "- **Discarded:** the first curve (fixed 100-epoch cap) was confounded. The 100% runs peaked at epochs 89–93 and were cut off, "
          "and the 25% runs got 4× fewer gradient steps. Those runs were not used.",
          "- **Subsets:** nested subsets of TRAIN matches (whole matches). Each seed uses one fixed permutation, so 25% ⊂ 50% ⊂ 75% ⊂ 100%. "
          "3 seeds (1–3) per size. Val (446 games) and test (463) are fixed.",
          "- **Budget:** every run gets **12,000 optimizer steps**, about 200 epochs at 100% and about 800 at 25%. "
          "Batch 64, lr 1e-3, AdamW. Linear warmup over 180 steps (the old 3 epochs at 100%), then cosine decay to 0 at step 12,000.",
          "- **Evaluation and stopping:** val is evaluated every 600 steps, about 10 epochs at 100%. "
          "Patience is 8 evaluations, with no minimum. The checkpoint is the best val mean of full and causal top-1.",
          f"- **Failed runs:** {failed or 'none'}.", "",
          "Mean ± std over seeds, top-1 / top-3 / top-5 in %. Plot: `learning_curve.png`. Data: `learning_curve.csv`.", "",
          "| Train share | Train games | Peak step (epoch) per seed | Val full | Val causal | Test full | Test causal |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        peaks = ", ".join(f"{s} ({e:g})" for s, e in zip(r["best_steps"], r["best_epochs"]))
        cells = [" / ".join(f"{r[f'{n}_top{k}_mean']:.1f}±{r[f'{n}_top{k}_std']:.1f}" for k in KS) for n in METRICS]
        md.append(f"| {r['train_frac']:.0%} | {r['n_train_games_mean']:.0f} | {peaks} | " + " | ".join(cells) + " |")
    md += ["", "**Late-peak check** (best val in the last 10% of the budget, i.e. after step 10,800): "
           + ("; ".join(flags) if flags else "no run peaked in its last 10%."), "",
           "**Verdict rule:** compare 50% with 100%. If top-1 gains more than 2 points AND more than the seed std "
           "(the larger of the two sizes' stds) on both protocols, data is still limiting. Otherwise the curve is flattening.", ""]
    for split in ("val", "test"):
        md.append(f"- {split}: " + "; ".join(f"{p} {g:+.2f} pts (std {s:.2f}) → {'passes' if ok else 'fails'}"
                                           for p, g, s, ok in verdict[split])
                  + f" ⇒ **{'data still limiting' if all(c[3] for c in verdict[split]) else 'flattening'}**")
    return "\n".join(md)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # markdown has arrows; Windows console default is cp1252
    write_section("CURVE", "## Follow-up C: learning curve (equal step budget), RUNNING\n\n"
                  f"If the memory guard stops the driver, restart with:\n\n    {RESTART}\n\n"
                  "Finished runs are skipped. Unfinished runs resume from `ckpt_last.pt`.")
    log("learning curve v2 start")
    failed = run_jobs({out(f, s): {**E_EXTRA, **BUDGET, "BOOTSTRAP": "0", "TRAIN_FRAC": str(f), "SEED": str(s)}
                       for f in FRACS for s in SEEDS}, max_par=6)
    log(f"learning curve v2 runs finished; failed: {failed or 'none'}")
    rows, flags, verdict = report(failed)
    md = markdown(rows, flags, verdict, failed)
    write_section("CURVE", md)
    print(md)
    log("learning curve v2 report written")

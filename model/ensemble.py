"""
Averages the 8 members of a phase into one ensemble and scores it; also builds the baseline vs phases 1-3 table.

Each member's train_mlm.py run saved softmax probabilities (probs.npz) for val
and test under both protocols. The ensemble averages PROBABILITIES (not
logits) across members, then ranks. Membership is fixed in advance (all 8),
so test numbers are a pure readout: nothing here is selected on test.

  python ensemble.py phase <key> "<title>" "<member_glob>"   -> results_<key>.json
  python ensemble.py final                                    -> results_final.json
"""
import glob
import json
import os
import re
import sys
import numpy as np

from eval_utils import topk_accuracy, write_section

data = np.load(os.environ.get("DATA", "processed.npz"), allow_pickle=True)  # val/test identical in processed_worlds.npz
seqs = {s: data["sequences"][data["split"] == s] for s in ("val", "test")}
KS = (1, 3, 5)
SIZES = (1, 2, 4, 8)
PROTOCOLS = (("full", "Full context"), ("causal", "Causal (live draft)"))


def acc(probs, split):
    """Top-1 / 3 / 5 accuracy of slot-major probabilities on one split ("val" or "test")."""
    targets = seqs[split].T.reshape(-1)  # slot-major, matches train_mlm.slot_probs
    rankings = np.argsort(-probs.reshape(-1, probs.shape[-1]), axis=1)[:, :max(KS)]
    return [float(topk_accuracy(rankings, targets, ks=KS)[k]) for k in KS]


def summarize(pattern):
    """Load every finished member matching pattern; score each member and their averaged ensemble."""
    dirs = sorted((d for d in glob.glob(pattern) if os.path.exists(f"{d}/probs.npz")), key=lambda d: int(re.findall(r"\d+$", d)[0]))
    members = [np.load(f"{d}/probs.npz") for d in dirs]
    res = {"members": dirs, "n": len(dirs),
           "seeds": [json.load(open(f"{d}/results.json"))["seed"] for d in dirs],
           "best_epochs": [json.load(open(f"{d}/results.json"))["best_epoch"] for d in dirs],
           "epochs_run": [json.load(open(f"{d}/results.json"))["epochs_run"] for d in dirs]}
    for split in ("test", "val"):
        for proto, _ in PROTOCOLS:
            P = [m[f"{split}_{proto}"] for m in members]
            indiv = np.array([acc(p, split) for p in P])
            # ensemble size s: mean over up to 20 distinct random size-s subsets (s=1 -> every member, s=N -> all)
            rng = np.random.default_rng(0)
            by_size = {}
            for s in SIZES:
                if s > len(P):
                    continue
                draws = (tuple(sorted(rng.choice(len(P), s, replace=False))) for _ in range(500))
                subsets = list(dict.fromkeys(draws))[:20]
                a = np.array([acc(np.mean([P[i] for i in sub], axis=0), split) for sub in subsets])
                by_size[s] = {"mean": a.mean(0).tolist(), "std": a.std(0).tolist(), "n_subsets": len(subsets)}
            res[f"{split}_{proto}"] = {"individual": indiv.tolist(), "mean": indiv.mean(0).tolist(),
                                       "std": indiv.std(0, ddof=1).tolist(),
                                       "ensemble": acc(np.mean(P, axis=0), split), "by_size": by_size}
    return res


def f3(v):
    """Format [top-1, top-3, top-5] fractions as "12.3 / 45.6 / 78.9" percentages."""
    return " / ".join(f"{100 * x:.1f}" for x in v)


def phase_markdown(key, title, r):
    """Readable markdown table for one phase (each member, then the ensemble)."""
    n_test = len(seqs["test"])
    md = [f"### {title}", "",
          f"Members: {r['n']} (seeds {r['seeds']}). Best epochs {r['best_epochs']}, epochs run {r['epochs_run']}. "
          f"Test = {n_test} games, top-1 / top-3 / top-5 in %.", "",
          "| Member | Seed | Best epoch | Full context | Causal |", "|---|---|---|---|---|"]
    for i, d in enumerate(r["members"]):
        md.append(f"| {d.split('/')[-1].split(chr(92))[-1]} | {r['seeds'][i]} | {r['best_epochs'][i]} | "
                  f"{f3(r['test_full']['individual'][i])} | {f3(r['test_causal']['individual'][i])} |")
    md.append("| **Members mean** | | | " + " | ".join(f3(r[f"test_{p}"]["mean"]) for p, _ in PROTOCOLS) + " |")
    md.append("| **Members std** | | | " + " | ".join(f3(r[f"test_{p}"]["std"]) for p, _ in PROTOCOLS) + " |")
    md.append(f"| **Ensemble (all {r['n']})** | | | " + " | ".join(f3(r[f"test_{p}"]["ensemble"]) for p, _ in PROTOCOLS) + " |")
    md += ["", "Ensemble size (test; size 1 = member average, sizes 2/4 = mean over 20 random member subsets):", "",
           "| Protocol | " + " | ".join(f"N={s}" for s in SIZES) + " | Ensemble gain over members mean (top-1/3/5, points) |",
           "|---|" + "---|" * len(SIZES) + "---|"]
    for proto, name in PROTOCOLS:
        t = r[f"test_{proto}"]
        gain = [100 * (e - m) for e, m in zip(t["ensemble"], t["mean"])]
        md.append(f"| {name} | " + " | ".join(f3(t["by_size"][s]["mean"]) if s in t["by_size"] else "n/a"
                                             for s in SIZES) + " | " + " / ".join(f"{g:+.1f}" for g in gain) + " |")
    md += ["", "Validation, same readout (top-1 only): " + "; ".join(
        f"{name}: members {100 * r[f'val_{p}']['mean'][0]:.1f} ± {100 * r[f'val_{p}']['std'][0]:.1f}, "
        f"ensemble {100 * r[f'val_{p}']['ensemble'][0]:.1f}" for p, name in PROTOCOLS) + "."]
    return "\n".join(md)


def load(p):
    """Read a JSON results file."""
    return json.load(open(p))


if sys.argv[1] == "phase":
    key, title, pattern = sys.argv[2:5]
    r = summarize(pattern)
    r["title"] = title
    json.dump(r, open(f"results_{key}.json", "w"), indent=2)
    md = phase_markdown(key, title, r)
    write_section(key, md)
    print(md)
else:  # final table
    freq = load("results_frequency.json")["all"]
    fv = [freq[str(k)] for k in KS]
    lp, lf = load("results_logreg_past.json"), load("results_logreg_full.json")  # C chosen on val
    rows = [("Frequency (no context; same both protocols)", fv, fv),
            (f"LogReg past-only (C={lp['C']:g}): live-draft model", None, [lp["test"][str(k)] for k in KS]),
            (f"LogReg full-context, other 19 slots (C={lf['C']:g})", [lf["test"][str(k)] for k in KS], None)]
    for key, label in (("phase1", "B bagged (bootstrap)"), ("phase2", "E bagged (bootstrap)"),
                       ("phase3", "B seed ensemble (full train, no bootstrap)")):
        try:
            r = load(f"results_{key}.json")
        except FileNotFoundError:
            continue
        rows.append((f"{label}: single-member mean ± std", None, None, r))
        rows.append((f"{label}: ensemble of {r['n']}", r["test_full"]["ensemble"], r["test_causal"]["ensemble"]))
    md = ["## Final table (test, 463 games, top-1 / top-3 / top-5 in %)", "",
          "| Model | Full context | Causal (live draft) |", "|---|---|---|"]
    out = []
    for row in rows:
        if len(row) == 4:
            r = row[3]
            cells = [" / ".join(f"{100 * m:.1f}±{100 * s:.1f}" for m, s in zip(r[f"test_{p}"]["mean"], r[f"test_{p}"]["std"]))
                     for p, _ in PROTOCOLS]
            out.append({"model": row[0], "full": r["test_full"]["mean"], "causal": r["test_causal"]["mean"]})
        else:
            cells = [f3(v) if v else "n/a" for v in row[1:3]]
            out.append({"model": row[0], "full": row[1], "causal": row[2]})
        md.append(f"| {row[0]} | {cells[0]} | {cells[1]} |")
    json.dump(out, open("results_final.json", "w"), indent=2)
    write_section("FINAL", "\n".join(md))
    print("\n".join(md))

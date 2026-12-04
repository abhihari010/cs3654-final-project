"""
Shared evaluation helpers: top-k accuracy (is the champion actually chosen among the model's k best guesses?)
and writing a summary section to RESULTS.md.
"""
import re
import numpy as np


def topk_accuracy(rankings, targets, ks=(1, 3, 5)):
    """
    rankings: (N, V) array/list where rankings[i] is a list of champion ids
              sorted most-likely-first (full ranking or at least top max(ks)).
    targets:  (N,) array of true champion ids.
    Returns dict {k: accuracy}
    """
    rankings = np.asarray(rankings)
    targets = np.asarray(targets)
    n = len(targets)
    out = {}
    for k in ks:
        hits = 0
        topk = rankings[:, :k]
        for i in range(n):
            if targets[i] in topk[i]:
                hits += 1
        out[k] = hits / n
    return out


def scores_to_topk_accuracy(scores, targets, ks=(1, 3, 5)):
    """
    scores: (N, V) array of per-class scores/probabilities (higher = more likely).
    targets: (N,) array of true champion ids.
    """
    scores = np.asarray(scores)
    kmax = max(ks)
    # argsort descending, take top kmax
    top = np.argsort(-scores, axis=1)[:, :kmax]
    return topk_accuracy(top, targets, ks=ks)


def write_section(key, body):
    """Replace (or append) the <!-- key --> ... <!-- /key --> block in RESULTS.md.

    RESULTS.md is a human-readable log the training/evaluation scripts write next to their results_*.json
    files; it is generated, so it is not committed (see .gitignore)."""
    try:
        text = open("RESULTS.md", encoding="utf-8").read()
    except FileNotFoundError:
        text = "# model results\n"
    block = f"<!-- {key} -->\n{body}\n<!-- /{key} -->"
    pat = re.compile(rf"<!-- {key} -->.*?<!-- /{key} -->", re.S)
    text = pat.sub(lambda _: block, text) if pat.search(text) else text.rstrip() + "\n\n" + block + "\n"
    open("RESULTS.md", "w", encoding="utf-8").write(text)

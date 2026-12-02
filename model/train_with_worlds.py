"""
Phase 4: config E bagged ensemble of 8, retrained with the 72 Worlds 2026 Main Event games added to train
(DATA=processed_worlds.npz, built by build_worlds_data.py). Hyperparameters, seeds and bootstrap are exactly
phase 2's; val/test are unchanged, so results_phase4.json is directly comparable to results_phase2.json.
Same retry/resume behaviour as train_ensembles.py. Members go to runs/p4_bagE_worlds_s1..8.

  python train_with_worlds.py   -> results_phase4.json, RESULTS.md section "phase4"
"""
import os
import subprocess
import sys

os.environ["DATA"] = "processed_worlds.npz"  # inherited by train_mlm.py and ensemble.py
from train_ensembles import COMMON, E_EXTRA, SEEDS, log, run_jobs  # noqa: E402

PREFIX = "runs/p4_bagE_worlds_s"
TITLE = "Phase 4: config E bagged, retrained with Worlds 2026 Main Event (72 games) added to train"

if __name__ == "__main__":
    assert os.path.exists("processed_worlds.npz"), "run build_worlds_data.py first"
    log("phase4 start")
    failed = run_jobs({f"{PREFIX}{s}": {"BOOTSTRAP": "1", **E_EXTRA, "SEED": str(s)} for s in SEEDS})
    r = subprocess.run([sys.executable, "ensemble.py", "phase", "phase4", TITLE, f"{PREFIX}*[0-9]"])
    log(f"phase4 report written (exit {r.returncode}); failed members: {failed or 'none'}")

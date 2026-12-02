"""
Phase 5: config E bagged ensemble of 8 with earlier-game picks of the series as input (LOCKED=1, locked.npz from
build_locked.py). Hyperparameters, seeds, bootstrap and data split are exactly phase 2's, so the only change is
the extra input. Same retry/resume behaviour as train_ensembles.py. Members go to runs/p5_bagE_locked_s1..8.

  python train_locked.py   -> results_phase5.json, RESULTS.md section "phase5" (unfiltered; eval_locked.py adds the filter)
"""
import os
import subprocess
import sys

os.environ["LOCKED"] = "1"  # inherited by train_mlm.py
from train_ensembles import E_EXTRA, SEEDS, log, run_jobs  # noqa: E402

PREFIX = "runs/p5_bagE_locked_s"
TITLE = "Phase 5: config E bagged, with earlier-game picks of the series as input"

if __name__ == "__main__":
    assert os.path.exists("locked.npz"), "run build_locked.py first"
    log("phase5 start")
    failed = run_jobs({f"{PREFIX}{s}": {"BOOTSTRAP": "1", **E_EXTRA, "SEED": str(s)} for s in SEEDS})
    r = subprocess.run([sys.executable, "ensemble.py", "phase", "phase5", TITLE, f"{PREFIX}*[0-9]"])
    log(f"phase5 report written (exit {r.returncode}); failed members: {failed or 'none'}")

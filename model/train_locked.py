"""
Phase 5: the phase 2 ensemble (8 config E transformers) retrained with the champions from earlier games of the
series as extra input (locked.npz from build_locked.py). Settings, seeds, resampling and data split are the same as
phase 2, so the extra input is the only change. Models are saved to runs/p5_bagE_locked_s1..8.

Usage:
  python train_locked.py   -> results_phase5.json   (then: python eval_locked.py, for results with the fearless filter)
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

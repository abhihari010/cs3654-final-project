"""
Phase 4 (side experiment): the phase 2 ensemble retrained with the 72 Worlds 2026 games added to the training
data (processed_worlds.npz from build_worlds_data.py). Settings, seeds and resampling are the same as phase 2 and
the validation and test sets are unchanged, so results_phase4.json compares directly with results_phase2.json.
Models are saved to runs/p4_bagE_worlds_s1..8.

Usage:
  python train_with_worlds.py   -> results_phase4.json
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

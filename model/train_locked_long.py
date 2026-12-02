"""
Phase 6: phase 5 (config E bagged ensemble of 8, earlier-game picks as input) trained longer.
Phase 5 members peaked at epochs 80-99 and four of eight ran into the 100-epoch cap, so they were likely still
improving. Here the cap is 200 epochs (cosine decay now runs to 0 at epoch 200; warmup, patience 8 after epoch 20,
seeds, bootstrap and split unchanged), so the only change is the training length. Members go to
runs/p6_bagE_locked_long_s1..8. Selection stays on validation: compare phase 6 vs phase 5 on val before reading test.

  python train_locked_long.py   -> results_phase6.json, RESULTS.md section "phase6" (unfiltered)
"""
import os
import subprocess
import sys

os.environ["LOCKED"] = "1"  # inherited by train_mlm.py
from train_ensembles import E_EXTRA, SEEDS, log, run_jobs  # noqa: E402

PREFIX = "runs/p6_bagE_locked_long_s"
TITLE = "Phase 6: phase 5 trained longer (200-epoch cap)"
LONG = dict(EPOCHS="200")  # overrides COMMON's EPOCHS=100 (env_extra is applied after COMMON)

if __name__ == "__main__":
    assert os.path.exists("locked.npz"), "run build_locked.py first"
    log("phase6 start")
    failed = run_jobs({f"{PREFIX}{s}": {"BOOTSTRAP": "1", **E_EXTRA, **LONG, "SEED": str(s)} for s in SEEDS})
    r = subprocess.run([sys.executable, "ensemble.py", "phase", "phase6", TITLE, f"{PREFIX}*[0-9]"])
    log(f"phase6 report written (exit {r.returncode}); failed members: {failed or 'none'}")

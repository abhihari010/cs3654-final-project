"""
Phase 6: phase 5 trained for longer, up to 200 epochs instead of 100. In phase 5, half of the 8 models were still
improving when they reached the 100-epoch limit. Everything else is unchanged (the learning-rate schedule is
stretched to the new length). Models are saved to runs/p6_bagE_locked_long_s1..8. Phase 6 was compared with
phase 5 on the validation set only, before looking at test results.

Usage:
  python train_locked_long.py   -> results_phase6.json   (then: python eval_locked.py 6)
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

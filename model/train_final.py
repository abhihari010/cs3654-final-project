"""
Trains the final model (phase 7), then the role experiment (phase 8), one after the other (running both at once
does not fit in a laptop's memory). Both use the phase 6 setup: an ensemble of 8 config E transformers, each
trained on a different resample of the training series, reading earlier-game champions as input, for up to 200
epochs.
  phase 7: earlier-game champions credited to the correct team (locked_v2.npz). This is the final model.
  phase 8: phase 7 + each champion's role shares as input (role_prior.npy). It did not help, so it is not used.

Models are saved to runs/p7_bagE_lockedv2_long_s1..8 and runs/p8_bagE_lockedv2_roles_long_s1..8. Finished models
are skipped and interrupted ones resume, so you can just run the script again after a crash.

Usage:
  python train_final.py   -> results_phase7.json, results_phase8.json
                             (then: python eval_locked.py 7 / 8, for results with the fearless filter)
Needs locked_v2.npz (build_locked.py v2) and role_prior.npy (build_roles.py).
"""
import os
import subprocess
import sys

os.environ["LOCKED"] = "1"  # inherited by train_mlm.py
from train_ensembles import E_EXTRA, SEEDS, log, run_jobs  # noqa: E402

BASE = dict(BOOTSTRAP="1", **E_EXTRA, EPOCHS="200", LOCKED_FILE="locked_v2.npz")
PHASES = [
    ("phase7", "Phase 7: phase 6 with corrected earlier-game team sides (locked_v2.npz)",
     "runs/p7_bagE_lockedv2_long_s", {}),
    ("phase8", "Phase 8: phase 7 + per-champion role prior (ROLES=1)",
     "runs/p8_bagE_lockedv2_roles_long_s", dict(ROLES="1")),
]

if __name__ == "__main__":
    assert os.path.exists("locked_v2.npz") and os.path.exists("role_prior.npy"), "run build_locked.py v2 and build_roles.py"
    for key, title, prefix, extra in PHASES:
        log(f"{key} start")
        failed = run_jobs({f"{prefix}{s}": {**BASE, **extra, "SEED": str(s)} for s in SEEDS})
        r = subprocess.run([sys.executable, "ensemble.py", "phase", key, title, f"{prefix}*[0-9]"])
        log(f"{key} report written (exit {r.returncode}); failed members: {failed or 'none'}")

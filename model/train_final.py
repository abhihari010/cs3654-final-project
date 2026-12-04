"""
Phases 7 and 8, run one after the other (both at once would not fit in memory on the CPU laptop). Both are phase 6
(config E bagged ensemble of 8, earlier-game picks as input, 200-epoch cap, same seeds, bootstrap and split) with:

  phase 7: locked_v2.npz, i.e. the earlier-game side tokens fixed (build_locked.py v2). Effect of the fix alone.
  phase 8: phase 7 + the per-champion role prior (ROLES=1, role_prior.npy from build_roles.py). The role
           experiment, compared with phase 7.

Members go to runs/p7_bagE_lockedv2_long_s1..8 and runs/p8_bagE_lockedv2_roles_long_s1..8. Idempotent (finished
members are skipped, dead ones resume from ckpt_last.pt), so rerun it after an interruption.

  python train_final.py   -> results_phase7.json, results_phase8.json (unfiltered; eval_locked.py 7|8 adds the fearless filter)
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

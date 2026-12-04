"""
Trains phases 1-3: 3 ensembles x 8 members, 8 training processes at once (2 threads each).
Idempotent: members that already have results.json are skipped, members that
die are relaunched (train_mlm.py resumes from OUT/ckpt_last.pt), up to 2 retries.
After each phase: ensemble.py writes results_<phase>.json.
"""
import os
import subprocess
import sys
import time

COMMON = dict(USE_CONTEXT="0", THREADS="2", EPOCHS="100", WARMUP="3", BATCH="64", LR="1e-3",
              INIT002="1", EVAL_TEST="1")
E_EXTRA = dict(PRELN="1", MASKING="mixed", MASK_K="3")
PHASES = [
    ("phase1", "Phase 1: config B bagged (bootstrap over train matches, conditioning OFF)", "runs/p1_bagB_s", dict(BOOTSTRAP="1")),
    ("phase2", "Phase 2: config E bagged (bootstrap over train matches, conditioning OFF)", "runs/p2_bagE_s", dict(BOOTSTRAP="1", **E_EXTRA)),
    ("phase3", "Phase 3: config B seed ensemble (full train set, no bootstrap)", "runs/p3_seedB_s", dict(BOOTSTRAP="0")),
]
SEEDS = range(1, 9)
MAX_RETRIES = 2


def log(msg):
    """Print a timestamped message and append it to runs/train_ensembles.log."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open("runs/train_ensembles.log", "a") as f:
        f.write(line + "\n")


def launch(out, env_extra, attempt):
    """Start one train_mlm.py run in the background with the given settings; output goes to <out>.log."""
    env = {**os.environ, **COMMON, **env_extra, "OUT": out}
    logf = open(f"{out}.log", "a")
    logf.write(f"\n===== attempt {attempt} =====\n")
    logf.flush()
    return subprocess.Popen([sys.executable, "train_mlm.py"], env=env, stdout=logf, stderr=subprocess.STDOUT)


def run_jobs(jobs, max_par=8):
    """jobs: {out_dir: env overrides}. Runs at most max_par at once; a dead job is relaunched
    (train_mlm.py resumes from ckpt_last.pt) up to MAX_RETRIES times. Returns the failed out dirs."""
    queue = [o for o in jobs if not os.path.exists(f"{o}/results.json")]
    attempts, running, failed = {o: 0 for o in queue}, {}, []
    while queue or running:
        while queue and len(running) < max_par:
            o = queue.pop(0)
            running[o] = launch(o, jobs[o], attempts[o])
        time.sleep(15)
        for o, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[o]
            if p.returncode == 0 and os.path.exists(f"{o}/results.json"):
                log(f"  {o} done")
            elif attempts[o] < MAX_RETRIES:
                attempts[o] += 1
                log(f"  {o} died (exit {p.returncode}); retry {attempts[o]}/{MAX_RETRIES} from checkpoint")
                queue.insert(0, o)
            else:
                log(f"  {o} FAILED after {MAX_RETRIES} retries; continuing without it")
                failed.append(o)
    return failed


if __name__ == "__main__":
    for key, title, prefix, extra in PHASES:
        log(f"{key} start")
        failed = run_jobs({f"{prefix}{s}": {**extra, "SEED": str(s)} for s in SEEDS})
        r = subprocess.run([sys.executable, "ensemble.py", "phase", key, title, f"{prefix}*[0-9]"])
        log(f"{key} report written (exit {r.returncode}); failed members: {failed or 'none'}")
    r = subprocess.run([sys.executable, "ensemble.py", "final"])
    log(f"ALL PHASES DONE; final table exit {r.returncode}")

#!/usr/bin/env python3
import os, itertools, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# ------------ Paths ------------
GEM5    = os.path.expanduser("~/gem5/build/X86/gem5.opt")
CONFIG  = os.path.expanduser("~/Ass_3/script/config.py")
WORK    = os.path.expanduser("~/Ass_3/script")
RESULTS = Path(os.path.expanduser("~/Ass_3/create"))
RESULTS.mkdir(parents=True, exist_ok=True)

# ------------ Parameters (yours) ------------
BPS      = ["off", "tournament", "local"]
mem      = ["on", "off"]
rob_vals = [128, 256]
issue    = [4, 8]
l1_size  = ["16kB", "32kB"]
l1_ass   = [2, 4]
l2_ass   = [8, 16]
l2_size  = ["256kB","512kB"]
prefet   = ["stride"]
repl     = ["lru", "fifo"]

workloads = {
    "compute": {"bin": os.path.join(WORK, "compute"), "options": "s"},
    "link":    {"bin": os.path.join(WORK, "link"),    "options": "s"},
    "memory":  {"bin": os.path.join(WORK, "memory"),  "options": "s"},
}

# ------------ Job builder ------------
def make_job(pr, r, bp, iss, rob, l1s, l2s, l1a, l2a, mdp, wname, wbin, wopt):
    stats  = RESULTS / f"stats_{bp}_ROB{rob}_issue_{iss}_l1A_{l1a}_l2A_{l2a}_l1s_{l1s}_l2s_{l2s}_prefetcher_{pr}_repl_{r}_workload_{wname}_memDep_{mdp}.txt"
    outdir = RESULTS / f"m5out_{bp}_ROB{rob}_ISS{iss}_L1A{l1a}_L2A{l2a}_L1{l1s}_L2{l2s}_PR{pr}_RP{r}_WL{wname}_MD{mdp}"
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        GEM5,
        f"--stats-file={stats}",
        f"--outdir={outdir}",            # isolate per-run m5out
        CONFIG,
        "--bp", bp,
        "--bina", wbin,
        "--options", str(wopt),
        "--iss", str(iss),
        "--rob", str(rob),
        "--l1a", str(l1a),
        "--l2a", str(l2a),
        "--l1s", l1s,
        "--l2s", l2s,
        "--pr", pr,
        "--rep", r,
        "--mp", mdp,
    ]
    return cmd, stats, outdir

# ------------ Runner for a single job ------------
def run_one(job):
    cmd, stats, outdir = job
    # Per-run logs (helpful on WSL to debug failures)
    stdout_log = Path(outdir) / "stdout.log"
    stderr_log = Path(outdir) / "stderr.log"
    try:
        with open(stdout_log, "wb") as out, open(stderr_log, "wb") as err:
            subprocess.run(cmd, check=True, stdout=out, stderr=err)
        print(f"[OK] {stats}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERR] {stats} -> exit {e.returncode}")
        return False
    except Exception as e:
        print(f"[ERR] {stats} -> {e}")
        return False

def main():
    # Build all jobs (cartesian product of your params + workloads)
    jobs = []
    for pr, r, bp, iss, rob, l1s, l2s, l1a, l2a, mdp in itertools.product(
        prefet, repl, BPS, issue, rob_vals, l1_size, l2_size, l1_ass, l2_ass, mem
    ):
        for wname, wl in workloads.items():
            jobs.append(make_job(pr, r, bp, iss, rob, l1s, l2s, l1a, l2a, mdp, wname, wl["bin"], wl["options"]))

    print(f"[INFO] total runs: {len(jobs)}")

    # Concurrency: default to half your cores to be gentle; override via env
    default_workers = max(1, (os.cpu_count() or 2) // 2)
    max_workers = int(os.environ.get("MAX_WORKERS", default_workers))
    print(f"[INFO] parallel workers: {max_workers}")

    ok = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for success in ex.map(run_one, jobs):
            ok += bool(success)

    print(f"[DONE] success: {ok}/{len(jobs)}")
    print(f"[INFO] Stats and m5out folders in: {RESULTS}")

if __name__ == "__main__":
    main()

"""Minimal multi-GPU job runner (for a6000: 3x RTX A6000, no scheduler).

  nohup python gpuq_multi.py queue/ 0,1,2 > runs/gpuq_multi_log.txt 2>&1 &

- Job files: queue/*.txt, processed in sorted filename order; one shell command per line.
  A line is skipped if the path after "--out" already exists (resumable; new job files can be
  added while it runs).
- Runs at most P jobs per GPU (P read each loop from queue/P, default 6); each job gets
  CUDA_VISIBLE_DEVICES set to one GPU.
- `touch queue/PAUSE` pauses launching; `touch queue/STOP` makes the runner exit after its
  running jobs finish. Failed jobs are appended to runs/gpuq_failed.txt.
"""
import os, re, subprocess, sys, time

QDIR = sys.argv[1] if len(sys.argv) > 1 else "queue"
GPUS = [int(g) for g in (sys.argv[2] if len(sys.argv) > 2 else "0").split(",")]
POLL = 5


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def out_of(cmd):
    m = re.search(r"--out\s+(\S+)", cmd)
    return m.group(1) if m else None


def pending(launched):
    jobs = []
    for f in sorted(os.listdir(QDIR)):
        if f.endswith(".txt"):
            for line in open(os.path.join(QDIR, f)):
                c = line.strip()
                if c and not c.startswith("#"):
                    o = out_of(c)
                    if c not in launched and not (o and os.path.exists(o)):
                        jobs.append(c)
    return jobs


def main():
    running = {g: [] for g in GPUS}  # gpu -> [(Popen, cmd)]
    launched = set()
    os.makedirs("runs", exist_ok=True)
    while True:
        for g in GPUS:
            still = []
            for p, c in running[g]:
                rc = p.poll()
                if rc is None:
                    still.append((p, c))
                else:
                    log(f"done gpu{g} rc={rc}", out_of(c))
                    if rc != 0:
                        with open("runs/gpuq_failed.txt", "a") as fh:
                            fh.write(c + "\n")
            running[g] = still
        stop = os.path.exists(os.path.join(QDIR, "STOP"))
        if stop and not any(running.values()):
            log("STOP: exiting"); return
        try:
            P = int(open(os.path.join(QDIR, "P")).read().strip())
        except Exception:
            P = 6
        if not stop and not os.path.exists(os.path.join(QDIR, "PAUSE")):
            jobs = pending(launched)
            for g in GPUS:
                while jobs and len(running[g]) < P:
                    c = jobs.pop(0)
                    o = out_of(c)
                    if o:
                        os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                    p = subprocess.Popen(c, shell=True, env=env, stdout=subprocess.DEVNULL,
                                         stderr=open((o or "runs/job") + ".err", "w"))
                    running[g].append((p, c)); launched.add(c)
                    log(f"start gpu{g}", o)
            if not jobs and not any(running.values()):
                log("queue empty; idle")
        time.sleep(POLL)


if __name__ == "__main__":
    main()

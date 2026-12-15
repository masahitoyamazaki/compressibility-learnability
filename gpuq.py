"""Minimal polite GPU job queue (no scheduler on gpu-ut).

  nohup nice -n 19 python gpuq.py queue/ > runs/gpuq_log.txt 2>&1 &

- Job files: queue/*.txt, processed in sorted filename order; one shell command per line.
  A line is skipped if the path after "--out" already exists (so the queue is resumable and
  new job files can be dropped into queue/ while it runs).
- Runs at most P jobs concurrently (P read each loop from queue/P, default 10).
- Politeness: before launching a job it checks nvidia-smi. If any GPU compute process that is
  NOT one of ours is present, or used memory exceeds MEM_FRAC of total, it launches nothing
  and waits (running jobs are allowed to finish). Launching resumes after the GPU has been
  free of foreign processes for FREE_FOR seconds.
- `touch queue/PAUSE` pauses launching; `touch queue/STOP` makes the runner exit after its
  running jobs finish. Failed jobs are appended to runs/gpuq_failed.txt.
"""
import os, re, subprocess, sys, time

QDIR = sys.argv[1] if len(sys.argv) > 1 else "queue"
MEM_FRAC = 0.85
FREE_FOR = 120
POLL = 10


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def gpu_state():
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.split(",")
        pids = {int(l.split(",")[0]) for l in apps.strip().splitlines() if l.strip()}
        return pids, float(mem[0]) / float(mem[1])
    except Exception as e:  # nvidia-smi hiccup: be conservative
        log("nvidia-smi error", e)
        return None, 1.0


def descendants(pids):
    out = set(pids)
    try:
        ps = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True).stdout.split("\n")[1:]
        kids = {}
        for l in ps:
            if l.strip():
                p, pp = map(int, l.split())
                kids.setdefault(pp, []).append(p)
        stack = list(pids)
        while stack:
            for c in kids.get(stack.pop(), []):
                if c not in out:
                    out.add(c); stack.append(c)
    except Exception:
        pass
    return out


def pending_jobs():
    jobs = []
    for f in sorted(os.listdir(QDIR)):
        if f.endswith(".txt"):
            for line in open(os.path.join(QDIR, f)):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m = re.search(r"--out\s+(\S+)", line)
                if m and os.path.exists(m.group(1)):
                    continue
                jobs.append((line, m.group(1) if m else None))
    return jobs


def main():
    running = {}  # out -> Popen
    failed = set()  # failed jobs are not retried in this run
    free_since = time.time()
    waiting_logged = False
    while True:
        for out, pr in list(running.items()):
            if pr.poll() is not None:
                if pr.returncode != 0:
                    failed.add(out)
                    with open("runs/gpuq_failed.txt", "a") as fh:
                        fh.write(f"{pr.returncode}\t{pr.args}\n")
                del running[out]
        if os.path.exists(os.path.join(QDIR, "STOP")):
            if not running:
                log("STOP"); return
            time.sleep(POLL); continue
        try:
            P = int(open(os.path.join(QDIR, "P")).read())
        except Exception:
            P = 10
        jobs = [j for j in pending_jobs() if (j[1] or j[0]) not in running and (j[1] or j[0]) not in failed]
        if not jobs and not running:
            log("QUEUE_EMPTY"); return
        pids, frac = gpu_state()
        ours = descendants({p.pid for p in running.values()})
        foreign = None if pids is None else (pids - ours)
        if pids is None or foreign or frac > MEM_FRAC or os.path.exists(os.path.join(QDIR, "PAUSE")):
            free_since = time.time()
            if not waiting_logged:
                log(f"WAIT foreign={sorted(foreign) if foreign else foreign} memfrac={frac:.2f} running={len(running)}")
                waiting_logged = True
            time.sleep(POLL); continue
        if waiting_logged and time.time() - free_since < FREE_FOR:
            time.sleep(POLL); continue
        if waiting_logged:
            log("RESUME"); waiting_logged = False
        while jobs and len(running) < P:  # (failed jobs excluded above)
            cmd, out = jobs.pop(0)
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            running[out or cmd] = subprocess.Popen("exec " + cmd + " >/dev/null 2>>runs/gpuq_err.txt",
                                                   shell=True)
            log("START", out, f"(running={len(running)}, left={len(jobs)})")
        time.sleep(POLL)


if __name__ == "__main__":
    main()

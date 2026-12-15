"""Package 3: A (protocol calibration), B (H3 centre-coordinate curriculum), C (E1 core).
Writes queue/p3_{A,B,C}.txt for gpuq.py. Order: B first (cheapest, most informative), then A, then C."""
import os
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --compile reduce-overhead --eval_every 1000 --patience 0 --epochs 0"
os.makedirs("queue", exist_ok=True)

# A: compute-matched protocol (fixed 40k steps, no early stopping) x lr, at the cells that misbehaved
A = []
for s in [0, 1]:
    for G in ["UT4", "UT5", "Lamplighter"]:
        for L in [16, 24]:
            for N in [2 ** k for k in range(12, 20)]:
                for lr in ["3e-4", "1e-3", "3e-3"]:
                    out = f"runs/p3A/{G}_L{L}_N{N}_lr{lr}_s{s}.json"
                    A.append(f"{PY} --task group --group {G} --L {L} --n_train {N} --lr {lr} --steps 40000 --seed {s} {BASE} --out {out}")

# B: UT3 (and UT4) output variants: full nf / centre only / centre with abelian hint / abelian-then-centre
B = []
for s in [0, 1, 2]:
    for G, Ls in [("UT3", [8, 16, 24, 32]), ("UT4", [8, 16])]:
        for L in Ls:
            for N in [2 ** k for k in range(8, 18)]:
                for t in ["nf", "center", "center_hint", "abfirst"]:
                    out = f"runs/p3B/{G}_{t}_L{L}_N{N}_s{s}.json"
                    B.append(f"{PY} --task group --group {G} --L {L} --n_train {N} --target {t} --steps 20000 --seed {s} {BASE} --out {out}")

# C: E1 core: hierarchical vs flat over (D, K, K_top, n_top), zipf 1.0
C = []
for s in [0, 1]:
    for (D, K, Kt, nt) in [(2, 16, 16, 8), (2, 16, 256, 4), (3, 16, 256, 4), (3, 16, 1024, 4)]:
        for flat in [0, 1]:
            for N in [2 ** k for k in range(8, 18)]:
                out = f"runs/p3C/D{D}_K{K}_Kt{Kt}_flat{flat}_N{N}_s{s}.json"
                C.append(f"{PY} --task macro --D {D} --m 3 --K {K} --K_top {Kt} --n_top {nt} --k 8 --zipf 1.0 --flat {flat} "
                         f"--n_train {N} --steps 20000 --seed {s} {BASE} --out {out}")

for name, jobs in [("p3_1B", B), ("p3_2A", A), ("p3_3C", C)]:
    open(f"queue/{name}.txt", "w").write("\n".join(jobs) + "\n")
    print(name, len(jobs))

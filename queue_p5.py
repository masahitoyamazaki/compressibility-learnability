"""Package 5: chain source v2 -- when do intermediate statements help?
  A (p5k): more macros per intermediate level (K), D=4, deep=2
  B (p5s): instantiation -- references enter with a renaming of primitives (n_sub), D=3,4,5
  C (p5d): long thin chains, deep=1, b=4, D=5,10,20
Regimes top/all (+flat for C), N = 2^6..2^15 top-sample token budget, seeds 0,1, Protocol II 20k steps.
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead"
COM = "--task chain --K_top 1024 --zipf 1.0 --n_val 1024 --n_test 2048 --steps 20000"
Ns = [2 ** k for k in range(6, 16)]
J = []
for s in [0, 1]:
    for K, rs in [(64, 1.25), (256, 1.25), (1024, 1.25), (1024, 0.5)]:
        for r in ["top", "all"]:
            for N in Ns:
                J.append(f"{PY} {COM} --D 4 --K {K} --b 5 --deep 2 --reuse_s {rs} --regime {r} --n_train {N} --seed {s} {BASE} "
                         f"--out runs/p5k/K{K}_rs{rs}_{r}_N{N}_s{s}.json")
    for ns in [4, 64]:
        for D in [3, 4, 5]:
            for r in ["top", "all"]:
                for N in Ns:
                    J.append(f"{PY} {COM} --D {D} --K 16 --b 5 --deep 2 --reuse_s 1.25 --n_sub {ns} --regime {r} --n_train {N} --seed {s} {BASE} "
                             f"--out runs/p5s/D{D}_sub{ns}_{r}_N{N}_s{s}.json")
    for D in [5, 10, 20]:
        for r in ["top", "all", "flat"]:
            for N in Ns:
                J.append(f"{PY} {COM} --D {D} --K 16 --b 4 --deep 1 --reuse_s 1.25 --regime {r} --n_train {N} --seed {s} {BASE} "
                         f"--out runs/p5d/D{D}_{r}_N{N}_s{s}.json")
open("queue/p5_0chain.txt", "w").write("\n".join(J) + "\n"); print(len(J))

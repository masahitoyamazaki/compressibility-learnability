PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead"
J = []
for s in [0, 1]:
    for D in [2, 3, 4, 5, 6]:
        for r in ["top", "all", "flat"]:
            for N in [2 ** k for k in range(6, 16)]:
                J.append(f"{PY} --task chain --D {D} --K 16 --K_top 1024 --b 5 --deep 2 --reuse_s 1.25 --zipf 1.0 --regime {r} "
                         f"--n_train {N} --n_val 1024 --n_test 2048 --steps 20000 --seed {s} {BASE} --out runs/p4h/D{D}_{r}_N{N}_s{s}.json")
open("queue/p4_7h.txt", "w").write("\n".join(J) + "\n"); print(len(J))

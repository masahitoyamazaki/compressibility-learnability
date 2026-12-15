PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead"
J = []
for s in [0, 1]:
    for Kt in [256, 1024]:
        for flat in [0, 1]:
            for N in [2 ** k for k in range(8, 18)]:
                J.append(f"{PY} --task macro --D 4 --m 3 --K 16 --K_top {Kt} --n_top 2 --k 8 --zipf 1.0 --flat {flat} "
                         f"--n_train {N} --steps 20000 --seed {s} {BASE} --out runs/p4g/D4_K16_Kt{Kt}_flat{flat}_N{N}_s{s}.json")
open("queue/p4_6g.txt", "w").write("\n".join(J) + "\n"); print(len(J))

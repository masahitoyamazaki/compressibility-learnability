"""Package 9: experiments requested by the referee report of 2026-12-03 (run on a6000, 3x RTX A6000).
Protocol II (20k steps, lr 1e-3, no early stopping), as in packages 3-8.
  a  (comment 4) UT4 L=8,16, target 'topfirst': the top coordinate is output FIRST and the same
     auxiliary targets as byweight (weight-1 and weight-2 layers) AFTER it. Separates the effect of the
     auxiliary loss during training from the use of earlier output tokens as context during generation.
  b  (comment 5) T-eq on identical evaluation pairs, two ways: (i) T-nf models whose greedy normal forms
     of the two words are compared (--eq_pipe_eval), (ii) direct yes/no models, both under Protocol II.
  c  (comment 5) one-sided control: T-eq with only the first word as input (--eq_one_side).
  e  (comment 6) chain source with other generator seeds (src_seed 1, 2), novel-statement test.
  f  (comment 6) E1 with other generator seeds (src_seed 1, 2).
  h  (comment 6) E1 block-flat control (--flat 2): same level-1 macros as the hierarchical source, random
     top codewords over them (no reuse above level 1), full N grid, src_seed 0 (compare p3C / p4g).
  g  (comment 3) single-coordinate targets in UT4 (one weight-1 and one weight-2 entry; the top-only
     target 'center' exists in p8b), same input and the same one-integer output format.
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --steps 20000"
N19 = [2 ** k for k in range(8, 20)]
NEQ = [2 ** k for k in range(10, 18)]
EQG = ["UT3", "F2", "BS12", "Lamplighter"]
J = {k: [] for k in "abcefgh"}
for s in [0, 1, 2]:
    for L in [8, 16]:
        for N in N19:
            J["a"].append(f"{PY} --task group --group UT4 --L {L} --n_train {N} --target topfirst --gen_eval 1 --seed {s} {BASE} "
                          f"--out runs/p9a/UT4_topfirst_L{L}_N{N}_s{s}.json")
            for t in ["coord_01", "coord_02"]:
                J["g"].append(f"{PY} --task group --group UT4 --L {L} --n_train {N} --target {t} --gen_eval 1 --seed {s} {BASE} "
                              f"--out runs/p9g/UT4_{t}_L{L}_N{N}_s{s}.json")
    for G in EQG:
        for L in [8, 12]:
            for N in NEQ:
                J["b"].append(f"{PY} --task group --group {G} --L {L} --n_train {N} --target nf --eq_pipe_eval 1 --seed {s} {BASE} "
                              f"--out runs/p9b/{G}_nfpipe_L{L}_N{N}_s{s}.json")
                J["b"].append(f"{PY} --task eq --group {G} --L {L} --n_train {N} --seed {s} {BASE} "
                              f"--out runs/p9b/{G}_eqdirect_L{L}_N{N}_s{s}.json")
            for N in [2 ** 13, 2 ** 15, 2 ** 17]:
                J["c"].append(f"{PY} --task eq --group {G} --L {L} --n_train {N} --eq_one_side 1 --seed {s} {BASE} "
                              f"--out runs/p9c/{G}_oneside_L{L}_N{N}_s{s}.json")
CH = "--task chain --K_top 1024 --zipf 1.0 --n_val 1024 --n_test 2048 --gen_test 2048"
for src in [1, 2]:
    for s in [0, 1]:
        for D in [3, 4, 5]:
            for ns in [1, 64]:
                for r in ["top", "all"]:
                    for N in [2 ** 10, 2 ** 12, 2 ** 15]:
                        J["e"].append(f"{PY} {CH} --D {D} --K 16 --b 5 --deep 2 --reuse_s 1.25 --n_sub {ns} --regime {r} "
                                      f"--n_train {N} --src_seed {src} --seed {s} {BASE} "
                                      f"--out runs/p9e/D{D}_K16_sub{ns}_{r}_N{N}_src{src}_s{s}.json")
        for (D, K, Kt, nt) in [(3, 16, 256, 4), (3, 16, 1024, 4)]:
            for flat in [0, 1, 2]:
                for N in [2 ** 8, 2 ** 10, 2 ** 12]:
                    J["f"].append(f"{PY} --task macro --D {D} --m 3 --K {K} --K_top {Kt} --n_top {nt} --k 8 --zipf 1.0 "
                                  f"--flat {flat} --n_train {N} --src_seed {src} --seed {s} {BASE} "
                                  f"--out runs/p9f/D{D}_K{K}_Kt{Kt}_flat{flat}_N{N}_src{src}_s{s}.json")
for s in [0, 1]:
    for (D, K, Kt, nt) in [(3, 16, 256, 4), (3, 16, 1024, 4), (4, 16, 256, 2), (4, 16, 1024, 2)]:
        for N in [2 ** k for k in range(8, 18)]:
            J["h"].append(f"{PY} --task macro --D {D} --m 3 --K {K} --K_top {Kt} --n_top {nt} --k 8 --zipf 1.0 "
                          f"--flat 2 --n_train {N} --seed {s} {BASE} "
                          f"--out runs/p9h/D{D}_K{K}_Kt{Kt}_flat2_N{N}_s{s}.json")
if __name__ == "__main__":
    import os
    os.makedirs("queue", exist_ok=True)
    for i, k in enumerate("achbefg"):
        open(f"queue/p9_{i}{k}.txt", "w").write("\n".join(J[k]) + "\n")
        print(k, len(J[k]))
    print("total", sum(len(v) for v in J.values()))

"""Package 6: chain source, compositional generalisation. Same sources as p4h/p5, plus a test set of
2048 NOVEL top macros (same generating process, not in the training codebook): does training on
intermediate statements ("all") help on unseen compositions? gen_nll_bits_per_seq vs meta.gen_ref_bits.
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead"
COM = "--task chain --K_top 1024 --zipf 1.0 --n_val 1024 --n_test 2048 --gen_test 2048 --steps 20000"
Ns = [2 ** k for k in range(6, 16)]
J = []
for s in [0, 1]:
    for D in [3, 4, 5]:
        for ns in [1, 64]:
            for r in ["top", "all"]:
                for N in Ns:
                    J.append(f"{PY} {COM} --D {D} --K 16 --b 5 --deep 2 --reuse_s 1.25 --n_sub {ns} --regime {r} --n_train {N} --seed {s} {BASE} "
                             f"--out runs/p6/D{D}_K16_sub{ns}_{r}_N{N}_s{s}.json")
    for r in ["top", "all"]:
        for N in Ns:
            J.append(f"{PY} {COM} --D 4 --K 256 --b 5 --deep 2 --reuse_s 1.25 --regime {r} --n_train {N} --seed {s} {BASE} "
                     f"--out runs/p6/D4_K256_sub1_{r}_N{N}_s{s}.json")
    for D in [10, 20]:
        for r in ["top", "all"]:
            for N in Ns:
                J.append(f"{PY} {COM} --D {D} --K 16 --b 4 --deep 1 --reuse_s 1.25 --regime {r} --n_train {N} --seed {s} {BASE} "
                         f"--out runs/p6/thin_D{D}_{r}_N{N}_s{s}.json")
open("queue/p6_0gen.txt", "w").write("\n".join(J) + "\n"); print(len(J))

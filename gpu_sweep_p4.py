"""Package 4: experiments for the paper's open TODOs. Protocol II (fixed steps, no early stopping, lr 1e-3).
  a LSTM baseline | b one-bit centre targets (bandwidth test) | c UT4 scaffold variants (+ saved models for probing)
  d F2 T-eq prediction dumps | e scratchpad (chain-of-thought) T-nf | f E1 Zipf sweep"""
import os
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0"
CMP = "--compile reduce-overhead"
NS = [2 ** k for k in range(8, 18)]
J = {k: [] for k in "abcdef"}
for s in [0, 1, 2]:
    for L in [8, 16, 32]:
        for N in NS:
            for t in ["center_sign", "center_parity"]:
                J["b"].append(f"{PY} --task group --group UT3 --L {L} --n_train {N} --target {t} --steps 20000 --seed {s} {BASE} {CMP} --out runs/p4b/UT3_{t}_L{L}_N{N}_s{s}.json")
    for L in [8, 16]:
        for N in NS:
            for t in ["byweight", "hint_all"]:
                J["c"].append(f"{PY} --task group --group UT4 --L {L} --n_train {N} --target {t} --steps 20000 --seed {s} {BASE} {CMP} --out runs/p4c/UT4_{t}_L{L}_N{N}_s{s}.json")
    for L in [8, 12]:
        for N in [2 ** 15, 2 ** 16, 2 ** 17]:
            J["d"].append(f"{PY} --task eq --group F2 --L {L} --n_train {N} --steps 20000 --seed {s} --dump_preds 1 {BASE} {CMP} --out runs/p4d/F2_L{L}_N{N}_s{s}.json")
for t in ["nf", "center", "abfirst", "byweight", "hint_all"]:
    J["c"].append(f"{PY} --task group --group UT4 --L 8 --n_train 131072 --target {t} --steps 20000 --seed 0 {BASE} {CMP} "
                  f"--save_model runs/p4probe/UT4_{t}_L8.pt --out runs/p4probe/UT4_{t}_L8_N131072_s0.json")
for s in [0, 1]:
    for G in ["Z2", "Z4", "UT3", "UT4", "F2", "Lamplighter"]:
        for L in [8, 16, 32]:
            for N in NS:
                J["a"].append(f"{PY} --task group --group {G} --L {L} --n_train {N} --arch lstm --d 256 --layers 2 --steps 20000 --seed {s} {BASE} --out runs/p4a/{G}_L{L}_N{N}_lstm_s{s}.json")
    for G in ["UT3", "UT4", "F2", "BS12", "Lamplighter"]:
        for L in [16, 32]:
            for N in NS:
                J["e"].append(f"{PY} --task group --group {G} --L {L} --n_train {N} --target scratch4 --steps 20000 --seed {s} {BASE} {CMP} --out runs/p4e/{G}_scratch4_L{L}_N{N}_s{s}.json")
    for (D, K, Kt, nt) in [(2, 16, 16, 8), (2, 16, 256, 4), (3, 16, 256, 4), (3, 16, 1024, 4)]:
        for z in [0.5, 1.5]:
            for flat in [0, 1]:
                for N in NS:
                    J["f"].append(f"{PY} --task macro --D {D} --m 3 --K {K} --K_top {Kt} --n_top {nt} --k 8 --zipf {z} --flat {flat} "
                                  f"--n_train {N} --steps 20000 --seed {s} {BASE} {CMP} --out runs/p4f/D{D}_K{K}_Kt{Kt}_z{z}_flat{flat}_N{N}_s{s}.json")
os.makedirs("queue", exist_ok=True)
order = ["b", "c", "d", "e", "a", "f"]
for i, k in enumerate(order):
    open(f"queue/p4_{i}{k}.txt", "w").write("\n".join(J[k]) + "\n")
    print(k, len(J[k]))

"""Write the C6-chain job files: the core package-6 comparison (claim (4) of the abstract) at 25M parameters.

    python queue_c6chain.py gpu-ut > queue/c6chain_s0.txt    # seed 0, with --compile (H100)
    python queue_c6chain.py a6000  > queue/c6chain_s1.txt    # seed 1, without --compile (older torch)

Same sources and protocol as runs/p6 (D = 4, 5; K = 16; n_sub = 1 and 64; top vs all; N = 2^6 .. 2^15;
Protocol II, 20k steps, novel-statement test set of 2048), only the model is 512 x 8 (8 heads, ~25M)
instead of 128 x 4. Learning rate 1e-3, the value the C6 calibration chose for 25M on the group task
(runs/c6cal/); it was not recalibrated on the chain task. Each seed runs on one machine, so every
curve comes from one machine.
"""
import sys

host = sys.argv[1]
seed = {"gpu-ut": 0, "a6000": 1}[host]
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0" + (" --compile reduce-overhead" if host == "gpu-ut" else "")
COM = "--task chain --K_top 1024 --zipf 1.0 --n_val 1024 --n_test 2048 --gen_test 2048 --steps 20000"
MODEL = "--lr 1e-3 --d 512 --layers 8 --heads 8"
for D in [4, 5]:
    for ns in [1, 64]:
        for r in ["top", "all"]:
            for k in range(6, 16):
                N = 2 ** k
                print(f"{PY} {COM} --D {D} --K 16 --b 5 --deep 2 --reuse_s 1.25 --n_sub {ns} --regime {r} --n_train {N} "
                      f"--seed {seed} {BASE} {MODEL} --out runs/c6chain/D{D}_K16_sub{ns}_{r}_N{N}_d512_s{seed}.json")

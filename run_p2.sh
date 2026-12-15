#!/bin/bash
# Package 2 on the GPU box (run from ~/ccl_research). Resumable. No MPS; low priority.
export OMP_NUM_THREADS=1 TRITON_DEFAULT_FP_FUSION=1
mkdir -p runs/p2eq runs/p2cap runs/cache
P=${P:-10}
~/.venvs/ccl/bin/python gpu_sweep_p2.py > p2_cmds.txt
nohup nice -n 19 sh -c "~/.venvs/ccl/bin/python precompute_pools.py 16; echo POOLS_DONE; cat p2_cmds.txt | xargs -P $P -I{} sh -c \"{}\"; echo P2_DONE" > runs/p2_log.txt 2>&1 < /dev/null &
echo "launched P=$P"

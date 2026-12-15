#!/bin/bash
# Launch package 1 on the GPU box (run from ~/ccl_research). Resumable.
set -e
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log OMP_NUM_THREADS=1
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY runs/p1
pgrep -x nvidia-cuda-mps >/dev/null || nvidia-cuda-mps-control -d || true
~/.venvs/ccl/bin/python gpu_sweep_p1.py > p1_cmds.txt
P=${P:-10}
nohup nice -n 19 sh -c "cat p1_cmds.txt | xargs -P $P -I{} sh -c \"{}\"; echo P1_DONE" > runs/p1_log.txt 2>&1 < /dev/null &
echo "launched with P=$P"

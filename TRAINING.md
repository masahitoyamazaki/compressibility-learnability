# Model and training: complete, reproducible procedures

This file specifies how one model is built and trained. It mirrors Appendix F ("Model and
training: complete procedures") of `paper/main.tex`. Data generation is in `DATA_GENERATION.md`
(Appendix E); evaluation, checkpoint selection, aggregation and the sources of every table and
figure are in `EVALUATION.md` (Appendix G). If this file and the code disagree, the code
(`ccl/model.py`, `ccl/train.py`) is authoritative.

A **run** = one invocation of `python -m ccl.train …` = one configuration and one run seed `s`.
It regenerates its data, trains, evaluates, and writes one JSON file (`--out`).

Requirements: Python >= 3.8, PyTorch >= 2.0 (`torch.compile`, fused AdamW), NumPy; matplotlib for
analysis. Run from the repository root.

---

## 0. Where things are in the code

| What | Code |
|---|---|
| Transformer, LSTM | `ccl/model.py`: `Block`, `GPT`, `LSTMLM` |
| CLI options and defaults | `ccl/train.py` `main()` (`argparse` block) |
| Loss, teacher-forced exact match | `ccl/train.py`: `seq_losses`, `evaluate` |
| Per-field exact match (T-nf) | `ccl/train.py`: `field_exact` |
| Free-running greedy evaluation | `ccl/train.py`: `gen_eval`, `eq_pipe_eval` |
| Training loop, schedule, selection, early stopping | `ccl/train.py` `main()` after model construction |
| N\*(L), κ | `ccl/analyze.py` `n_star`; `ccl/analyze_nstar.py` (seed-mean); `ccl/analyze_p3.py`, `ccl/analyze_p4.py` (median-seed) |
| E1 / chain tables | `ccl/analyze_p3.py`, `ccl/analyze_p5.py`, `make_figures.py` (use `best_nll`) |
| Linear probes | `ccl/probe_ut4.py` |
| Sweeps (exact command lines) | `gpu_sweep_p1.py` … `gpu_sweep_p4.py`, `queue_p4g.py` … `queue_p9.py` |
| Job runners | `gpuq.py` (single GPU, polite), `gpuq_multi.py` (multi-GPU), `run_p1.sh`, `run_p2.sh` |

---

## 1. Model (`ccl/model.py`)

### 1.1 Transformer (`GPT`, `--arch gpt`, default)
`(d, layers, heads)` = `(128, 4, 4)` by default (`--d --layers --heads`); capacity check `(256, 6, 8)`.

For input tokens t_1..t_T:
1. `x_i = E[t_i] + P[i]` — learned token embedding `E ∈ R^{V×d}` and learned absolute position
   embedding `P ∈ R^{T_max×d}`. `T_max` = 1 + length of the longest sequence among the run's
   train, val, test and extra test sets (computed in `train.py`, so it varies slightly by run).
2. Per layer (pre-LN):
   `x = x + MHA(LN1(x))`, then `x = x + Linear(4d→d)(GELU(Linear(d→4d)(LN2(x))))`.
   - `MHA` = `nn.MultiheadAttention(d, h, batch_first=True)`, heads of width d/h, output projection.
   - Causal mask: boolean upper-triangular (`torch.triu(..., 1)`), so position i attends to 1..i.
   - `key_padding_mask` = positions holding `<pad>`.
   - GELU is PyTorch's default (exact erf).
3. Final `LayerNorm`, then `Linear(d → V, bias=False)` → logits. Output map **not** tied to `E`.

All LayerNorms: learned scale/shift, eps = 1e-5. Dropout = 0 everywhere.

### 1.2 Initialization (with `torch.manual_seed(s)`)
- `GPT._init` is applied to all modules: every `nn.Linear` (MLP layers, attention `out_proj`,
  output head) and both `nn.Embedding` tables get weights ~ N(0, 0.02²); their biases = 0.
- The attention's joint q/k/v projection (`in_proj_weight`, a raw parameter, not an `nn.Linear`)
  keeps PyTorch's default: Xavier-uniform weight, zero bias.
- LayerNorm: scale 1, shift 0.

### 1.3 Parameter count
`n_params()` excludes the position table: ≈ 0.80M for 128×4 (e.g. 804,352 for the E2 vocabulary),
≈ 4.8M for 256×6.

### 1.4 LSTM baseline (`LSTMLM`, `--arch lstm --d 256 --layers 2`)
Embedding (width 256, no position embedding) → 2-layer `nn.LSTM` (hidden 256) → LayerNorm →
`Linear(256 → V, bias=False)`. PyTorch default initialization.

---

## 2. Objective and optimization (`ccl/train.py`)

### 2.1 Loss
For a batch, T = set of target positions (loss mask = 1, see `DATA_GENERATION.md` §1.2).
`loss = Σ_{i∈T} −ln p(t_{i+1} | t_≤i) / |T|` — mean over **target tokens** in the batch (not per
sequence). Padded positions have mask 0.

### 2.2 Optimizer
`torch.optim.AdamW(lr=η, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1, fused=(device=="cuda"))`
over **all** parameters (embeddings, biases and LayerNorms are decayed too).
`η = --lr`, default 1e-3; protocol calibration uses {3e-4, 1e-3, 3e-3}.
Gradient clipping: `clip_grad_norm_(…, 1.0)` before every update.

### 2.3 Learning-rate schedule
`LambdaLR` with factor `f(σ) = min(1, (σ+1)/200) · ½(1 + cos(π·min(σ,S)/S))`, σ = number of
scheduler steps taken so far. Update t = 1..S therefore uses
`η_t = η · min(1, t/200) · ½(1 + cos(π(t−1)/S))`: linear warmup over 200 updates **multiplied by**
a cosine decay over the whole run (the cosine starts at update 1, not after warmup).

### 2.4 Batches
Training set fixed before training. Each update: `random.Random(s)` draws 128 indices uniformly
with replacement; the whole training set is pre-padded once to its maximum length (trailing pads do
not change causal predictions). No epochs, no reshuffling.

### 2.5 Number of updates S
- **Fixed-step protocol** (packages 3–13; called Protocol II in earlier versions): `--steps S --epochs 0 --patience 0`; S fixed (20k; 40k in the
  protocol calibration), no early stopping.
- **Early-stopping protocol** (packages 1–2; called Protocol I in earlier versions): `--epochs 100 --min_steps S_min --steps S_max --patience p`;
  `S = min(S_max, max(S_min, floor(100·N/128)))`.
  Early stopping: at an evaluation with update ≥ S_min, stop if validation exact match has not
  **strictly** improved for p consecutive evaluations, or if it is ≥ 0.999.
  The cosine schedule uses the planned S, so an early stop truncates it.

| Package | Protocol | Settings |
|---|---|---|
| 1 | early-stopping | S_max 20k, S_min 5k, p 5 |
| 2 | early-stopping | T-eq: S_max 20k, S_min 10k, p 10. Capacity check: S_max 40k, S_min 5k, p 5 (256×6, and 128×4 at N = 2^18, 2^19) |
| 3 | fixed-step | calibration (p3A): 40k, lr ∈ {3e-4, 1e-3, 3e-3}; others 20k |
| 4–10, 12 | fixed-step | 20k (package 12: `--positive 1`) |
| 11 | fixed-step | 20k; lr 1e-3 (512×8), 3e-4 (768×12); calibration (c6cal): lr ∈ {1e-4, 3e-4, 1e-3} |
| 13 | fixed-step | 20k; 512×8, lr 1e-3 (chain source) |

All packages: `--eval_every 1000`, batch 128, wd 0.1, warmup 200, clip 1.0.

---

## 3. Evaluation during training

Every `--eval_every` (1000) updates and after the last update, the model is evaluated on the
validation, test and extra test sets, and two evaluations are selected on the validation set
(`best`, `best_nll`); with `--gen_eval` / `--eq_pipe_eval` the best weights are also evaluated by
greedy generation. All of this, and everything computed from the result files (N\*, κ, N_2,
baselines, probes, tables, figures), is specified in **`EVALUATION.md`**.

---

## 4. Hardware, software, determinism

- Packages 1–8: one NVIDIA H100 NVL (host `gpu-ut`), several runs sharing the GPU (package 1 with
  NVIDIA MPS, `run_p1.sh`; later via `gpuq.py`, up to ~10 concurrent jobs, `queue/P`).
- Package 9: 3× NVIDIA RTX A6000 (host `a6000`) via `gpuq_multi.py`.
- Package 10: the H100 NVL as for packages 1–8 (commands in `runs/p10a/cmds.txt`).
- Package 11 (scale check, `queue_c6.py`): the calibration and 300 of the 768×12 runs on the H100 NVL;
  the 512×8 runs and the other 60 768×12 runs (seed 2 of five configurations) on the A6000s.
- Package 12 (positive monoids, `queue_p12.py`): the H100 NVL.
- Package 13 (chain source at 512×8, `queue_c6chain.py`): seed 0 on the H100 NVL, seed 1 on the A6000s.
- Compute: the per-run wall-clock times (`seconds` in the result files) of the 12,010 runs sum to
  about 2,410 h (about 870 h for packages 1–8, 10 and 12, 240 h for package 9, 1,000 h for package 11, 300 h for package 13); runs shared GPUs, so
  dedicated GPU time is smaller.
- On CUDA: `torch.set_float32_matmul_precision("high")` (TF32); packages 1–8 compile the loss with
  `torch.compile(mode="reduce-overhead")` (`--compile reduce-overhead`), as do packages 10 and 12, the calibration and 768×12 runs of package 11 on the H100 and seed 0 of package 13, except the LSTM
  runs of package 4; package 9 and the A6000 runs of packages 11 and 13 do not; AdamW
  fused.
- Data, initialization and batch order are fully determined by the seeds. Runs are **not** bitwise
  reproducible across GPU types / software versions (TF32, nondeterministic CUDA kernels).
- Library versions are not recorded in the result files.

---

## 5. Result file (`--out`)

```
{ "args":  {...full parsed command line...},
  "meta":  {group/source info, entropy, overlaps, sizes of extra sets, fixedL_gen, eq_pipe, ...},
  "n_params": int, "device": str, "seconds": float, "steps_run": int,
  "best": {...metrics at the selected evaluation...},
  "best_nll": {...}, "final": {...}, "history": [ {...one entry per evaluation...} ] }
```

## 6. Reproducing a run

```bash
# from the repository root; one fixed-step T-nf run (package 3 calibration cell UT4, L=16, N=2^15, seed 0)
python -m ccl.train --task group --group UT4 --L 16 --n_train 32768 --lr 1e-3 --steps 40000 \
  --eval_every 1000 --patience 0 --epochs 0 --seed 0 --device cuda --compile reduce-overhead --out run.json
# a whole package: generate its queue and run it
python queue_p9.py            # writes queue/p9_*.txt (one command per line)
nohup python gpuq_multi.py queue/ 0,1,2 > runs/gpuq_multi_log.txt 2>&1 &
# analysis
python -m ccl.analyze_nstar runs/p1 --metric fixedL_exact
```

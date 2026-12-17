# Is Human Mathematics Learnable Because It Is Compressible? — code and results

Code, run results and reproduction notes for the paper *Is Human Mathematics Learnable Because It Is
Compressible?* by Masahito Yamazaki (preprint; link to be added).

- `ccl/`: data generators, model, training and analysis (the package used for every run in the paper).
- `runs/`: the result JSON of every training run (one file per run, with its full command line), from
  which the paper's tables and figures are rebuilt (`EVALUATION.md` §6, `make_figures.py`).
  Model checkpoints are not included.
- Datasets: every training/validation/test set is regenerated deterministically by `ccl.train` from the
  run arguments. The exported datasets of all runs (1.7 GB) will be deposited on Zenodo (link to be added);
  see `DATA.md` for how to write any of them yourself.
- License: MIT (`LICENSE`).

**Training data:** there are no stored training files. Every dataset is generated from the run arguments and fixed seeds; the datasets of all paper runs have also been exported as readable files. See `DATA.md`.

## Layout

| Path | Contents |
|---|---|
| `ccl/groups.py` | Group panel: Z2, Z3, Z4, Z6, UT3 (Heisenberg), UT4, UT5, F2, BS12, Lamplighter, S4, A5. Exact normal forms. |
| `ccl/data.py` | Word-problem datasets (E2). Hierarchical / flat macro sources with exact entropy (E1); unique decodability is checked with Sardinas–Patterson. |
| `ccl/model.py` | Minimal pre-LN decoder-only transformer. |
| `ccl/datasets.py` | Builds the train / val / test sets of one run from its arguments (used by `train.py` and `export_data.py`). |
| `ccl/export_data.py` | Writes datasets to readable JSONL files and checks them against run JSONs. See `DATA.md`. |
| `ccl/train.py` | Trains one config and writes a JSON file (best/final/history). Since 2026-12-14 it builds its data through `ccl/datasets.py`; the paper runs used the earlier self-contained version, kept as `_archive/train_v20261203.py`. Both give identical results (checked on 2026-12-15 for all task types, including `--eq_one_side`, `--flat 2`, `--gen_eval` and `--eq_pipe_eval`). |
| `ccl/analyze.py` | Tables, N\*(L) estimates and figures for a run directory. |
| `ccl/analyze_e1_cost.py` | E1: N_2, the integrated learning curve C and their scaling with the description length (`runs/e1_cost.md`). |
| `ccl/analyze_p9.py` | Package-9 tables (`runs/p9_tables.md`). |
| `ccl/analyze_p12_p13.py` | Package-12 (positive monoids) and package-13 (chain source at 25M) tables. |
| `DATA_GENERATION.md` | Complete, reproducible data-generation procedures (paper appendix on data generation). |
| `TRAINING.md` | Complete model and training procedures (paper appendix on model and training). |
| `EVALUATION.md` | Complete evaluation, selection, aggregation and table/figure sources (paper appendix on evaluation). |
| `tests/test_groups.py` | Correctness tests. Run `python -m tests.test_groups`. |
| `pilot_sweep.sh` | Small local pilot (Apple M2, MPS). Validates the pipeline only. |
| `make_sweep.py` | Full sweep, emitted as one command per line. |
| `gpuq_multi.py` | Minimal multi-GPU job runner (one command per line in `queue/*.txt`; resumable). Used on a6000 for packages 9 and C6. |
| `queue_p9.py` | Writes the package-9 job files. Package 10 (`runs/p10a`) lists its commands in `runs/p10a/cmds.txt`. |
| `queue_c6.py` | Writes the C6 (larger-model) job files (package 11). |
| `queue_p12.py` | Writes the package-12 job files (T-nf on positive monoids). |
| `queue_c6chain.py` | Writes the package-13 job files (chain source at 512×8). |
| `check_eq_leak.py` | Majority-label lookup that bounds how much of the T-eq label is visible in one word. |

## Setup

Dependencies: `torch`, `numpy`, `matplotlib`.

Python >= 3.8 and PyTorch >= 2.0. The sweep scripts call the interpreter at `~/.venvs/ccl/bin/python`; change `PY` at the top of a script to use another one.

## Reproduce

```bash
python -m tests.test_groups
python -m ccl.train --task group --group UT3 --L 16 --n_train 4096 --steps 3000 --out runs/x.json
python -m ccl.train --task macro --D 2 --flat 0 --n_train 1024 --out runs/y.json
python -m ccl.analyze runs/pilot
```

## Metrics

- **E2:**
  - `exact` is the teacher-forced exact match of the whole normal form. This equals the greedy-decoding exact match, because greedy decoding fails exactly at the first wrong argmax.
  - `nll_bits_per_seq` is the summed NLL over target tokens.
  - `test_overlap_frac` is the fraction of test sequences that also appear in training. It is high for finite groups and very short L, so interpret those cells with care.
- **E1:**
  - `excess_bits_per_seq` = model NLL per sample − exact entropy of a sample (n_top · H(p)).
  - The entropy is exact because the codebook is uniquely decodable.
  - The flat control has the same codeword lengths and the same p, hence identical entropy. Only the description length of the source differs.

## The original full sweep

```bash
python make_sweep.py > sweep_commands.txt
```

This emits 6084 jobs. Each is a small model (0.8M or about 5M parameters) trained for 20k steps at batch size 128.

- **Suggested order:** the E2 core first: L ∈ {8, 16, 32}, d128×4 only, 3 seeds. Then extend L and model size.
- **Output:** each job writes one JSON. Aggregate with `python -m ccl.analyze runs/e2`.
- **Main deliverable:** N\*(L) per group, fitted as N\* ∝ L^κ. Compare κ with d/2 (H2a), h/2 (H2c) and "flat in d" (H2d) (hypothesis names as in the paper). For exponential-growth groups, show super-polynomial N\*(L).

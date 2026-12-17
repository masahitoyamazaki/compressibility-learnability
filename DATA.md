# Training data: where it is and how it is made

**Short version.** There are no stored training files behind the runs. `ccl.train` generates every
dataset when it starts, from the run arguments and fixed random seeds, and the result is identical on
every machine. For convenience, the datasets of all 12,010 runs in the paper (packages 1–13) have also been written
out as readable files (see "Exported datasets" below). You can also write any dataset yourself with
`ccl.export_data`.

## How a dataset is determined

The code that builds the data is `ccl/datasets.py` (`build_data`). Both `ccl.train` and
`ccl.export_data` call it.

| Set | Random seed | Depends on |
|---|---|---|
| train | `10000 + --seed` | data arguments, `--n_train`, `--seed` |
| validation | `55555` | data arguments, `--n_val` |
| test | `99999` | data arguments, `--n_test` |
| fixed-length test (group tasks) | `77777` | data arguments, `--n_test` |
| novel top-level statements (chain task, `--gen_test`) | `31337` | data arguments |
| the source itself (macro and chain tasks) | `--src_seed` | macro / chain arguments |
| T-eq word pools | train 11, val 22, test 33 | `--group`, `--L`, `--pool_pairs` |

The data arguments for each task:

| `--task` | Data arguments |
|---|---|
| `group` (E2, T-nf) | `--group --L --target --fixed_length --positive` |
| `eq` (E2, T-eq) | `--group --L --pool_pairs --eq_one_side` |
| `macro` (E1) | `--D --m --K --K_top --k --n_top --zipf --flat --src_seed` |
| `chain` (Mathlib-like) | `--D --K --K_top --k --b --deep --reuse_s --zipf --n_sub --regime --src_seed --gen_test` |

Model and optimizer arguments (`--d --layers --lr --steps ...`) do not affect the data.
The validation and test sets therefore do not depend on `--seed` or `--n_train`. All runs with the same data
arguments are evaluated on the same test examples.

**Prefix property.** Samples are drawn one after another from one random stream. So the training set for a
smaller `--n_train` is the first part of the training set for a larger one, with the same seed. This holds
for `group`, `macro` and `chain`; it does not hold for `eq`.
- For `group` and `macro`, `--n_train N` means the first N lines.
- For `chain`, `--n_train` is a token budget (N × the unwrapped length U), so the number of lines differs.
  `config.json` lists the line count for every N used.

## Exported datasets

**Location:** the exported files (2.0 GB compressed) will be deposited on Zenodo; the DOI will be
given in `README.md`. Until then, every dataset can be regenerated with `ccl.export_data`.

One directory per data configuration:

```
<task>/<config>/
  config.json                   data arguments, the runs that used this data, files, line counts, check results
  train_s<seed>.jsonl.gz        training set at the largest n_train used with this seed (group, macro, chain)
  train_s<seed>_N<n>.jsonl.gz   eq only: one file per n_train
  val.jsonl.gz
  test.jsonl.gz
  test_fixedL.jsonl.gz          group: words of length exactly L
  test_gen.jsonl.gz             chain: novel top-level statements
```

`config.json` → `train` → `<seed>` → `lines_for_n_train` gives, for each `n_train` used in a run, how many
leading lines of the training file that run trained on.

To find the data of one run, search the `runs` lists of the `config.json` files:

```bash
grep -l '"p8b/UT4_byweight_L16_N65536_s1.json"' */*/config.json
```

**Check.** For every run, the export recomputes the train/test overlap statistics that the run stored in
its result JSON (`test_overlap_frac`, `fixedL_overlap_frac`, `novel_overlap_frac`, and for chain
`n_train_seqs`). It compares them exactly (tolerance 1e-12). The result is in `config.json` → `check` and in
`export_log.jsonl`. A mismatch would mean the current code no longer reproduces that run's data.

### Line format

Each line is one example, `{"input": "...", "output": "..."}`, with tokens separated by spaces.
The model is trained to predict `output` given `input`. For macro samples, the whole sequence is predicted.

| Task | `input` | `output` |
|---|---|---|
| group | the word: `x0 X1 x1 ...` (`xi` = generator i, `Xi` = its inverse) | the normal form, e.g. `- 1 , 0 , 3` (fields separated by `,`; variant targets use `\|` between layers) |
| eq | `u <sep> v` (two words) | `yes` or `no` |
| eq, one-sided control | `u` | `yes` or `no` |
| macro | empty | the sample, primitives `p0 ... p7` |
| chain | the level token, e.g. `L3` (not scored) | the unwrapped statement, primitives `p0 ...` |

Example (UT3 = Heisenberg group, L = 8):

```
{"input": "x1 X0 X1 X1 x0 X0 x1 x1", "output": "- 1 , 0 , 1"}
```

The token vocabulary (id order) is stored in `config.json` → `files` → `vocab`.

## Writing a dataset yourself

No GPU and no torch are needed. numpy is needed only for `--task eq`.

```bash
# the arguments are those of ccl.train; model arguments are ignored
python -m ccl.export_data one --task group --group UT3 --L 16 --n_train 65536 --seed 0 --out data/ut3_L16
python -m ccl.export_data one --task chain --D 4 --K_top 1024 --n_sub 64 --regime all --n_train 4096 \
    --gen_test 2048 --out data/chain_D4

# all datasets of a set of runs, with the overlap check
python -m ccl.export_data index runs/p8b runs/p9a > idx.jsonl
python -m ccl.export_data plan idx.jsonl
python -m ccl.export_data all idx.jsonl --out data_export --jobs 8
```

The source definitions (macro codebooks, chain generators, group normal forms) live in `ccl/data.py` and
`ccl/groups.py`.

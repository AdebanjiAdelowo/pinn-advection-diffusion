# CUDA results on a Tesla T4

Evidence for the CUDA results reported in [REMOTE_GPU.md](../REMOTE_GPU.md). The files here were produced on Kaggle by the code of this repository at commit `00f43dc76da5c08e41d46c572ea21f7736726c9e`, with the launcher [kaggle/run_cuda.ipynb](../kaggle/run_cuda.ipynb) and two diagnostic notebooks that call the same entry point (`run_ab.main`).

The committed CPU results of the project are in [results/](../results/) and are not changed by anything in this directory.

## Contents

| Directory or file | What it is |
|---|---|
| `kaggle_2026-10-05_full/` | The reference CUDA experiment: smoke test, ten CUDA runs (formulations A and B, seeds 42, 0, 1, 2, 3, 15 000 iterations), and one CPU run of formulation A, seed 42 in the same session |
| `seed42_repro_2026-10-05/` | Diagnostic: formulation A and B, seed 42, trained twice in one fresh process |
| `seedorder_repro_2026-10-05/` | Diagnostic: seed 0 trained first, then seed 42, in one fresh process |
| `kaggle_2026-10-03_notebook_output.txt` | Printed output of an earlier complete session, of which no result files were retained |
| `checkpoints.json` | SHA-256 hashes of every trained network in the archives, and their pairwise comparisons |
| `archive_listings.json` | Complete listing of every source archive |
| `summary.json` | Every number reported in REMOTE_GPU.md, recomputed from the files above |
| `summarize.py` | The script that recomputes `summary.json` and the tables |
| `MANIFEST.json`, `MANIFEST.sha256` | Source and SHA-256 of every file |

## Source archives

The archives themselves are not in the repository. Their hashes are recorded so that a copy can be checked against them.

| Label | File | SHA-256 |
|---|---|---|
| K0 | `pinn-advection-diffusion-kaggle_20261005T105331Z_cuda_00f43dc.zip` (as downloaded; contains K1 and K2) | `a98f93df468a2cd5818b8decacd4bbbbe545f89555db498630960bc8986c8a93` |
| K1 | `pinn-advection-diffusion-kaggle_20261005T105331Z_cuda_00f43dc.zip` (inside K0; the complete session of 5 October) | `aea6261810c88655b959043eea4f0ab14eb3b2f169d7340caf29d8df4861a7f8` |
| K2 | `pinn-advection-diffusion-kaggle_20261005T103550Z_cuda_00f43dc.zip` (inside K0; an earlier session of the same day that stopped after the smoke test; not used) | `015a6728f4f62d93a72153f23e523c7811ce61a8684f39b11bc5d08f64565914` |
| D1 | `pinn-advection-diffusion-seed42-repro-T4-20261005T173731Z.zip` | `741514d64085b137934838e03d475b2ea9249508b25e5b00eb04f7560dc93506` |
| D2 | `pinn-advection-diffusion-seedorder-repro-T4-20261005T185539Z.zip` | `120465ae7caac2d4780f4327c162a3d1edb00d7a04673de701b89fe1972d082f` |
| N1 | `notebook0ec6b1e907.ipynb` (executed notebook of 3 October, with its printed outputs) | `6b1f919d88556e0e207c0433718f110ef4e07d7641dfa4a17300b758080ab353` |

## Where each file comes from

A verbatim copy is byte-identical to the archive member. A derived file is computed from the archives or from other files here; the last column says how.

| File | Kind | Source | Path in the source, or how it is derived |
|---|---|---|---|
| `archive_listings.json` | derived | K0, K1, K2, D1, D2 | the zip directory of each archive |
| `checkpoints.json` | derived | K1, D1, D2 | every *.pt checkpoint (hashed and compared; not copied) |
| `kaggle_2026-10-03_notebook_output.txt` | verbatim excerpt of printed cell outputs | N1 | stream outputs of cells [environment], [checkout], [tests], [full-cuda], [full-cpu], [full-compare], [full-package] |
| `kaggle_2026-10-05_full/cpu_reference/ab_results.csv` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/cpu_reference/ab_results.csv` |
| `kaggle_2026-10-05_full/cpu_reference/ab_results.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/cpu_reference/ab_results.json` |
| `kaggle_2026-10-05_full/environment_after_install.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/environment_after_install.json` |
| `kaggle_2026-10-05_full/environment_before_install.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/environment_before_install.json` |
| `kaggle_2026-10-05_full/full_cuda/ab_results.csv` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/full_cuda/ab_results.csv` |
| `kaggle_2026-10-05_full/full_cuda/ab_results.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/full_cuda/ab_results.json` |
| `kaggle_2026-10-05_full/full_cuda/comparison.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/full_cuda/comparison.json` |
| `kaggle_2026-10-05_full/git_status.txt` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/git_status.txt` |
| `kaggle_2026-10-05_full/nvidia_smi.txt` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/nvidia_smi.txt` |
| `kaggle_2026-10-05_full/pytest_log.txt` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/pytest_log.txt` |
| `kaggle_2026-10-05_full/run_metadata.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/run_metadata.json` |
| `kaggle_2026-10-05_full/smoke_summary.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/smoke_01/smoke_summary.json` |
| `kaggle_2026-10-05_full/smoke_table.json` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/smoke_table.json` |
| `kaggle_2026-10-05_full/smoke_table.txt` | verbatim copy | K1 | `kaggle_20261005T105331Z_cuda_00f43dc/smoke_table.txt` |
| `seed42_repro_2026-10-05/environment.json` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/environment.json` |
| `seed42_repro_2026-10-05/git_status.txt` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/git_status.txt` |
| `seed42_repro_2026-10-05/nvidia_smi.txt` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/nvidia_smi.txt` |
| `seed42_repro_2026-10-05/rep1/ab_results.csv` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/rep1/ab_results.csv` |
| `seed42_repro_2026-10-05/rep1/ab_results.json` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/rep1/ab_results.json` |
| `seed42_repro_2026-10-05/rep2/ab_results.csv` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/rep2/ab_results.csv` |
| `seed42_repro_2026-10-05/rep2/ab_results.json` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/rep2/ab_results.json` |
| `seed42_repro_2026-10-05/repro_summary.json` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/repro_summary.json` |
| `seed42_repro_2026-10-05/rng_state_log.json` | verbatim copy | D1 | `seed42-repro_20261005T173731Z/rng_state_log.json` |
| `seedorder_repro_2026-10-05/environment.json` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/environment.json` |
| `seedorder_repro_2026-10-05/git_status.txt` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/git_status.txt` |
| `seedorder_repro_2026-10-05/nvidia_smi.txt` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/nvidia_smi.txt` |
| `seedorder_repro_2026-10-05/repro_summary.json` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/repro_summary.json` |
| `seedorder_repro_2026-10-05/rng_state_log.json` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/rng_state_log.json` |
| `seedorder_repro_2026-10-05/seeds_0_42/ab_results.csv` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/seeds_0_42/ab_results.csv` |
| `seedorder_repro_2026-10-05/seeds_0_42/ab_results.json` | verbatim copy | D2 | `seedorder-repro_20261005T185539Z/seeds_0_42/ab_results.json` |
| `summarize.py` | script | none | recomputes summary.json and the tables of REMOTE_GPU.md |
| `summary.json` | derived | files of this directory and results/ab_results.json | written by `python cuda_results/summarize.py --write` |

`MANIFEST.json` holds the same mapping in machine-readable form, with the SHA-256 of every file.

## What is not committed

- **Checkpoints** (21 files, about 54 KB each). The claims that depend on them are equality claims, and `checkpoints.json` records the hash of the trained tensors of each one and the result of comparing them tensor by tensor. The checkpoints are in the archives.
- **Figures** of the reference run (four PNG files). They are not needed to support a reported number.
- **Per-run JSON records** (`runs/<F>_seed<S>.json`). Each is identical to the corresponding entry of the `ab_results.json` next to it, which was checked before leaving them out.
- **Archive K2**, the session that stopped after the smoke test.
- **The archives themselves** and the executed notebook.

## Checking

```bash
cd cuda_results && shasum -a 256 -c MANIFEST.sha256    # every file matches its recorded hash
python cuda_results/summarize.py                       # recompute and print every table
python -m pytest tests/test_cuda_results.py -q         # manifest, summary and documentation agree
```

## Reading these files

- A value from the session of 3 October is known to printed precision only. "Same to printed precision" in `summary.json` means that the value of 5 October, formatted the same way, gives the same digits.
- "Bit-for-bit" is used only where the trained tensors, the logged loss history and the diagnostics were compared and found exactly equal. No tolerance is used anywhere.
- Timings are comparable only within one session. The CPU reference used 2 threads.
- CUDA peak memory figures are allocator statistics of PyTorch. They are not comparable with memory figures of other backends.

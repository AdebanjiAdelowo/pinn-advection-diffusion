# Periodic boundary condition: provenance and reproduction evidence

Date of check: 7 December 2026. Branch: `audit/periodic-bc-provenance`.

Scope: the base PyTorch study (`pinn.py`, `diagnostics.py`, `run_ab.py`, `plot_ab.py`) and every result it reports. The DeepXDE extension (`deepxde_comparison.py`, `remote/`, `docs/DEEPXDE_EXTENSION_PROTOCOL.md`) is out of scope and was not checked.

The project is a study of how a PINN is formulated and trained on a problem with a known exact solution. Nothing here compares the PINN with a classical solver, and nothing here suggests the PINN is a better solver for this linear periodic PDE, which a Fourier method solves exactly.

## 1. The fix

| Commit | Date | Content |
|---|---|---|
| `0e257b2` | 2026-06-30 | Original PINN. Periodic loss on values only, `u(0,t) = u(1,t)` (formulation A) |
| `f234b1d` | 2026-09-14 | Documents the value-only limitation (no code change) |
| **`31ba7d6`** | 2026-09-21 | **Adds the derivative condition `u_x(0,t) = u_x(1,t)` (formulation B, now the default) and keeps A as `derivative_bc=False`; adds `diagnostics.py` and tests** |
| `597a3df` | 2026-09-21 | Commits the five-seed A/B results and figures |
| `c568e9f` | 2026-09-21 | README rewritten around those results |

The changes to `pinn.py` after `31ba7d6` (device selection, checkpoints, run directories) leave the loss and the order of random draws unchanged. Section 3 confirms this bit for bit.

## 2. Provenance of every reported result

"After fix" means produced by code containing the derivative-matching condition.

| Reported item | Produced by | Before or after fix | How it was established |
|---|---|---|---|
| `results/ab_results.json`, `.csv` (15 000 epochs, 5 seeds, A and B) | Working tree with source equal to `31ba7d6`; committed in `597a3df` | After | The JSON records `git_head f234b1d` with `git_dirty: true`, so the HEAD field alone is ambiguous. Its `source_sha256` for `pinn.py` and `diagnostics.py` equals those files at `31ba7d6`, and for `run_ab.py` at `597a3df`; `pinn.py` does not match `f234b1d`. |
| `results/ab_results_30000epochs.json`, `.csv` (post-hoc diagnostic) | Same source hashes as above | After | As above |
| `results/ab_seeds.png`, `results/periodicity_mismatch.png` | `plot_ab.py` at `597a3df`, from local checkpoints that were not kept | After, but not recorded in the file | No provenance in the PNG, and its mtime (19:33) is earlier than the JSON's (21:49). Checked by regeneration (section 3). |
| `pinn_result.png` | `0e257b2` (formulation A, seed 42) | **Before** (by design) | README labels it "Historical formulation A". Checked by retraining A at the current code (section 3). |
| README Results tables and bullet statements | Text from `c568e9f`, numbers from the JSON files | After | Every mean, sample SD, range, per-seed ratio and paired difference recomputed from the JSON matches the README. The CSVs agree with the JSON to within 7-digit rounding (max relative difference 4.6e-7). |
| `cuda_results/`, CUDA tables in `REMOTE_GPU.md` | Kaggle T4 at `00f43dc` | After (`31ba7d6` is an ancestor of `00f43dc`) | `git merge-base --is-ancestor`. Not rerun: no GPU here, and these are a device check, not the reported result. |

The only reported result that comes before the fix is `pinn_result.png`, and the README presents it as the historical value-only result, not as a result of the corrected formulation.

## 3. Regeneration with the current code

Environment: `uv` project (`pyproject.toml`, `uv.lock`), Python 3.12.2, torch 2.11.0, numpy 2.0.0, matplotlib 3.11.2, CPU only (`CUDA_VISIBLE_DEVICES=""`, `--device cpu`), macOS arm64, clean tree at `f5feaec`. Before running: 21 GB free disk, 18 GB RAM with 45 % free, load about 3.7 on 11 cores. Other sessions were active on the machine.

```bash
uv run python run_ab.py --seeds 42 0 1 2 3 --epochs 15000 --device cpu --run-id rerun_15000_cpu_f5feaec
uv run python plot_ab.py --run-dir results/rerun_15000_cpu_f5feaec
uv run python pinn.py --bc value --device cpu --run-id rerun_pinn_value_cpu_f5feaec
uv run python run_ab.py --seeds 42 --epochs 30000 --device cpu --run-id rerun_30000_seed42_cpu_f5feaec
```

Run directories under `results/*/` are git-ignored. The 15 000-epoch CSV is copied to [`evidence/rerun_2026-12-07_15000epochs_ab_results.csv`](evidence/rerun_2026-12-07_15000epochs_ab_results.csv).

### 3.1 Primary comparison, 15 000 epochs, five seeds

All 180 metric values in `ab_results.json` (10 runs × 18 metrics) are **identical**, compared as floats, between the committed file and the rerun. All 21 non-runtime columns of the CSV are byte-identical.

| Seed | A rel. L2, committed | A rel. L2, rerun | B rel. L2, committed | B rel. L2, rerun | B derivative mismatch RMS, committed = rerun |
|---|---|---|---|---|---|
| 42 | 5.140215e-3 | 5.140215e-3 | 2.326539e-3 | 2.326539e-3 | 5.524e-3 |
| 0 | 5.523044e-3 | 5.523044e-3 | 4.021700e-3 | 4.021700e-3 | 6.588e-3 |
| 1 | 6.086912e-3 | 6.086912e-3 | 1.283633e-2 | 1.283633e-2 | 1.817e-2 |
| 2 | 6.157305e-3 | 6.157305e-3 | 6.423168e-3 | 6.423168e-3 | 4.531e-3 |
| 3 | 5.283528e-3 | 5.283528e-3 | 8.204207e-3 | 8.204207e-3 | 1.110e-2 |

The aggregates are therefore unchanged: relative L2 of u is 5.64e-3 ± 0.46e-3 for A and 6.76e-3 ± 4.07e-3 for B; the RMS derivative mismatch is 1.31e-1 for A and 9.2e-3 for B; the PDE residual RMS is 3.9e-3 for A and 1.05e-2 for B.

Runtime is the one quantity that did not reproduce. The rerun took 240.5 s (A) and 240.6 s (B) per run on average, against 148 s and 164 s committed, because the machine was shared with other jobs. The README figures and the "about 11 % more time" for B remain those of the original sequential run and were not confirmed.

### 3.2 Figures

`ab_seeds.png` and `periodicity_mismatch.png` regenerated from the rerun checkpoints have the same size as the committed files and, on visual comparison, the same markers, curves and axis ranges. The bytes differ, and the differing pixels are in text and line antialiasing, consistent with a different matplotlib/font build. Since the networks are bit-identical, the committed figures show the corrected-formulation results they are captioned with.

`pinn_result.png` (formulation A, seed 42) retrained with the current code gives relative L2 5.140e-3 and a visually identical error field. It is not byte-identical with matplotlib 3.11.2, so the README's earlier "byte for byte" statement holds only for the September environment, which I could not recreate. The README now says this.

### 3.3 Post-hoc 30 000-epoch diagnostic

All five seeds were rerun, in two executions: seed 42 at `f5feaec` (spot check), and seeds 0 to 3 at `3a943c7` (clean tree, 8 sequential runs, 273 to 347 s each, about 40 min in total).

```bash
uv run python run_ab.py --seeds 42 --epochs 30000 --device cpu
uv run python run_ab.py --seeds 0 1 2 3 --epochs 30000 --device cpu
```

All 180 metric values (10 runs × 18 metrics) are identical to the committed `results/ab_results_30000epochs.json`. Relative L2 of u, committed = rerun:

| Seed | A | B |
|---|---|---|
| 42 | 3.070658e-3 | 1.699144e-3 |
| 0 | 6.702879e-3 | 1.541288e-3 |
| 1 | 6.487239e-3 | 2.822908e-3 |
| 2 | 4.442018e-3 | 1.767494e-3 |
| 3 | 3.061070e-3 | 3.045827e-3 |

The aggregates in the README (A 4.75e-3 ± 1.8e-3, B 2.18e-3 ± 0.70e-3) are therefore unchanged. Data for seeds 0 to 3: [`evidence/rerun_2026-12-07_30000epochs_seeds0-3_ab_results.csv`](evidence/rerun_2026-12-07_30000epochs_seeds0-3_ab_results.csv). This confirms that the numbers reproduce; it does not change the status of the 30 000-epoch study, which was decided after seeing the primary result.

## 4. Tests

`python -m pytest -q tests` in the uv environment, CPU only, run under a macOS sandbox profile that denies all outbound network traffic (`curl` to pypi.org confirmed blocked): **137 passed, 0 skipped, 0 failed**. Two tests were skipped until `nbformat` was added to the `dev` group.

In the working checkout, 5 tests fail for reasons outside the code:

- `tests/test_cuda_results.py` (2 tests) list `cuda_results/` on disk and pick up an untracked, git-ignored macOS `.DS_Store`.
- `tests/test_notebooks.py` (3 tests) run `git clone` on the repository, which fails on a stray ref file `.git/refs/heads/main 2` (a Finder or iCloud duplicate, with an invalid name).

On a copy without those two files, all tests pass. I did not delete either file. Removing `cuda_results/.DS_Store` is harmless. `.git/refs/heads/main 2` points at `db093f9` (5 October 2026), which is already in `main`'s history, so removing it loses no commits.

## 5. README and results changes

The result files under `results/` were not changed: the regeneration confirms them. README changes:

1. Overview: "The planned rerun will compare the two formulations over multiple seeds and against a conventional numerical baseline" was out of date, because the multi-seed comparison is already reported. It now says the five-seed comparison is reported and no comparison with a classical solver has been made.
2. Status table: "Verified so far" now includes the bit-for-bit reproduction with a link to this file. "Pending update" no longer lists the multi-seed A/B comparison, which is complete, and keeps only the classical baseline. The "Current status" label was left unchanged.
3. Historical A paragraph: adds that the December retrain reproduces 5.140e-3 but not the PNG bytes.
4. Usage and Tests: document the uv environment and that the suite runs offline on CPU.

## 6. Remaining limitations

- One PDE, one smooth initial condition, one network, untuned unit loss weights, five seeds, and two training budgets. Convergence is not shown.
- At the pre-specified 15 000-epoch budget, B does not reliably improve global L2 error (better for 2 seeds, worse for 3) and has a 1.9 to 3.4 times higher PDE residual. The fix corrects the formulation; it does not by itself improve accuracy.
- The 30 000-epoch result was chosen after seeing the primary result and is a diagnostic only.
- No classical numerical baseline has been run against the PINN. `fourier_reference.py` exists but belongs to the out-of-scope extension and is not used in any reported comparison.
- Bit-for-bit reproduction was shown on one machine and environment (macOS arm64, torch 2.11.0 CPU). A Kaggle CPU run of A, seed 42 at `00f43dc` gave 4.988e-3, not 5.140e-3, so the numbers depend on the platform at round-off level.
- Runtimes were not reproduced (shared machine).
- The DeepXDE extension is reported separately in [CLASSICAL_AND_DEEPXDE_COMPARISON.md](CLASSICAL_AND_DEEPXDE_COMPARISON.md).

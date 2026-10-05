# Running on a remote NVIDIA GPU

This document describes how to run the experiment of this repository on an NVIDIA GPU with CUDA. There are two launchers:

| Platform | Notebook |
|---|---|
| Google Colab | [colab/run_cuda.ipynb](colab/run_cuda.ipynb) |
| Kaggle | [kaggle/run_cuda.ipynb](kaggle/run_cuda.ipynb) |

Both notebooks are launchers. They check out a pinned commit and call the same scripts of this repository (`smoke.py`, `run_ab.py`, `plot_ab.py`) with the same arguments. Neither contains PINN code, and the experiment is the one run on CPU: same PDE, network, optimiser, schedule, loss weights, point counts and seeds. The notebooks differ only in checkout and setup, file paths, and how the results are packaged.

The numbers in the README are CPU results. Measured CUDA results are in the last section, [Measured results on a Tesla T4](#measured-results-on-a-tesla-t4), with the supporting files in [cuda_results/](cuda_results/).

## What stays the same on a GPU

- The network is initialised on CPU with the usual seed and then moved to the device.
- The initial, boundary and collocation points are drawn from the CPU random generator, in the same order as on CPU, and then moved. No random numbers are generated on the accelerator.
- The diagnostics evaluate the network on the device in float32. The exact reference solution is computed on CPU in float64.
- Checkpoints are saved as CPU tensors and load on a machine without a GPU.

For a given seed the initialisation and every sampled batch are therefore identical on CPU, MPS and CUDA. The trained networks are not bitwise identical: float32 round-off differs between devices and is amplified over 15 000 optimiser steps. Results from different devices are compared as distributions over seeds.

## The reference result

The reported relative $L^2$ error of about $5 \times 10^{-3}$ is:

| | |
|---|---|
| Formulation | A (value periodicity only) |
| Seed | 42 |
| Iterations | 15 000 |
| Device | CPU |
| Relative $L^2$ error | `5.1402146266e-03` (`results/ab_results.json`) |

Formulation B is the default of `pinn.py`, but it is not this number (B, seed 42: `2.3265e-03`). Over five seeds the committed CPU results are 5.64e-3 ± 0.46e-3 for A and 6.76e-3 ± 4.07e-3 for B, so the spread between seeds is large, in particular for B.

## The protocol

Both launchers follow the same steps. With the default `RUN_FULL = False`:

1. environment and GPU checks, which stop if CUDA is not available;
2. checkout of the commit named by `REF`, which must be a full 40-character SHA; the notebook checks that the checked-out commit is `REF` and that the tree is clean;
3. a dependency check that leaves the platform's CUDA build of PyTorch untouched;
4. the test suite, with the accelerator tests running on CUDA;
5. a CUDA smoke test of formulation A and of formulation B, seed 42, 200 iterations each;
6. a summary of provenance, synchronised timings and CUDA peak memory, and a check that the historical result files are unchanged.

The notebook then prints a completion line, and the full experiment does not start: every later cell checks `RUN_FULL` on its own. How the run ends differs by platform and is described in the platform sections below.

### What the smoke test checks

- every model parameter is on CUDA, and the derivative inputs are CUDA leaf tensors;
- all loss components are finite;
- the loss on one fixed validation batch is lower after the 200 iterations than before. The untrained and the trained network are evaluated on the same points, drawn from a separate random generator, so the training batches and the training random stream are exactly those of a run without this check. The losses logged during training are recorded as well, but each comes from a different random batch, so they are not used for this check;
- the first sampled batch is exactly the CPU batch for the same seed;
- the exact solution has zero PDE residual through autograd on CUDA (float64, bound `1e-10`);
- the float32 PDE residual on CUDA agrees with CPU for identical weights and points (bound `1e-5`; the same comparison between CPU and MPS gives about `7e-8` for residuals of size 0.1);
- the diagnostics evaluate and are finite;
- the checkpoint written from CUDA loads on CPU and gives the same predictions (bound `1e-5`).

200 iterations do not train the network. The errors printed by the smoke test are not results and its timings are not a benchmark.

The same check runs locally with `python smoke.py --device cpu` or `python smoke.py --device mps`.

### The full experiment

With `RUN_FULL = True` the notebook continues with:

- CUDA: formulations A and B, seeds 42, 0, 1, 2, 3, 15 000 iterations (`python run_ab.py --device cuda`);
- CPU in the same session: formulation A, seed 42, 15 000 iterations;
- a comparison of the CUDA results with the committed CPU results, per seed and as distributions;
- the A/B figures and the loss curves;
- a zip archive of the run directories for download.

A run directory written by `run_ab.py` contains:

| File | Content |
|---|---|
| `ab_results.json` | configuration, environment, summary and all runs |
| `ab_results.csv` | one row per run |
| `runs/<F>_seed<S>.json` | diagnostics, loss history, timing and memory of one run |
| `checkpoints/<F>_seed<S>.pt` | CPU-portable state dict |
| `figures/` | figures written by `plot_ab.py` |

The environment record holds the requested and the resolved device, the GPU name, the PyTorch, CUDA and cuDNN versions, Python, the platform, the git commit and whether the tree was modified.

Nothing is cached between executions, so a result always comes from the device and iteration count it reports. No launcher writes to the committed result files, and the scripts refuse to.

## Google Colab

1. Open [colab/run_cuda.ipynb](colab/run_cuda.ipynb) in Colab and select a GPU runtime (T4).
2. Set `REF` in the first code cell to the full 40-character SHA of the commit to run.
3. Run all.

The smoke run ends with `CUDA SMOKE COMPLETE. No full historical experiment was run.` and a deliberate exception, which stops "Run all". Every later cell also asserts `RUN_FULL`.

Outputs go to `results/<run-id>/` inside the clone at `/content/pinn-advection-diffusion`. These directories are ignored by git. The smoke run is zipped to `/content/<run-id>.zip`, and the full experiment to `/content/pinn_t4_results.zip`, which the notebook offers for download.

## Kaggle

### Settings

In the session options of the Kaggle notebook:

- **Accelerator**: choose an NVIDIA GPU. The notebook does not assume a model. It records the GPU it finds.
- **Internet**: switch it on. The repository is cloned from GitHub.

These are settings of the Kaggle session and are not stored in the notebook file. The notebook checks what it actually has (`nvidia-smi`, `torch.cuda.is_available()`, the device count and the GPU names) and stops if CUDA is not available. It does not fall back to CPU.

### Running

1. Upload or import [kaggle/run_cuda.ipynb](kaggle/run_cuda.ipynb) into a new Kaggle notebook.
2. Apply the settings above.
3. Set `REF` in the configuration cell (see below).
4. Run all.

The smoke run prints a table for formulations A and B (GPU, commit, fixed-batch and training losses, diagnostics, residual checks, synchronised timings, CUDA peak memory, checkpoint portability) and a runtime projection for the full experiment, labelled as a projection from the smoke test. It packages the run and then prints:

`KAGGLE CUDA SMOKE COMPLETE. No full experiment was run.`

The notebook then finishes normally. Nothing is raised: with `RUN_FULL = False` each cell of the full experiment only prints that it was skipped. A complete run of the notebook with the default configuration, interactive or saved, therefore ends as a successful run and cannot start the 15 000-iteration experiment.

### REF

`REF` must be the full 40-character SHA of the commit to run. A branch or tag name is refused. The notebook checks out `REF`, compares `git rev-parse HEAD` with it, checks that the tree is clean, and records the requested `REF` and the resolved `HEAD` in `run_metadata.json` and `git_status.txt`.

Use the SHA of the commit of this repository that contains the launcher you are running, as printed by `git rev-parse HEAD` on that commit. The commit must contain the fixed-batch smoke validation of `smoke.py`. The value stored in the notebook file is an earlier commit without it; with that value the notebook stops at the smoke validation and says that `REF` is too old.

### Where the outputs are

| Path | Content |
|---|---|
| `/kaggle/working/pinn-advection-diffusion/` | the repository clone, at `REF` |
| `/kaggle/working/pinn-advection-diffusion-runs/<RUN_ID>/` | everything the notebook generates |
| `/kaggle/working/pinn-advection-diffusion-<RUN_ID>.zip` | archive of that run directory |

Nothing is written inside the clone. The run directory contains the environment before and after the dependency check, the `nvidia-smi` output, the test log, the git state, `smoke_NN/` (summary, checks, timings, memory, checkpoints for A and B), the summary table, and after a full run `full_cuda/` and `cpu_reference/`.

`RUN_ID` is created once and stored in `/kaggle/working/pinn-advection-diffusion-runs/CURRENT_RUN_ID`. Running the configuration cell again, switching `RUN_FULL`, or restarting the kernel keeps the same `RUN_ID`, so one experiment stays in one directory. Delete that file to start a new experiment. A `RUN_ID` is tied to its `REF`: changing `REF` without deleting the file is refused.

### Getting the results

The archive is written to `/kaggle/working`, the directory Kaggle shows as the notebook's output. Download it from there before ending the session.

### The full experiment

Set `RUN_FULL = True` in the configuration cell and run all. Only the value `True` opens the full experiment; `1` or `"True"` do not. The smoke test runs again first, into a new `smoke_NN` directory, and the full experiment follows under the same `RUN_ID`. The directories `full_cuda` and `cpu_reference` are written once per `RUN_ID`: running those cells a second time is refused, so a finished run is not overwritten.

### Limits to keep in mind

- Kaggle limits session length and GPU time. Check the current limits in Kaggle before starting the full experiment. The runtime projection printed after the smoke test helps to judge whether it fits; it is an extrapolation, not a guarantee.
- The GPU model can differ between sessions. Timings from different sessions are not comparable with each other.
- The Kaggle launcher has its own output layout and completion behaviour. The experiment it runs is the one the Colab launcher runs.

## Timing

Accelerators execute asynchronously, so every timer synchronises the device (`torch.cuda.synchronize()`, `torch.mps.synchronize()`) before it reads the clock. Four quantities are recorded separately:

| Quantity | Definition |
|---|---|
| Training wall time | from before the network is built to after the last step, synchronised at both ends |
| Optimisation step | median time per step over blocks of 50 consecutive steps, synchronised at both ends of each block; the first 100 steps are excluded, and logging is outside the blocks |
| Evaluation | the complete diagnostics of one network |
| Inference | forward pass on the 300 × 150 grid without gradients; 5 warm-up passes, median of 30 |

A CPU and CUDA timing comparison is only meaningful on the same machine. Each notebook therefore runs formulation A, seed 42 on the CPU of its own session, and compares CUDA with that run and with nothing else. Timings from another machine, such as the laptop CPU in the README or an MPS device, are not a baseline for a remote GPU and are not reported as a speed-up.

This is a small workload: 12 737 parameters and 2 300 points per iteration. A GPU may give little or no speed advantage at this size, and that would be a valid outcome.

## Memory

On CUDA, training and evaluation are measured in separate windows. Each window synchronises, resets the peak statistics, runs the phase, synchronises again and records `torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()`.

MPS has no peak counter. For MPS the records hold the allocated and driver memory at the end of the phase, under different keys. These values are not comparable with the CUDA peaks.

## Reading the results

- Compare the CUDA distribution over the five seeds with the committed CPU distribution. A conclusion from seed 42 alone is not supported, because the spread between seeds is larger than a plausible device effect.
- The same-session CPU run of formulation A, seed 42 shows how far a different machine alone moves that run from the committed value.
- Bitwise agreement between devices is not expected and is not a criterion.

## Measured results on a Tesla T4

Three kinds of result are kept apart in this section:

- the **committed CPU results** of the project, in `results/`, which are the results reported in the README;
- the **CUDA experiment of 5 October 2026**, the reference CUDA run;
- two **diagnostic runs** on reproducibility, made after that experiment.

Every number below is recomputed from the files in [cuda_results/](cuda_results/) by `python cuda_results/summarize.py`. That directory also records which source archive each file comes from.

### Environment and provenance

| | |
|---|---|
| Platform | Kaggle, interactive session |
| GPU | Tesla T4 (two in the session, the first one used), driver 580.178.04 |
| Software | Python 3.13.15, PyTorch 2.11.0+cu128, CUDA runtime 12.8, cuDNN 9.19.0 (reported as 91900), NumPy 2.1.3 |
| CPU of the session | 4 cores, PyTorch using 2 threads |
| Commit | `00f43dc76da5c08e41d46c572ea21f7736726c9e`, checked out by SHA, tree clean |
| Tests in the session | 121 passed, the accelerator tests running on CUDA |
| Smoke test | 16 of 16 checks passed, before the full experiment |
| Experiment | formulations A and B, seeds 42, 0, 1, 2, 3, 15 000 iterations, 10 runs, all on `cuda` |
| Configuration | identical to the committed CPU experiment: same PDE, network, optimiser, schedule, loss weights and point counts |
| CPU reference | formulation A, seed 42, 15 000 iterations, on the CPU of the same session, after the CUDA runs |

The session recorded the SHA-256 of the committed result files. They equal the hashes of the files in this repository.

### Five-seed results, CUDA against the committed CPU results

Mean ± sample standard deviation over the five seeds. The paired difference is taken seed by seed.

| Metric | Formulation | CPU, committed | Tesla T4 | Paired difference, T4 − CPU |
|---|---|---|---|---|
| Relative $L^2$ error of $u$ | A | 5.64e-03 ± 4.63e-04 | 5.66e-03 ± 4.94e-04 | +2.41e-05 ± 4.71e-04 |
| Relative $L^2$ error of $u$ | B | 6.76e-03 ± 4.07e-03 | 5.91e-03 ± 4.52e-03 | -8.56e-04 ± 1.03e-03 |
| RMS of $u_x(0,t) - u_x(1,t)$ | A | 1.31e-01 ± 3.84e-02 | 1.31e-01 ± 3.85e-02 | +2.03e-04 ± 1.04e-03 |
| RMS of $u_x(0,t) - u_x(1,t)$ | B | 9.18e-03 ± 5.61e-03 | 8.07e-03 ± 6.38e-03 | -1.12e-03 ± 2.17e-03 |
| PDE residual, RMS on fixed grid | A | 3.90e-03 ± 9.13e-04 | 3.93e-03 ± 8.64e-04 | +3.14e-05 ± 2.03e-04 |
| PDE residual, RMS on fixed grid | B | 1.05e-02 ± 1.95e-03 | 1.02e-02 ± 2.07e-03 | -2.93e-04 ± 9.38e-04 |
| Initial-condition error, RMS | A | 3.25e-03 ± 4.56e-04 | 3.39e-03 ± 3.66e-04 | +1.41e-04 ± 3.69e-04 |
| Initial-condition error, RMS | B | 5.87e-03 ± 1.80e-03 | 5.35e-03 ± 1.91e-03 | -5.27e-04 ± 7.19e-04 |
| RMS of $u(0,t) - u(1,t)$ | A | 4.08e-03 ± 1.09e-03 | 3.71e-03 ± 9.24e-04 | -3.76e-04 ± 1.08e-03 |
| RMS of $u(0,t) - u(1,t)$ | B | 3.68e-03 ± 1.06e-03 | 3.85e-03 ± 8.99e-04 | +1.67e-04 ± 4.99e-04 |

Relative $L^2$ error of each run:

| Seed | A, CPU committed | A, Tesla T4 | B, CPU committed | B, Tesla T4 |
|---|---|---|---|---|
| 42 | 5.140e-03 | 5.957e-03 | 2.327e-03 | 2.182e-03 |
| 0 | 5.523e-03 | 5.446e-03 | 4.022e-03 | 2.706e-03 |
| 1 | 6.087e-03 | 5.792e-03 | 1.284e-02 | 1.341e-02 |
| 2 | 6.157e-03 | 6.192e-03 | 6.423e-03 | 4.913e-03 |
| 3 | 5.284e-03 | 4.925e-03 | 8.204e-03 | 6.319e-03 |

### Interpretation

- The CPU conclusions reproduce on CUDA. For every metric and both formulations, the mean paired difference between the devices is smaller than its own standard deviation over the seeds.
- Formulation B reduces the derivative mismatch substantially: on CUDA its mean is 16 times smaller than that of A.
- Formulation B has the higher PDE residual: 2.6 times that of A on CUDA.
- There is no reliable improvement of the relative $L^2$ error for B at 15 000 iterations. On CUDA, B is lower than A for seeds 42, 0, 2 and higher for seeds 1, 3, and its spread over the seeds is about nine times that of A.
- CUDA does not change the qualitative conclusion of the experiment. The CUDA results are not better than the CPU results: they are the same within the variation between seeds.
- Individual runs differ between the devices, as expected. The run behind the reported result (formulation A, seed 42) gives `5.140e-03` in the committed CPU results, `4.988e-03` on the Kaggle CPU and `5.957e-03` on the Tesla T4. The reported value remains the CPU value.

### Timing

Formulation A, seed 42, 15 000 iterations, with CPU and CUDA measured in the same Kaggle session, one run each, every timer synchronised. Two independent sessions:

| Session | Evidence | CPU, 2 threads | Tesla T4 | CPU / T4, wall time | CPU / T4, step time |
|---|---|---|---|---|---|
| 3 October | printed notebook output | 268.1 s, 17.78 ms per step | 140.7 s, 9.34 ms per step | 1.91 | 1.90 |
| 5 October | result files | 339.6 s, 22.53 ms per step | 167.0 s, 11.08 ms per step | 2.03 | 2.03 |

- The comparison applies to formulation A, seed 42, and to a CPU limited to 2 threads.
- The two ratios are about 1.9 and 2.0.
- Absolute times varied substantially between the two sessions, by 19% for CUDA and 27% for the CPU, on nominally the same hardware.
- The figures of 3 October come from the printed output of that session. Its result files were not retained.
- This is not a general CUDA speed-up. No CPU reference was run for formulation B, and the timings of other machines, including the laptop CPU timings in the README, are not comparable with these.

CUDA timings of all ten runs of 5 October:

| Formulation | Training wall time, five seeds | Median step time, five seeds |
|---|---|---|
| A | 165.5 s (164.1 to 167.5) | 10.98 ms (10.88 to 11.13) |
| B | 209.0 s (208.4 to 210.1) | 13.88 ms (13.82 to 13.94) |

### CUDA memory

Peak memory of the PyTorch CUDA allocator over the ten runs of 5 October, with training and evaluation measured in separate windows:

| Phase | Peak allocated | Peak reserved |
|---|---|---|
| Training | 41.1 to 41.5 MiB | 278.0 MiB |
| Evaluation | 237.9 MiB | 278.0 MiB |

The allocated figures are the useful ones: about 41 MiB during training and about 238 MiB during evaluation, which is the larger of the two because the diagnostics differentiate on grids of up to 45 000 points. The reserved figure of 278 MiB is memory the allocator keeps cached after an evaluation. It is carried into the next training window and is not the footprint of training. These are CUDA allocator statistics and are not comparable with memory figures of MPS.

### CUDA run-to-run reproducibility

On the Kaggle CPU, formulation A, seed 42 gave `4.9881718289e-03` in both sessions, to the ten digits printed by the first. On CUDA, repeated runs of the same seed did not always give the same network, and two diagnostic runs were made to describe when. Both use the committed code unchanged, with the default PyTorch settings (deterministic algorithms off), in a fresh process.

**Same seed twice in one process.** Formulation A and B, seed 42, trained twice in a row:

| Run | Quantity | Repetition 1 | Repetition 2 | Relative difference | Parameters bit-for-bit equal |
|---|---|---|---|---|---|
| A/42 | relative $L^2$ | 5.4541e-03 | 5.9570e-03 | 8.4% | no |
| A/42 | derivative mismatch RMS | 1.0091e-01 | 1.0282e-01 | 1.9% | no |
| A/42 | PDE residual RMS | 2.6038e-03 | 3.1554e-03 | 17.5% | no |
| A/42 | final training loss | 2.5442e-05 | 3.0159e-05 | 15.6% | no |
| B/42 | relative $L^2$ | 4.5014e-03 | 2.1824e-03 | 51.5% | no |
| B/42 | derivative mismatch RMS | 7.4121e-03 | 4.1563e-03 | 43.9% | no |
| B/42 | PDE residual RMS | 8.5471e-03 | 8.3290e-03 | 2.6% | no |
| B/42 | final training loss | 1.5420e-04 | 1.4500e-04 | 6.0% | no |

The two repetitions are not bit-for-bit equal: nearly all of the 12 737 parameters differ. The second repetition, however, is bit-for-bit equal to the run of 5 October (trained parameters, logged loss history and diagnostics).

**Seed order changed.** Seed 0 trained first, then seed 42, compared with the same runs of 5 October, where seed 42 came first:

| Position | Run | Relative $L^2$, this session | Relative $L^2$, 5 October | Iteration-0 record identical | First logged iteration that differs | Parameters, history and diagnostics bit-for-bit equal |
|---|---|---|---|---|---|---|
| 1 | A/0 | 5.5470e-03 | 5.4459e-03 | yes | 500 | no |
| 2 | B/0 | 3.8430e-03 | 2.7063e-03 | yes | 500 | no |
| 3 | A/42 | 5.9570e-03 | 5.9570e-03 | yes | none | yes |
| 4 | B/42 | 2.1824e-03 | 2.1824e-03 | yes | none | yes |

Moved to the first two positions, the seed-0 runs no longer reproduce their values of 5 October. Moved to positions 3 and 4, the seed-42 runs reproduce the checkpoints, histories and diagnostics of 5 October bit for bit.

In the CUDA sessions examined, run-to-run variation was observed for trainings occurring at the beginning of a fresh process, whereas later trainings reproduced previously observed checkpoints bit-for-bit. Reordering the seeds caused the variation to follow run position rather than seed identity.

The available experiments do not distinguish a general first-runs/process-state effect from first-use behaviour associated with each formulation, and no underlying CUDA/PyTorch cause has been established.

What the records show about the differing runs:

- They start identically. The record logged at iteration 0 (the loss and each of its terms) is exactly equal to that of the run they are compared with.
- The first difference appears at the next logged iteration, 500, in the last digits, and grows during the optimisation.
- The random number generators are not involved. The CPU generator, which draws the initialisation and all training points, was in the same state at the start of every set of runs, and in the same state at the end of every set. The state of the CUDA generator never changed, because it is not used.
- The size of the effect is not negligible. Between the two repetitions of seed 42 the relative $L^2$ error differs by 5.0e-04 for A and 2.3e-03 for B. The standard deviations over the five seeds are 4.9e-04 and 4.5e-03.

**The runs of 5 October.** In that session the smoke test, which trains both formulations for 200 iterations, ran before the full experiment, so the ten reported runs were not the first training activity of the process. For each of the ten there is an independent second observation:

| Run | Relative $L^2$ | Independent reproduction | Evidence |
|---|---|---|---|
| A/42 | 5.956951e-03 | bit-for-bit | seed-42 diagnostic, repetition 2; seed-order diagnostic |
| B/42 | 2.182450e-03 | bit-for-bit | seed-42 diagnostic, repetition 2; seed-order diagnostic |
| A/0 | 5.445860e-03 | same to printed precision (7 significant digits) | 3 October session printed 5.445860e-03 |
| B/0 | 2.706300e-03 | same to printed precision (7 significant digits) | 3 October session printed 2.706300e-03 |
| A/1 | 5.791511e-03 | same to printed precision (7 significant digits) | 3 October session printed 5.791511e-03 |
| B/1 | 1.340815e-02 | same to printed precision (7 significant digits) | 3 October session printed 1.340815e-02 |
| A/2 | 6.192085e-03 | same to printed precision (7 significant digits) | 3 October session printed 6.192085e-03 |
| B/2 | 4.913413e-03 | same to printed precision (7 significant digits) | 3 October session printed 4.913413e-03 |
| A/3 | 4.925108e-03 | same to printed precision (7 significant digits) | 3 October session printed 4.925108e-03 |
| B/3 | 6.319353e-03 | same to printed precision (7 significant digits) | 3 October session printed 6.319353e-03 |

"Bit-for-bit" means that the trained tensors, the logged loss history and the diagnostics were compared and are exactly equal. For the other eight runs the only earlier record is the printed output of 3 October, so the agreement is established to the seven printed digits and not beyond.

### Limitations

- One GPU model, one PyTorch version, one platform. Nothing here says how another GPU or version behaves.
- A single CUDA run is not a reproducible number in general. The five-seed statistics are the result; individual values depend on the conditions described above.
- The cause of the run-to-run variation is not established, and the experiments do not separate an effect of run position from an effect of the first use of each formulation.
- One observation is unexplained. In the session of 3 October the seed-42 runs also followed a smoke test, yet gave `5.987590e-03` (A) and `3.045180e-03` (B), which differ from the values of 5 October. The kernel of that session had executed 26 cells before the run, and none of its result files were retained, so it cannot be examined further.
- The timing comparison covers one configuration, a 2-thread CPU and two sessions.
- Agreement with the session of 3 October is known to printed precision only.

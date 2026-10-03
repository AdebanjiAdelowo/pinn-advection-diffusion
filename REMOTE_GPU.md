# Running on a remote NVIDIA GPU

This document describes how to run the experiment of this repository on an NVIDIA GPU with CUDA. There are two launchers:

| Platform | Notebook |
|---|---|
| Google Colab | [colab/run_cuda.ipynb](colab/run_cuda.ipynb) |
| Kaggle | [kaggle/run_cuda.ipynb](kaggle/run_cuda.ipynb) |

Both notebooks are launchers. They check out a pinned commit and call the same scripts of this repository (`smoke.py`, `run_ab.py`, `plot_ab.py`) with the same arguments. Neither contains PINN code, and the experiment is the one run on CPU: same PDE, network, optimiser, schedule, loss weights, point counts and seeds. The notebooks differ only in checkout and setup, file paths, and how the results are packaged.

No CUDA measurement is reported in this repository yet. The numbers in the README are CPU results.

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

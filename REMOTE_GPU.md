# Running on a remote NVIDIA GPU

This document describes how to run the experiment of this repository on an NVIDIA GPU with CUDA, using the notebook [colab/run_cuda.ipynb](colab/run_cuda.ipynb) on Google Colab (T4). The experiment itself is unchanged: same PDE, network, optimiser, schedule, loss weights, point counts and seeds as on CPU.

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

## Running the notebook

1. Open `colab/run_cuda.ipynb` in Colab and select a T4 GPU runtime.
2. Set `REF` in the first code cell to the full 40-character SHA of the commit to run. Branch names and tags are refused, and the notebook checks that the checked-out commit is `REF` and that the tree is clean.
3. Run all.

With the default `RUN_FULL = False` the notebook performs:

1. environment and GPU checks;
2. the pinned checkout;
3. a dependency check that leaves Colab's CUDA build of PyTorch untouched;
4. the test suite, with the accelerator tests running on CUDA;
5. a CUDA smoke test of formulation A and of formulation B, seed 42, 200 iterations each;
6. a summary of provenance, synchronised timings and CUDA peak memory, and a check that the historical result files are unchanged.

It then prints `CUDA SMOKE COMPLETE. No full historical experiment was run.` and stops. The stop is an exception raised on purpose, which also ends "Run all", and every later cell asserts `RUN_FULL` on its own.

### What the smoke test checks

- every model parameter is on CUDA, and the derivative inputs are CUDA leaf tensors;
- all loss components are finite, and the loss decreases over the 200 iterations;
- the first sampled batch is exactly the CPU batch for the same seed;
- the exact solution has zero PDE residual through autograd on CUDA (float64, bound `1e-10`);
- the float32 PDE residual on CUDA agrees with CPU for identical weights and points (bound `1e-5`; the same comparison between CPU and MPS gives about `7e-8` for residuals of size 0.1);
- the diagnostics evaluate and are finite;
- the checkpoint written from CUDA loads on CPU and gives the same predictions (bound `1e-5`).

200 iterations do not train the network. The errors printed by the smoke test are not results and its timings are not a benchmark.

The same check runs locally with `python smoke.py --device cpu` or `python smoke.py --device mps`.

## The full experiment

With `RUN_FULL = True` the notebook continues with:

- CUDA: formulations A and B, seeds 42, 0, 1, 2, 3, 15 000 iterations (`python run_ab.py --device cuda`);
- CPU on the same runtime: formulation A, seed 42, 15 000 iterations;
- a comparison of the CUDA results with the committed CPU results, per seed and as distributions;
- the A/B figures and the loss curves;
- a zip archive of the run directories for download.

Each run directory `results/<run-id>/` contains:

| File | Content |
|---|---|
| `ab_results.json` | configuration, environment, summary and all runs |
| `ab_results.csv` | one row per run |
| `runs/<F>_seed<S>.json` | diagnostics, loss history, timing and memory of one run |
| `checkpoints/<F>_seed<S>.pt` | CPU-portable state dict |
| `figures/` | figures written by `plot_ab.py` |

The environment record holds the requested and the resolved device, the GPU name, the PyTorch, CUDA and cuDNN versions, Python, the platform, the git commit and whether the tree was modified.

Run directories are ignored by git. Nothing is cached between executions, so a result always comes from the device and iteration count it reports.

## Timing

Accelerators execute asynchronously, so every timer synchronises the device (`torch.cuda.synchronize()`, `torch.mps.synchronize()`) before it reads the clock. Four quantities are recorded separately:

| Quantity | Definition |
|---|---|
| Training wall time | from before the network is built to after the last step, synchronised at both ends |
| Optimisation step | median time per step over blocks of 50 consecutive steps, synchronised at both ends of each block; the first 100 steps are excluded, and logging is outside the blocks |
| Evaluation | the complete diagnostics of one network |
| Inference | forward pass on the 300 × 150 grid without gradients; 5 warm-up passes, median of 30 |

A CPU and CUDA timing comparison is only meaningful on the same machine. The notebook therefore runs formulation A, seed 42 on the CPU of the Colab runtime, and compares CUDA with that run and with nothing else. Timings from the laptop CPU in the README are not a baseline for a Colab GPU.

This is a small workload: 12 737 parameters and 2 300 points per iteration. A GPU may give little or no speed advantage at this size, and that would be a valid outcome.

## Memory

On CUDA, training and evaluation are measured in separate windows. Each window synchronises, resets the peak statistics, runs the phase, synchronises again and records `torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()`.

MPS has no peak counter. For MPS the records hold the allocated and driver memory at the end of the phase, under different keys. These values are not comparable with the CUDA peaks.

## Reading the results

- Compare the CUDA distribution over the five seeds with the committed CPU distribution. A conclusion from seed 42 alone is not supported, because the spread between seeds is larger than a plausible device effect.
- The same-runtime CPU run of formulation A, seed 42 shows how far a different machine alone moves that run from the committed value.
- Bitwise agreement between devices is not expected and is not a criterion.

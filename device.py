"""
Device selection, synchronisation and accelerator-aware measurement.

CPU is the default everywhere. An accelerator is used only when it is asked for
(`cuda`, `mps`, or `auto`), and an explicit request for an accelerator that is not
available raises instead of falling back.

Accelerators execute asynchronously, so every timer in this module synchronises
the device before reading the clock.
"""

import platform
import statistics
import time

import numpy as np
import torch

CHOICES = ("cpu", "mps", "cuda", "auto")
DEFAULT = "cpu"


def cuda_available() -> bool:
    return torch.cuda.is_available()


def mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def resolve_device(name="cpu") -> torch.device:
    """Turn `cpu`, `mps`, `cuda` or `auto` into a torch.device.

    `auto` resolves CUDA, then MPS, then CPU. An explicit `cuda` or `mps` that is
    not available raises RuntimeError: there is no silent fallback.
    """
    if isinstance(name, torch.device):
        name = str(name)
    kind = str(name).split(":")[0]
    if kind == "auto":
        return torch.device("cuda" if cuda_available() else "mps" if mps_available() else "cpu")
    if kind == "cpu":
        return torch.device("cpu")
    if kind == "cuda":
        if not cuda_available():
            raise RuntimeError("device 'cuda' was requested but CUDA is not available "
                               "(no silent fallback; use --device cpu or --device auto)")
        return torch.device(name)
    if kind == "mps":
        if not mps_available():
            raise RuntimeError("device 'mps' was requested but MPS is not available "
                               "(no silent fallback; use --device cpu or --device auto)")
        return torch.device("mps")
    raise ValueError(f"unknown device {name!r}; choose from {', '.join(CHOICES)}")


def synchronize(device) -> None:
    """Wait for queued accelerator work to finish. No-op on CPU."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def device_info(requested, device) -> dict:
    """Requested and resolved device, with the software and hardware behind them."""
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    return dict(
        requested_device=str(requested), resolved_device=str(device),
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        platform=platform.platform(), machine=platform.machine(),
        torch_threads=torch.get_num_threads(),
        cuda_available=cuda_available(), mps_available=mps_available(),
        cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version() if cuda_available() else None,
        gpu_name=torch.cuda.get_device_name(device) if is_cuda else None,
    )


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def reset_peak_memory(device) -> None:
    """Open a CUDA peak-memory measurement window. No-op on other devices."""
    if torch.device(device).type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_stats(device) -> dict:
    """Close a measurement window opened by `reset_peak_memory`.

    CUDA reports peaks since the reset. MPS has no peak counter, so its numbers are
    point-in-time values under a different key and must not be compared with CUDA.
    """
    device = torch.device(device)
    if device.type == "cuda":
        synchronize(device)
        return dict(backend="cuda",
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    if device.type == "mps":
        synchronize(device)
        return dict(backend="mps",
                    current_allocated_bytes=torch.mps.current_allocated_memory(),
                    driver_allocated_bytes=torch.mps.driver_allocated_memory(),
                    note="point-in-time values at the end of the phase, not peaks; "
                         "not comparable with CUDA peak statistics")
    return dict(backend="cpu", note="not measured")


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

class StepTimer:
    """Synchronised optimisation-step timing, in blocks of consecutive steps.

    A block is opened by `begin_step` and closed by `end_step` after `block` steps
    (or earlier with `flush=True`, which the training loop uses before it logs, so
    logging and evaluation never fall inside a block). The device is synchronised
    at both ends of every block. Blocks that start inside the first `warmup` steps
    are recorded but left out of the statistics.
    """

    def __init__(self, device, block: int = 50, warmup: int = 100):
        self.device, self.block, self.warmup = torch.device(device), block, warmup
        self.blocks = []  # (first step, number of steps, seconds)
        self._done = self._count = 0
        self._t0 = None

    def begin_step(self) -> None:
        if self._count == 0:
            synchronize(self.device)
            self._t0 = time.perf_counter()

    def end_step(self, flush: bool = False) -> None:
        self._count += 1
        if self._count >= self.block or flush:
            synchronize(self.device)
            self.blocks.append((self._done, self._count, time.perf_counter() - self._t0))
            self._done += self._count
            self._count = 0

    def summary(self) -> dict:
        timed = [(n, s) for first, n, s in self.blocks if first >= self.warmup]
        per_step = [s / n for n, s in timed]
        return dict(
            block_steps=self.block, warmup_steps_excluded=self.warmup,
            blocks_timed=len(timed), steps_timed=sum(n for n, _ in timed),
            median_step_s=statistics.median(per_step) if per_step else None,
            min_step_s=min(per_step) if per_step else None,
            max_step_s=max(per_step) if per_step else None,
        )


def time_inference(model, device, nx: int = 300, nt: int = 150, t_final: float = 0.5,
                   warmup: int = 5, repeats: int = 30) -> dict:
    """Forward-only time on the nx x nt evaluation grid: median of synchronised repeats."""
    device = torch.device(device)
    x, t = torch.meshgrid(torch.linspace(0, 1, nx), torch.linspace(0, t_final, nt), indexing="ij")
    x, t = x.reshape(-1, 1).to(device), t.reshape(-1, 1).to(device)
    times = []
    with torch.no_grad():
        for i in range(warmup + repeats):
            synchronize(device)
            t0 = time.perf_counter()
            model(x, t)
            synchronize(device)
            if i >= warmup:
                times.append(time.perf_counter() - t0)
    return dict(grid=f"{nx} x {nt}", points=nx * nt, warmup=warmup, repeats=repeats,
                median_s=statistics.median(times), min_s=min(times), max_s=max(times))

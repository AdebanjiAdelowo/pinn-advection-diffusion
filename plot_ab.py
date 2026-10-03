"""
Figures for the A/B comparison, from a run directory written by run_ab.py.

    python plot_ab.py --run-dir results/<run-id>

Reads <run-dir>/ab_results.json and <run-dir>/checkpoints/, and writes
periodicity_mismatch.png, ab_seeds.png and pinn_result_value_derivative.png (the
same three-panel figure as pinn_result.png, for formulation B, first seed) into
<run-dir>/figures/. The committed historical figures are never written.

Checkpoints are loaded onto CPU whatever device trained them, then moved to --device.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import diagnostics
import pinn
from device import CHOICES, resolve_device
from runs import safe_output_path

COLOR = {"A": "#2a78d6", "B": "#eb6834"}          # blue / orange, checked with validate_palette
STYLE = {"A": dict(ls="-", marker="o"), "B": dict(ls="--", marker="s")}
LABEL = {"A": "A: value only (original)", "B": "B: value + derivative"}
INK, GRID = "#0b0b0b", "#dcdcd8"


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load(ckpt_dir: Path, name: str, seed: int, device="cpu") -> pinn.PINN:
    return pinn.load_checkpoint(ckpt_dir / f"{name}_seed{seed}.pt", device)


def periodicity_figure(ckpt_dir: Path, seed: int, out: Path, device="cpu"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    floor = diagnostics.periodicity_diagnostics(diagnostics.ExactSolution())
    floors = (floor["value"]["rms"], floor["derivative"]["rms"])
    for ax, key, title, fl in zip(
            axes, ("E_u", "E_ux"),
            (r"Value mismatch  $|u(0,t)-u(1,t)|$", r"Derivative mismatch  $|u_x(0,t)-u_x(1,t)|$"), floors):
        for name in ("A", "B"):
            per = diagnostics.periodicity_diagnostics(load(ckpt_dir, name, seed, device),
                                                      device=device)
            ax.semilogy(per["t"], np.abs(per[key]) + 1e-12, color=COLOR[name], lw=1.2,
                        ls=STYLE[name]["ls"], label=LABEL[name])
        ax.axhline(fl, color="#7a7975", lw=1, ls=":", label="float32 round-off floor (exact solution, RMS)")
        ax.set(title=title, xlabel="t", ylabel="absolute mismatch")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Periodic-boundary mismatch of the trained networks (seed {seed})", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def seeds_figure(results: dict, out: Path):
    runs = results["runs"]
    seeds = sorted({r["seed"] for r in runs})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [("Relative $L^2$ error of $u$", lambda m: m["accuracy"]["relative_l2_u"], False),
              (r"RMS derivative mismatch $u_x(0,t)-u_x(1,t)$", lambda m: m["periodicity"]["derivative"]["rms"], True)]
    for ax, (title, f, log) in zip(axes, panels):
        val = {n: [f(next(r for r in runs if r["formulation"] == n and r["seed"] == s)["metrics"])
                   for s in seeds] for n in ("A", "B")}
        x = np.arange(len(seeds))
        for xi, a, b in zip(x, val["A"], val["B"]):
            ax.plot([xi, xi], [a, b], color="#b9b8b2", lw=1, zorder=1)
        for name in ("A", "B"):
            ax.scatter(x, val[name], s=44, color=COLOR[name], marker=STYLE[name]["marker"],
                       edgecolor="#fcfcfb", linewidth=1.2, zorder=3, label=LABEL[name])
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, max(max(v) for v in val.values()) * 1.15)
        ax.set_xticks(x, [str(s) for s in seeds])
        ax.set(title=title, xlabel="seed")
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("A vs B, same seed, initialisation and batches (paired)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> Path:
    """Write the figures of one run. Returns the figure directory."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="a results/<run-id>/ directory from run_ab.py")
    ap.add_argument("--out-dir", default=None, help="default: <run-dir>/figures")
    ap.add_argument("--device", choices=CHOICES, default="cpu")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing figures (tracked files are never replaced)")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "figures"
    device = resolve_device(args.device)
    results = json.loads((run_dir / "ab_results.json").read_text())
    seed = results["config"]["seeds"][0]
    outs = [safe_output_path(out_dir / f, args.overwrite) for f in
            ("periodicity_mismatch.png", "ab_seeds.png", "pinn_result_value_derivative.png")]
    out_dir.mkdir(parents=True, exist_ok=True)
    periodicity_figure(run_dir / "checkpoints", seed, outs[0], device)
    seeds_figure(results, outs[1])
    pinn.plot(load(run_dir / "checkpoints", "B", seed, device), str(outs[2]))
    return out_dir


if __name__ == "__main__":
    main()

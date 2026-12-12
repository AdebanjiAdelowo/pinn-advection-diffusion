"""
Analysis of the extra-seed runs (docs/EXTRA_SEEDS_PROTOCOL.md).

Reads per-run CSVs written by run_ab.py, run_ablation.py and run_deepxde.py and
compares the configurations on the log of the relative L2 error of u.

    uv run --group deepxde python analyze_seeds.py CSV [CSV ...]
"""

import argparse
import csv
import math

import numpy as np
from scipy import stats as st

FIRST_SEEDS = (42, 0, 1, 2, 3)
NEW_SEEDS = tuple(range(4, 19))


def label(row) -> str:
    """Configuration name of a CSV row, for the three runner formats."""
    if row.get("config"):
        return row["config"]
    return "DeepXDE" if row.get("implementation") == "deepxde" else row["formulation"]


def load(paths, column="rel_l2_u") -> dict:
    """{configuration: {seed: value}}. A repeated run must carry the same value."""
    data = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                runs, seed, value = data.setdefault(label(row), {}), int(row["seed"]), float(row[column])
                if runs.setdefault(seed, value) != value:
                    raise ValueError(f"{path}: {label(row)} seed {seed} has two different values")
    return data


def select(data, config, seeds) -> np.ndarray:
    missing = [s for s in seeds if s not in data.get(config, {})]
    if missing:
        raise ValueError(f"{config}: missing seeds {missing}")
    return np.array([data[config][s] for s in seeds])


def unpaired(x, y, level=0.95) -> dict:
    """Ratio of geometric means x/y with a Welch interval on the log scale."""
    a, b = np.log(x), np.log(y)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff, half = a.mean() - b.mean(), st.t.ppf(0.5 + level / 2, df) * se
    return dict(ratio=math.exp(diff), low=math.exp(diff - half), high=math.exp(diff + half),
                p_welch=float(st.ttest_ind(a, b, equal_var=False).pvalue),
                p_mann_whitney=float(st.mannwhitneyu(x, y).pvalue))


def paired(x, y, level=0.95) -> dict:
    """Geometric mean of the paired ratios x/y with a t interval on the log scale."""
    d = np.log(x) - np.log(y)
    half = st.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return dict(ratio=math.exp(d.mean()), low=math.exp(d.mean() - half), high=math.exp(d.mean() + half),
                lower_in=int((d < 0).sum()), n=len(d))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--column", default="rel_l2_u")
    args = ap.parse_args(argv)
    data = load(args.csv, args.column)
    for title, seeds in (("new seeds 4-18", NEW_SEEDS), ("all 20 seeds", FIRST_SEEDS + NEW_SEEDS)):
        print(f"\n{args.column}, {title}")
        for c in ("B", "B_glorot", "B_both", "DeepXDE"):
            v = select(data, c, seeds)
            print(f"  {c:9s} n={len(v)} mean={v.mean():.3e} sd={v.std(ddof=1):.3e} "
                  f"geomean={math.exp(np.log(v).mean()):.3e} median={np.median(v):.3e} "
                  f"range={v.min():.3e}..{v.max():.3e}")
        for c in ("B_both", "B_glorot", "B"):
            r = unpaired(select(data, c, seeds), select(data, "DeepXDE", seeds))
            print(f"  {c} / DeepXDE: {r['ratio']:.2f} [{r['low']:.2f}, {r['high']:.2f}] "
                  f"Welch p={r['p_welch']:.2g} Mann-Whitney p={r['p_mann_whitney']:.2g}")
        for c in ("B_glorot", "B_both"):
            r = paired(select(data, c, seeds), select(data, "B", seeds))
            print(f"  {c} / B, paired: {r['ratio']:.2f} [{r['low']:.2f}, {r['high']:.2f}] "
                  f"lower in {r['lower_in']}/{r['n']}")


if __name__ == "__main__":
    main()

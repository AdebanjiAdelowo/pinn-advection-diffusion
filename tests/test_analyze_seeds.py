import numpy as np
import pytest

pytest.importorskip("scipy")

import analyze_seeds as an  # noqa: E402


def test_unpaired_matches_scipy_and_recovers_a_known_ratio():
    from scipy import stats as st
    rng = np.random.default_rng(0)
    x, y = np.exp(rng.normal(1.0, 0.5, 4000)), np.exp(rng.normal(0.0, 0.2, 3000))
    r = an.unpaired(x, y)
    assert r["low"] < np.e < r["high"]
    ci = st.ttest_ind(np.log(x), np.log(y), equal_var=False).confidence_interval(0.95)
    assert np.log([r["low"], r["high"]]) == pytest.approx([ci.low, ci.high])


def test_paired_constant_shift():
    y = np.array([1e-3, 2e-3, 8e-3])
    r = an.paired(y * np.array([0.5, 0.49, 0.51]), y)
    assert r["ratio"] == pytest.approx(0.5, rel=1e-2)
    assert r["lower_in"] == 3 and r["low"] < r["ratio"] < r["high"]


def test_load_reads_all_three_formats_and_rejects_conflicts(tmp_path):
    (tmp_path / "a.csv").write_text("formulation,seed,rel_l2_u\nA,4,1e-3\nB,4,2e-3\n")
    (tmp_path / "b.csv").write_text("config,seed,rel_l2_u\nB_both,4,3e-3\n")
    (tmp_path / "c.csv").write_text("implementation,formulation,seed,rel_l2_u\ndeepxde,B,4,4e-3\n")
    data = an.load([tmp_path / f for f in ("a.csv", "b.csv", "c.csv")])
    assert data == {"A": {4: 1e-3}, "B": {4: 2e-3}, "B_both": {4: 3e-3}, "DeepXDE": {4: 4e-3}}
    with pytest.raises(ValueError, match="missing seeds"):
        an.select(data, "B", [4, 5])
    (tmp_path / "d.csv").write_text("formulation,seed,rel_l2_u\nB,4,9e-3\n")
    with pytest.raises(ValueError, match="two different values"):
        an.load([tmp_path / "a.csv", tmp_path / "d.csv"])

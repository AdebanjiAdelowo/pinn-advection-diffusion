"""Checks of the DeepXDE comparison. Skipped when DeepXDE is not installed (uv group `deepxde`)."""
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("DDE_BACKEND", "pytorch")
pytest.importorskip("deepxde")
# Importing DeepXDE (here, at collection time) makes MPS/CUDA the torch default device for
# the whole session when available; reset it so every other test runs on CPU.
torch.set_default_device("cpu")

import deepxde_comparison as dc  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_default_device():
    yield
    torch.set_default_device("cpu")


def test_point_counts_are_fixed_across_redraws():
    data = dc.build_model(seed=0).data
    first = list(data.num_bcs)
    assert first == [200, 200, 200]  # 100 periodic pairs (value), 100 (derivative), 200 IC points
    for _ in range(500):
        data.resample_train_points(True, True)
        assert list(data.num_bcs) == first


def test_ic_targets_follow_redrawn_points():
    data = dc.build_model(seed=0).data
    ic = data.bcs[-1]
    for _ in range(5):
        data.resample_train_points(True, True)
        beg, end = np.cumsum([0, *data.num_bcs])[-2:]
        values = ic.func(data.train_x, beg, end).cpu().numpy()
        assert np.allclose(values, np.sin(2 * np.pi * data.train_x[beg:end, 0:1]))


def test_periodic_pairs_are_at_both_ends_at_equal_times():
    data = dc.build_model(seed=1).data
    pts = data.train_x_bc[:200]
    left, right = pts[:100], pts[100:]
    assert np.all(left[:, 0] == 0) and np.all(right[:, 0] == 1)
    assert np.array_equal(left[:, 1], right[:, 1])


def test_training_is_on_cpu_and_deterministic():
    m1, _ = dc.train(seed=3, iterations=5)
    m2, _ = dc.train(seed=3, iterations=5)
    assert {p.device.type for p in m1.net.parameters()} == {"cpu"}
    for a, b in zip(m1.net.state_dict().values(), m2.net.state_dict().values()):
        assert torch.equal(a, b)


def test_wrapper_matches_deepxde_predict():
    model, _ = dc.train(seed=0, iterations=2)
    pts = np.random.default_rng(0).random((10, 2)).astype(np.float32)
    module = dc.DeepXDEAsModule(model)
    with torch.no_grad():
        ours = module(torch.from_numpy(pts[:, :1]), torch.from_numpy(pts[:, 1:])).numpy()
    assert np.allclose(ours, model.predict(pts), atol=1e-6)

"""Tests for the fixed-batch loss validation of smoke.py.

The smoke test decides "the loss decreased" on one fixed validation batch,
evaluated before and after training. These tests check that the batch is fixed,
that it comes from its own random stream, and that training is exactly what it
is without the validation.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pinn
import smoke

FORMULATIONS = [("A", False), ("B", True)]


def _equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --- the batch is fixed and has its own random stream ---------------------------

def test_fixed_batch_is_the_same_on_every_call():
    first = smoke.fixed_batch()
    assert _equal(first, smoke.fixed_batch())
    assert {k: tuple(v.shape) for k, v in first.items()} == {
        "x_ic": (200, 1), "t_bc": (100, 1), "x_pde": (2000, 1), "t_pde": (2000, 1)}
    assert first["t_pde"].max() <= pinn.T and first["x_pde"].min() >= 0
    assert not any(v.requires_grad for v in first.values())


def test_fixed_batch_is_identical_before_and_after_training():
    before = smoke.fixed_batch()
    model = pinn.train(n_epochs=20, seed=42, verbose=False)
    after = smoke.fixed_batch()
    assert _equal(before, after)
    # evaluating a loss on it does not modify it either
    smoke.fixed_batch_loss(model, after, True)
    assert _equal(before, after)


def test_fixed_batch_does_not_depend_on_the_global_seed():
    torch.manual_seed(1)
    a = smoke.fixed_batch()
    torch.manual_seed(2)
    b = smoke.fixed_batch()
    assert _equal(a, b)


def test_fixed_batch_does_not_touch_the_global_rng():
    torch.manual_seed(7)
    expected = torch.rand(5)
    torch.manual_seed(7)
    smoke.fixed_batch()
    assert torch.equal(torch.rand(5), expected)

    torch.manual_seed(7)
    state = torch.get_rng_state()
    smoke.fixed_batch()
    assert torch.equal(torch.get_rng_state(), state)


def test_fixed_batch_is_not_a_training_batch():
    torch.manual_seed(42)
    pinn.PINN()
    training = pinn.sample_batch()
    fixed = smoke.fixed_batch()
    assert not torch.equal(training[0], fixed["x_ic"])
    assert not torch.equal(training[3].detach(), fixed["x_pde"])


# --- the validation loss is the training loss, on other points ------------------

@pytest.mark.parametrize("name, derivative_bc", FORMULATIONS)
def test_fixed_batch_loss_is_the_training_loss_formula(name, derivative_bc):
    """On the first training batch it reproduces the loss that `train` logs at iteration 0."""
    untrained = pinn.train(n_epochs=0, derivative_bc=derivative_bc, seed=5, verbose=False)
    torch.manual_seed(5)
    pinn.PINN()  # consume the initialisation, as `train` does
    x_ic, _, t_bc, x_pde, t_pde = pinn.sample_batch()
    batch = dict(x_ic=x_ic, t_bc=t_bc, x_pde=x_pde.detach(), t_pde=t_pde.detach())
    _, history = pinn.train(n_epochs=1, derivative_bc=derivative_bc, seed=5, verbose=False,
                            return_history=True)
    logged = {k: history[0][k] for k in ("loss", "pde", "ic", "bc_u", "bc_ux")}
    assert smoke.fixed_batch_loss(untrained, batch, derivative_bc) == logged
    assert (logged["bc_ux"] is None) == (not derivative_bc)


# --- training is unaffected -----------------------------------------------------

@pytest.mark.parametrize("name, derivative_bc", FORMULATIONS)
def test_validation_leaves_training_and_its_rng_unchanged(name, derivative_bc):
    kw = dict(n_epochs=25, derivative_bc=derivative_bc, seed=42, verbose=False, return_history=True)

    plain, plain_history = pinn.train(**kw)
    plain_next = torch.rand(3)

    # the sequence smoke.py runs: untrained loss, training, trained loss
    batch = smoke.fixed_batch()
    untrained = pinn.train(n_epochs=0, derivative_bc=derivative_bc, seed=42, verbose=False)
    initial = smoke.fixed_batch_loss(untrained, batch, derivative_bc)
    validated, validated_history = pinn.train(**kw)
    state_after_training = torch.get_rng_state()
    final = smoke.fixed_batch_loss(validated, batch, derivative_bc)
    assert torch.equal(torch.get_rng_state(), state_after_training)
    validated_next = torch.rand(3)

    assert all(torch.equal(p, q) for p, q in zip(plain.parameters(), validated.parameters()))
    assert plain_history == validated_history
    assert torch.equal(plain_next, validated_next)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in validated.parameters())
    assert initial["loss"] > 0 and final["loss"] > 0


@pytest.mark.parametrize("name, derivative_bc", FORMULATIONS)
def test_smoke_trains_exactly_what_plain_training_trains(cpu_smoke, name, derivative_bc):
    summary, run_dir = cpu_smoke
    model, history = pinn.train(n_epochs=200, derivative_bc=derivative_bc, seed=42, verbose=False,
                                return_history=True)
    assert summary["runs"][name]["history"] == history
    stored = pinn.load_checkpoint(run_dir / "checkpoints" / f"{name}_seed42.pt")
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), stored.parameters()))


# --- the smoke summary ----------------------------------------------------------

@pytest.mark.parametrize("name", ["A", "B"])
def test_seed_42_smoke_decreases_on_the_fixed_batch(cpu_smoke, name):
    summary, _ = cpu_smoke
    assert summary["passed"] is True
    run = summary["runs"][name]
    initial, final = run["fixed_batch_initial_loss"], run["fixed_batch_final_loss"]
    assert all(isinstance(v, float) and v == v and abs(v) != float("inf") for v in (initial, final))
    assert final < initial
    assert run["fixed_batch"]["generator_seed"] == smoke.FIXED_BATCH_SEED
    assert run["fixed_batch"]["initial"]["loss"] == initial and run["fixed_batch"]["final"]["loss"] == final
    for stage in ("initial", "final"):
        parts = run["fixed_batch"][stage]
        assert (parts["bc_ux"] is None) == (name == "A")
        total = parts["pde"] + parts["ic"] + parts["bc_u"] + (parts["bc_ux"] or 0.0)
        assert parts["loss"] == pytest.approx(total, rel=1e-6)

    check = next(c for c in summary["checks"] if c["name"] == f"{name}: loss decreases on the fixed validation batch")
    assert check["passed"] is True
    assert check["fixed_batch_initial_loss"] == initial and check["fixed_batch_final_loss"] == final
    # the training-batch losses are still recorded, separately, and are not what is asserted
    assert check["training_batch_loss_first"] == run["history"][0]["loss"]
    assert check["training_batch_loss_last"] == run["history"][-1]["loss"]
    assert not any("training loss decreases" in c["name"] for c in summary["checks"])


def test_both_formulations_start_from_the_same_fixed_batch_loss_up_to_the_extra_term(cpu_smoke):
    """A and B share the initialisation, so untrained they differ only by B's derivative term."""
    summary, _ = cpu_smoke
    a, b = (summary["runs"][n]["fixed_batch"]["initial"] for n in ("A", "B"))
    assert a["pde"] == b["pde"] and a["ic"] == b["ic"] and a["bc_u"] == b["bc_u"]
    assert b["loss"] == pytest.approx(a["loss"] + b["bc_ux"], rel=1e-6)

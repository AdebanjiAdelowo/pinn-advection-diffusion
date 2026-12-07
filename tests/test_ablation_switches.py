"""The two DeepXDE-style switches of pinn.train change only what they claim to change."""
import numpy as np
import pytest
import torch
import torch.nn as nn

import pinn


def _rng_state_after(**kw):
    pinn.train(n_epochs=3, seed=11, verbose=False, **kw)
    return torch.get_rng_state().clone()


@pytest.mark.parametrize("kw", [dict(init="glorot_normal"), dict(pde_on_ic_bc=True),
                                dict(init="glorot_normal", pde_on_ic_bc=True)])
def test_switches_leave_the_random_stream_and_batches_unchanged(kw):
    assert torch.equal(_rng_state_after(**kw), _rng_state_after())


def test_glorot_initialisation_is_xavier_normal_with_zero_biases():
    model = pinn.train(n_epochs=0, seed=2, verbose=False, init="glorot_normal")
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    for layer in linears:
        assert torch.count_nonzero(layer.bias) == 0
    w = torch.cat([l.weight.flatten() for l in linears[1:-1]])  # 64 x 64 layers
    assert abs(w.std().item() - np.sqrt(2 / 128)) < 0.01
    again = pinn.train(n_epochs=0, seed=2, verbose=False, init="glorot_normal")
    for a, b in zip(model.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)


def test_default_initialisation_is_untouched():
    a = pinn.train(n_epochs=0, seed=4, verbose=False)
    torch.manual_seed(4)
    b = pinn.PINN(width=64, depth=4)
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(x, y)


def test_switches_change_training_and_unknown_init_is_refused():
    base = pinn.train(n_epochs=5, seed=1, verbose=False)
    extra = pinn.train(n_epochs=5, seed=1, verbose=False, pde_on_ic_bc=True)
    assert not torch.equal(base.net[0].weight, extra.net[0].weight)
    with pytest.raises(ValueError):
        pinn.train(n_epochs=0, init="he")

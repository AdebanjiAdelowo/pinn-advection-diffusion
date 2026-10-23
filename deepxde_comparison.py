"""DeepXDE/PyTorch comparison model; existing PyTorch experiments are untouched."""
import numpy as np


def build_model(seed=42, c=1.0, nu=0.05):
    import deepxde as dde

    dde.config.set_random_seed(seed)
    domain = dde.geometry.GeometryXTime(dde.geometry.Interval(0, 1),
                                        dde.geometry.TimeDomain(0, 0.5))

    def pde(x, u):
        return (dde.grad.jacobian(u, x, j=1)
                + c * dde.grad.jacobian(u, x, j=0)
                - nu * dde.grad.hessian(u, x, i=0, j=0))

    def periodic_boundary(x, on_boundary):
        return on_boundary and np.isclose(x[0], 0)

    bc_value = dde.icbc.PeriodicBC(domain, 0, periodic_boundary,
                                   derivative_order=0)
    bc_derivative = dde.icbc.PeriodicBC(domain, 0, periodic_boundary,
                                        derivative_order=1)
    ic = dde.icbc.IC(domain, lambda x: np.sin(2 * np.pi * x[:, 0:1]),
                     lambda _, on_initial: on_initial)
    data = dde.data.TimePDE(domain, pde, [bc_value, bc_derivative, ic],
                            num_domain=2000, num_boundary=100,
                            num_initial=200, num_test=1024)
    net = dde.nn.FNN([2, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    return dde.Model(data, net)


def train(seed=42, iterations=15000):
    model = build_model(seed=seed)
    model.compile("adam", lr=1e-3)
    model.train(iterations=iterations, display_every=max(1, iterations // 10))
    return model

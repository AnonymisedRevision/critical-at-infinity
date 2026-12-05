import numpy as np

from tailindex import kesten, popdyn


def test_population_dynamics_agrees_with_quadrature():
    """Algorithm 2 on Gaussian inputs (d = 1) must reproduce Algorithm 1 (small CPU budget, 6 % tolerance)."""
    data = dict(d=1, mu=np.zeros((1, 1), np.float32), sd=np.ones((1, 1), np.float32), lap=False, n=1)
    model = popdyn.Unit(data, b=1)
    ref = kesten.kesten_index(0.0, 1.0, 0.8)["kappa"]
    out = popdyn.kappa(model, 0.8, 0.0, 1.0, N=2 ** 12, R=4, n=600, burn=150, seed=0)
    k = out["kappa"]
    assert abs(k / ref - 1) < 0.06, (k, ref)


def test_quickstart_small_budget():
    import quickstart
    r = quickstart.run("relu", 0.8, 1, 1, chains=2 ** 14, burn=200, snaps=8, gap=30, seed=1, device="cpu", verbose=False)
    assert abs(r["est"][0] / r["pred"] - 1) < 0.2, r

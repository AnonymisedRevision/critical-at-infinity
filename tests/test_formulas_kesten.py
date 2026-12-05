import json
import math

import pytest

from tailindex import formulas, kesten

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_theta_star():
    assert abs(formulas.THETA_STAR - 1.795561) < 1e-6


def test_optimal_leak_is_0_6436():
    assert abs(formulas.optimal_leak(1, 1) - 0.6436) < 1e-4


@pytest.mark.parametrize("am,ap,b,d", [(0.0, 1.0, 1, 1), (0.5, 1.0, 4, 10), (1.0, 1.0, 8, 50)])
def test_eta2_closed_form_matches_quadrature(am, ap, b, d):
    e2 = formulas.eta_2(am, ap, b, d)
    assert abs(kesten.log_h(2.0, am, ap, e2, 0.0, b, d)) < 1e-6      # E R^2 = 1 exactly at eta_2


def test_kappa_is_root_of_moment_equation():
    r = kesten.kesten_index(0.0, 1.0, 0.8)
    assert r["stable"] and r["ElogR"] < 0
    assert abs(kesten.log_h(r["kappa"], 0.0, 1.0, 0.8)) < 1e-8
    # ReLU, d = b = 1, eta = 0.8 : kappa about 1.55 (Table II of the paper)
    assert 1.5 < r["kappa"] < 1.6


def test_matches_stored_quadrature():
    f = REPO / "experiments/gaussian/results/E1/relu_d1_b1_eta0.8_lam0_default_tn1_vs0.5.json"
    stored = json.loads(f.read_text(encoding="utf-8"))["theory"]["kappa"]
    assert abs(kesten.kesten_index(0.0, 1.0, 0.8)["kappa"] - stored) < 1e-6 * stored


def test_lambert_law_small_step():
    eta = 0.004
    k = kesten.kesten_index(0.0, 1.0, eta)["kappa"]
    assert abs(eta * k / formulas.THETA_STAR - 1) < 0.03


def test_eta_for_kappa_roundtrip():
    eta = kesten.eta_for_kappa(1.5, 0.0, 1.0, 0.0, 4, 10)
    assert abs(kesten.kesten_index(0.0, 1.0, eta, 0.0, 4, 10)["kappa"] - 1.5) < 1e-5


def test_unstable_step_is_reported():
    assert kesten.kesten_index(1.0, 1.0, 5.0)["stable"] is False

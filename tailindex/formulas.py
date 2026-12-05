"""Closed-form results of the paper (no simulation, no quadrature).

Notation.  A unit s(w.x) is trained by SGD with constant learning rate eta, batch size b, weight decay lam, inputs
x ~ N(0, I_d).  a_minus, a_plus are the slopes of s at -infinity and +infinity.  The weights have a power-law tail with index
kappa, the root of E[R^kappa] = 1 (see tailindex.kesten).
"""
import math

from scipy import special

# theta* = 1 / (2 W(1/e)) = 1.79556..., W = Lambert function.  For a small learning rate, eta * abar2 * kappa / b -> theta*.
THETA_STAR = 1.0 / (2.0 * float(special.lambertw(1.0 / math.e).real))


def abar2(a_minus, a_plus):
    """Largest squared asymptotic slope."""
    return max(a_minus ** 2, a_plus ** 2)


def lambert_index(eta, a_minus, a_plus, b=1):
    """Lambert law: kappa ~ theta* b / (eta * abar2) for small eta (leading order)."""
    return THETA_STAR * b / (eta * abar2(a_minus, a_plus))


def lambert_eta(kappa, a_minus, a_plus, b=1):
    """Inverse of the Lambert law: the learning rate that gives index kappa (leading order, small eta)."""
    return THETA_STAR * b / (kappa * abar2(a_minus, a_plus))


def eta_2(a_minus, a_plus, b=1, d=1):
    """Second-order law: the learning rate at which the index equals 2 (the weights have infinite variance above it).
    eta_2 = 2 b m2 / ((d + 2) m4 + (b - 1) m2^2),  m2 = (a-^2 + a+^2) / 2,  m4 = (a-^4 + a+^4) / 2."""
    m2 = (a_minus ** 2 + a_plus ** 2) / 2
    m4 = (a_minus ** 4 + a_plus ** 4) / 2
    return 2 * b * m2 / ((d + 2) * m4 + (b - 1) * m2 ** 2)


def optimal_leak(b=1, d=1):
    """Leak alpha = a_minus / a_plus of a leaky ReLU that maximises eta_2 (the largest learning rate with finite variance).
    alpha* = sqrt(2 sqrt((d + 2) / (2 d + b + 3)) - 1); for b = d = 1 this is 0.6436."""
    return math.sqrt(2 * math.sqrt((d + 2) / (2 * d + b + 3)) - 1)

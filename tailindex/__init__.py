"""tailindex: the tail index of constant-step SGD on a single unit.

kesten    Algorithm 1: kappa for isotropic Gaussian inputs, by quadrature (deterministic)
popdyn    Algorithm 2: kappa from unlabeled inputs of any data set, by population dynamics
formulas  closed forms: Lambert law, second-order law (eta_2), optimal leak
"""
from . import formulas  # noqa: F401  (light: math/scipy only)

__all__ = ["kesten", "popdyn", "formulas"]

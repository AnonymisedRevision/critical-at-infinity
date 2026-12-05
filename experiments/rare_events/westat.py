"""Statistics of weighted-ensemble output: survival function, local slope, standard errors from independent replicates."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import math

import numpy as np

import wesim as w

E = 10.0 ** (w.LMIN + np.arange(w.NBF - 1) / w.NPD)      # edge j = lower edge of fine bin j+1
LOGE = np.log(E)


def surv_rep(H, nburn, b0=None, b1=None):
    """H (R, nblk, NBF) -> survival per replicate at the edges E, averaged over measurement blocks [b0, b1)."""
    h = H[:, nburn:] if b0 is None else H[:, b0:b1]
    h = h.mean(1)
    tail = np.cumsum(h[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return tail / h.sum(1, keepdims=True)


def pooled(Sr):
    """mean over replicates and its relative standard error."""
    R = Sr.shape[0]
    m = Sr.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rse = Sr.std(0, ddof=1) / math.sqrt(R) / m
    return m, rse


def slope(S, hw=10):
    """kappa_loc at the edges: OLS slope of log S on log t over +-hw fine bins (nan where not available)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(S)
    k = np.full(len(S), np.nan)
    x = np.arange(-hw, hw + 1) * math.log(10.0) / w.NPD
    sxx = (x * x).sum()
    for j in range(hw, len(S) - hw):
        yy = y[j - hw:j + hw + 1]
        if np.all(np.isfinite(yy)):
            k[j] = -(x * yy).sum() / sxx
    return k


def slope_jack(Sr, hw=10):
    """local slope of the pooled survival function and replicate-jackknife standard error."""
    R = Sr.shape[0]
    k = slope(Sr.mean(0), hw)
    tot = Sr.sum(0)
    loo = np.array([slope((tot - Sr[r]) / (R - 1), hw) for r in range(R)])
    with np.errstate(invalid="ignore"):
        se = np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))
    return k, se, loo


def at(t):
    return int(np.argmin(np.abs(LOGE - math.log(t))))

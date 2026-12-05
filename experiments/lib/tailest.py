"""Tail-index estimation from log-binned histograms (G groups of chains -> group jackknife SEs)."""
import json
import math
import os

import numpy as np

from gpusim import NB, NPD, LMIN, LMAX

EDGES = 10.0 ** (LMIN + np.arange(NB - 1) / NPD)  # edge j = lower edge of bin j+1 (default resolution)
LOGQ = math.log(10.0) / NPD


def npd_of(nb):
    return int(round((nb - 2) / (LMAX - LMIN)))


def edges_of(nb):
    """edges for a histogram with nb bins (resolution inferred from nb)."""
    return 10.0 ** (LMIN + np.arange(nb - 1) / npd_of(nb))


def surv(h):
    """h (..., NB) counts -> (S at edges (..., NB-1), tail counts (..., NB-1), total (...))."""
    h = np.asarray(h, dtype=np.float64)
    tail = np.cumsum(h[..., ::-1], axis=-1)[..., ::-1][..., 1:]
    tot = h.sum(-1, keepdims=True)
    return tail / tot, tail, tot[..., 0]


def _jack(fn, hg, *args):
    """group jackknife of estimator fn(pooled_hist, *args) -> (est, se, leave-one-out values)."""
    G = hg.shape[0]
    full = fn(hg.sum(0), *args)
    tot = hg.sum(0)
    loo = np.array([fn(tot - hg[g], *args) for g in range(G)])
    se = math.sqrt((G - 1) / G * np.sum((loo - loo.mean()) ** 2)) if np.all(np.isfinite(loo)) else float("nan")
    return full, se, loo


def fit_range(h, s_hi=1e-3, s_lo=10 ** -8.5, min_count=200):
    """Edge index range [j0, j1] for the second-order fit: S in [s_lo, s_hi] and every bin in the range has
    >= min_count counts (deepest admissible range)."""
    S, tail, tot = surv(h)
    j0 = int(np.argmax(S <= s_hi))
    j1 = j0
    while j1 + 1 < len(S) and S[j1 + 1] >= s_lo and h[j1 + 1] >= min_count:
        j1 += 1
    return j0, j1


def adequate_end(h, j0, min_count=200):
    j1 = j0
    while j1 + 1 < len(h) - 1 and h[j1 + 1] >= min_count:
        j1 += 1
    return j1


def _wls(x, y, w, X):
    W = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    return coef


def _fit2(h, j0, j1):
    S, tail, tot = surv(h)
    j = np.arange(j0, j1 + 1)
    t = edges_of(len(h))[j]
    ok = S[j] > 0
    j, t = j[ok], t[ok]
    y = np.log(S[j])
    X = np.stack([np.ones_like(t), -np.log(t), 1.0 / t], 1)
    coef = _wls(np.log(t), y, tail[j], X)
    return coef[1]


def _fit2_full(h, j0, j1):
    S, tail, tot = surv(h)
    j = np.arange(j0, j1 + 1)
    t = edges_of(len(h))[j]
    y = np.log(S[j])
    X = np.stack([np.ones_like(t), -np.log(t), 1.0 / t], 1)
    return _wls(np.log(t), y, tail[j], X)


def _ols(h, j0, j1):
    S, tail, tot = surv(h)
    j = np.arange(j0, j1 + 1)
    j = j[S[j] > 0]
    x = np.log(edges_of(len(h))[j])
    y = np.log(S[j])
    return -np.polyfit(x, y, 1)[0]


def _hill_binned(h, ju):
    """Binned-Pareto MLE above edge ju (bins ju+1, ju+2, ...; overflow ignored). Bins are log-uniform with ratio
    q, so the bin offset m is geometric with P(m) = q^{-m k}(1-q^{-k}); closed-form MLE."""
    cnt = np.asarray(h[ju + 1:len(h) - 1], dtype=np.float64)
    n = cnt.sum()
    if n <= 0:
        return float("nan")
    m = np.arange(len(cnt))
    mbar = (m * cnt).sum() / n
    if mbar <= 0:
        return float("inf")
    return math.log((1 + mbar) / mbar) / (math.log(10.0) / npd_of(len(h)))


def local_slope(h, half_window_dec=0.5, min_tail=50):
    """kappa_loc(t) = -dlog S / dlog t by OLS over [t/10^hw, t*10^hw]. Returns (t, kappa_loc)."""
    S, tail, tot = surv(h)
    E = edges_of(len(h))
    hw = int(round(half_window_dec * npd_of(len(h))))
    ts, ks = [], []
    x = np.log(E)
    for j in range(hw, len(h) - 1 - hw):
        lo, hi = j - hw, j + hw
        if tail[hi] < min_tail or S[lo] > 0.5:
            continue
        yy = np.log(S[lo:hi + 1])
        ks.append(-np.polyfit(x[lo:hi + 1], yy, 1)[0])
        ts.append(E[j])
    return np.array(ts), np.array(ks)


def estimate(hist, min_count=200, s_lo=10 ** -8.5, s_hi=1e-3, fracs=(1e-3, 1e-5, 1e-7)):
    """hist: (G, NB) or (2, G, NB) array. Returns dict of estimates with jackknife SEs."""
    hg = np.asarray(hist, dtype=np.float64)
    if hg.ndim == 3:
        hg = hg.sum(0)
    tot = hg.sum(0)
    EDGES = edges_of(hg.shape[-1])
    S, tail, n = surv(tot)
    out = dict(n_samples=float(n))
    j0, j1 = fit_range(tot, s_hi, s_lo, min_count)
    out["fit2_range_t"] = [float(EDGES[j0]), float(EDGES[j1])]
    out["fit2_range_S"] = [float(S[j0]), float(S[j1])]
    if j1 - j0 >= 8:
        k, se, _ = _jack(_fit2, hg, j0, j1)
        coef = _fit2_full(tot, j0, j1)
        out.update(kappa_fit2=float(k), kappa_fit2_se=float(se), fit2_a=float(coef[2]), fit2_c=float(coef[0]))
    else:
        out.update(kappa_fit2=float("nan"), kappa_fit2_se=float("nan"))
    # supplementary (declared after seeing that the S<=1e-3 start lies in the body when kappa>~2):
    # the same second-order model fitted only over S in [10^-8.5, 1e-5]
    k0, k1 = fit_range(tot, 1e-5, s_lo, min_count)
    if k1 - k0 >= 8:
        k, se, _ = _jack(_fit2, hg, k0, k1)
        out.update(kappa_fit2_deep=float(k), kappa_fit2_deep_se=float(se))
    else:
        out.update(kappa_fit2_deep=float("nan"), kappa_fit2_deep_se=float("nan"))
    # deep: deepest 2.5 decades of S with adequate counts
    je = adequate_end(tot, j0, min_count)
    Se = S[je]
    jd0 = int(np.argmax(S <= Se * 10 ** 2.5))
    out["deep_range_t"] = [float(EDGES[jd0]), float(EDGES[je])]
    out["deep_range_S"] = [float(S[jd0]), float(S[je])]
    if je - jd0 >= 8:
        k, se, _ = _jack(_ols, hg, jd0, je)
        out.update(kappa_deep=float(k), kappa_deep_se=float(se))
    else:
        out.update(kappa_deep=float("nan"), kappa_deep_se=float("nan"))
    for p in fracs:
        key = f"hill_{p:.0e}"
        if S[-1] > p or n * p < 100:
            out[key], out[key + "_se"] = float("nan"), float("nan")
            continue
        ju = int(np.argmax(S <= p))
        k, se, _ = _jack(_hill_binned, hg, ju)
        out[key], out[key + "_se"] = float(k), float(se)
        out[key + "_u"] = float(EDGES[ju])
    t, kl = local_slope(tot)
    out["loc_t"] = t.tolist()
    out["loc_k"] = kl.tolist()
    return out


def moments(hist, ps):
    """E|W|^p from the pooled histogram (geometric bin centres), with group-jackknife SE."""
    hg = np.asarray(hist, dtype=np.float64)
    if hg.ndim == 3:
        hg = hg.sum(0)
    nb = hg.shape[-1]
    mid = 10.0 ** (LMIN + (np.arange(nb) - 0.5) / npd_of(nb))
    mid[0] = 10.0 ** LMIN * 0.5
    res = {}
    for p in ps:
        f = lambda h: float((h[:-1] * mid[:-1] ** p).sum() / h.sum())
        m, se, _ = _jack(f, hg)
        res[p] = (m, se)
    return res


# ------------------------------------------------------------------------------------------------ storage
def trim_hist(h):
    h = np.asarray(h)
    nz = np.nonzero(h.reshape(-1, h.shape[-1]).sum(0))[0]
    lo, hi = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 1)
    return dict(lo=lo, shape=list(h.shape), data=h[..., lo:hi].tolist())


def untrim_hist(d):
    h = np.zeros(d["shape"], dtype=np.int64)
    arr = np.asarray(d["data"], dtype=np.int64)
    h[..., d["lo"]:d["lo"] + arr.shape[-1]] = arr
    return h


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)

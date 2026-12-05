"""Module 0 / Algorithm 1: deterministic Kesten-index calculator for constant-step SGD on a single neuron.

    R^2 = (c - alpha*A)^2 + alpha^2 * B * Q,   c = 1 - eta*lam,  alpha = eta/b,
    A = a+^2 Xp + a-^2 Xm,  B = a+^4 Xp + a-^4 Xm,  K ~ Bin(b,1/2), Xp ~ chi2_K, Xm ~ chi2_{b-K}, Q ~ chi2_{d-1}.
    h(s) = E R^s,  kappa = unique root s>0 of log h(s) = 0 (requires E log R < 0).

Quadrature (no randomness):
  * condition on K = k (binomial weights);
  * (Xp, Xm) -> chi variables (tp, tm) = (sqrt Xp, sqrt Xm), then polar coordinates
        tp = rho cos(th)/|a+|,  tm = rho sin(th)/|a-|  =>  A = rho^2,  B = rho^2 (a+^2 cos^2 th + a-^2 sin^2 th),
    so that the zero set of c - alpha*A is the single circle rho = rho0 = sqrt(c/alpha). If only one of the two
    variables is present (k in {0,b}, or a slope is zero, or |a-| = |a+|) the integral is 1-d in rho.
  * rho: tanh-sinh (double-exponential) rule on segments split at rho0 (handles the integrable singularity
    |c-alpha A|^s, and the log singularity of E log R) and at the location of the exponentially tilted peak
    rho*^2 = c/alpha + 2 s a^2 (this is what makes large s, i.e. the Lambert regime, accurate);
  * th: Gauss-Legendre on [0, pi/2];  q = sqrt(Q): Gauss-Legendre on a range covering the tilted chi_{d-1} law;
  * everything in log space with log-sum-exp; float64 on the GPU if available.
Root: bracketing + Brent (scipy.optimize.brentq) on log h.
"""
import math
from functools import lru_cache

import numpy as np
import torch
from scipy import optimize, special

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float64
THETA_STAR = 1.0 / (2.0 * special.lambertw(1.0 / math.e).real)  # 1.79556...


@lru_cache(maxsize=None)
def _gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


@lru_cache(maxsize=None)
def _ts(m, tmax=3.2):
    """tanh-sinh nodes on (-1,1): returns (y = 1 - |x| measured from nearest endpoint, sign, weight)."""
    h = tmax / m
    t = np.arange(-m, m + 1) * h
    u = 0.5 * math.pi * np.sinh(t)
    x = np.tanh(u)
    # distance to the nearest endpoint, computed without cancellation: 1 - tanh|u| = 2/(exp(2|u|)+1)
    dist = 2.0 / (np.exp(2 * np.abs(u)) + 1.0)
    w = h * 0.5 * math.pi * np.cosh(t) / np.cosh(u) ** 2
    return x, dist, np.sign(t), w


def _seg_nodes(lo, hi, m):
    """tanh-sinh nodes/weights on [lo,hi] (log-weights). Nodes computed from the nearest endpoint."""
    x, dist, sg, w = _ts(m)
    half = 0.5 * (hi - lo)
    pts = np.where(sg < 0, lo + half * dist, hi - half * dist)
    pts = np.where(sg == 0, 0.5 * (lo + hi), pts)
    lw = np.log(w * half + 1e-300)
    return pts, lw


def _rho_nodes(breaks, m):
    P, LW = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        if hi - lo <= 1e-14 * max(1.0, hi):
            continue
        p, lw = _seg_nodes(lo, hi, m)
        P.append(p)
        LW.append(lw)
    return np.concatenate(P), np.concatenate(LW)


def _logchi(t, nu):
    """log density of the chi_nu distribution at t>0."""
    return (nu - 1) * np.log(t) - 0.5 * t * t - (0.5 * nu - 1) * math.log(2.0) - special.gammaln(0.5 * nu)


class _Cfg:
    def __init__(self, am, ap, eta, lam, b, d):
        self.a2m, self.a2p = float(am) ** 2, float(ap) ** 2
        self.eta, self.lam, self.b, self.d = float(eta), float(lam), int(b), int(d)
        self.c = 1.0 - eta * lam
        self.alpha = eta / b


def _components(cf):
    """List of (log binomial weight, kind, params) for the conditional integrals over K."""
    b = cf.b
    out = []
    if cf.a2p == cf.a2m:
        # K irrelevant: A = a^2 chi2_b
        out.append((0.0, "1d", (b, cf.a2p)))
        return out
    for k in range(b + 1):
        lw = special.gammaln(b + 1) - special.gammaln(k + 1) - special.gammaln(b - k + 1) - b * math.log(2.0)
        P = k >= 1 and cf.a2p > 0
        M = (b - k) >= 1 and cf.a2m > 0
        if P and M:
            out.append((lw, "2d", (k, cf.a2p, b - k, cf.a2m)))
        elif P:
            out.append((lw, "1d", (k, cf.a2p)))
        elif M:
            out.append((lw, "1d", (b - k, cf.a2m)))
        else:
            out.append((lw, "0d", None))
    return out


def _nodes(cf, s, kind, par, ref):
    """Returns (A, B, logw) numpy arrays over the (Xp,Xm) quadrature nodes for one K-component."""
    m_rho = 60 * ref
    n_th = int((48 + 6 * math.sqrt(s + 1)) * ref)
    if kind == "0d":
        return np.zeros(1), np.zeros(1), np.zeros(1)
    if kind == "1d":
        nu, a2 = par
        amax2 = a2
    else:
        k1, a2p, k2, a2m = par
        nu = k1 + k2
        amax2 = max(a2p, a2m)
    amax = math.sqrt(amax2)
    c, al = cf.c, cf.alpha
    rho_star2 = max(c, 0) / al + amax2 * (2 * s + nu - 1)
    rho_max = math.sqrt(max(c, 0) / al + amax2 * (2 * s + nu + cf.d + 4)) + 14 * amax
    br = [0.0, rho_max]
    if c > 0:
        br.append(math.sqrt(c / al))
    br.append(math.sqrt(max(rho_star2, 0)))
    br.append(amax * (math.sqrt(nu) + 6))
    br = sorted(set([min(max(x, 0.0), rho_max) for x in br]))
    rho, lwr = _rho_nodes(br, m_rho)
    if kind == "1d":
        a = math.sqrt(a2)
        t = rho / a
        logw = lwr + _logchi(t, nu) - math.log(a)
        A = rho * rho
        B = a2 * A
        return A, B, logw
    xg, wg = _gl(n_th)
    th = 0.25 * math.pi * (xg + 1)
    lwt = np.log(0.25 * math.pi * wg)
    ap, am_ = math.sqrt(a2p), math.sqrt(a2m)
    R_, T_ = np.meshgrid(rho, th, indexing="ij")
    tp = R_ * np.cos(T_) / ap
    tm = R_ * np.sin(T_) / am_
    logw = (lwr[:, None] + lwt[None, :] + _logchi(tp, k1) + _logchi(tm, k2) + np.log(R_) - math.log(ap) - math.log(am_))
    A = R_ * R_
    B = A * (a2p * np.cos(T_) ** 2 + a2m * np.sin(T_) ** 2)
    return A.ravel(), B.ravel(), logw.ravel()


def _qnodes(cf, s, ref):
    d = cf.d
    if d == 1:
        return np.zeros(1), np.zeros(1)
    nu = d - 1
    n_q = int(64 * ref)
    lo = max(0.0, math.sqrt(max(nu - 1, 0)) - 9.0)
    hi = math.sqrt(s + nu + 1) + 10.0
    xg, wg = _gl(n_q)
    q = lo + (hi - lo) * 0.5 * (xg + 1)
    lw = np.log(0.5 * (hi - lo) * wg) + _logchi(q, nu)
    return q * q, lw


def _logh_and_mass(cf, s, ref=1, want_elog=False, max_cells=12_000_000):
    """log h(s) (and total quadrature mass, should be 1; and E log R if want_elog). The K-components are
    concatenated into batches of at most max_cells (nodes x q-nodes) cells, one device call per batch."""
    Qv, lwq = _qnodes(cf, s, ref)
    Qt = torch.tensor(Qv, dtype=DT, device=DEV)
    lwqt = torch.tensor(lwq, dtype=DT, device=DEV)
    terms, masses, elogs = [], [], []

    def flush(buf):
        if not buf:
            return
        At, Bt, lwt = (torch.tensor(np.concatenate([x[i] for x in buf]), dtype=DT, device=DEV)[:, None]
                       for i in range(3))
        lwt = lwt + lwqt[None, :]
        T = cf.c - cf.alpha * At
        R2 = T * T + (cf.alpha ** 2) * Bt * Qt[None, :]
        logR = 0.5 * torch.log(torch.clamp(R2, min=1e-300))
        terms.append(torch.logsumexp((s * logR + lwt).reshape(-1), 0))
        masses.append(torch.logsumexp(lwt.reshape(-1), 0))
        if want_elog:
            elogs.append(float((torch.exp(lwt) * logR).sum()))

    buf, size = [], 0
    for lwk, kind, par in _components(cf):
        A, B, lw = _nodes(cf, s, kind, par, ref)
        n = len(A) * len(Qv)
        if buf and size + n > max_cells:
            flush(buf)
            buf, size = [], 0
        buf.append((A, B, lw + lwk))
        size += n
    flush(buf)
    lh = float(torch.logsumexp(torch.stack(terms), 0))
    lm = float(torch.logsumexp(torch.stack(masses), 0))
    return lh, lm, (sum(elogs) if want_elog else None)


def elog_R(am, ap, eta, lam=0.0, b=1, d=1, ref=1):
    cf = _Cfg(am, ap, eta, lam, b, d)
    _, lm, el = _logh_and_mass(cf, 0.0, ref, want_elog=True)
    return el / math.exp(lm)


def log_h(s, am, ap, eta, lam=0.0, b=1, d=1, ref=1):
    cf = _Cfg(am, ap, eta, lam, b, d)
    lh, lm, _ = _logh_and_mass(cf, s, ref)
    return lh - lm  # normalise by the quadrature mass (removes the common discretisation error of the density)


def kesten_index(a_minus, a_plus, eta, lam=0.0, b=1, d=1, ref=1, s_max=2000.0, xtol=1e-12):
    """Returns dict(kappa, ElogR, stable). kappa = inf if no root below s_max; nan if unstable."""
    el = elog_R(a_minus, a_plus, eta, lam, b, d, ref)
    if not el < 0:
        return dict(kappa=float("nan"), ElogR=el, stable=False)
    f = lambda s: log_h(s, a_minus, a_plus, eta, lam, b, d, ref)
    lo = 1e-3
    while f(lo) >= 0 and lo > 1e-9:
        lo /= 10
    hi = 0.5
    while f(hi) <= 0:
        lo = hi
        hi *= 2
        if hi > s_max:
            return dict(kappa=float("inf"), ElogR=el, stable=True)
    k = optimize.brentq(f, lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps * 16, maxiter=200)
    return dict(kappa=float(k), ElogR=float(el), stable=True)


def eta_for_kappa(target, a_minus=0.0, a_plus=1.0, lam=0.0, b=1, d=1, eta_lo=1e-3, eta_hi=None, tol=1e-7):
    """Step size eta with kappa(eta) = target. Uses kappa(eta) = target <=> log h_eta(target) = 0 (h convex,
    h(0)=1, h'(0)=E log R<0), so each iterate costs one evaluation of h; Brent in log(eta) from a Lambert-law
    initial bracket. The root is checked for stability (E log R < 0) and re-verified with kesten_index."""
    g = lambda le: log_h(target, a_minus, a_plus, math.exp(le), lam, b, d)
    ab2 = max(a_minus ** 2, a_plus ** 2)
    e0 = THETA_STAR * b / (ab2 * target)
    lo, hi = math.log(e0) - 0.3, math.log(e0) + 0.3
    while g(lo) > 0:
        lo -= 0.3
    while g(hi) < 0:
        hi += 0.3
    le = optimize.brentq(g, lo, hi, xtol=tol)
    eta = math.exp(le)
    chk = kesten_index(a_minus, a_plus, eta, lam, b, d)
    assert chk["stable"] and abs(chk["kappa"] - target) < 1e-5 * target, chk
    return eta


def slope_for_kappa(target, eta, lam=0.0, b=1, d=1, a_plus=1.0, grid=41, alpha_range=(0.0, 1.0)):
    """All leaky slopes alpha in alpha_range (a- = alpha, a+ = a_plus) with kappa = target (kappa depends on
    alpha^2, so -alpha is a solution too). Returns sorted list (possibly empty = not attainable) and the scan."""
    al = np.linspace(alpha_range[0], alpha_range[1], grid)
    ks = np.array([kesten_index(a, a_plus, eta, lam, b, d)["kappa"] for a in al])
    f = lambda a: kesten_index(a, a_plus, eta, lam, b, d)["kappa"] - target
    roots = []
    for i in range(grid - 1):
        f0, f1 = ks[i] - target, ks[i + 1] - target
        if f0 == 0:
            roots.append(al[i])
        elif np.isfinite(f0) and np.isfinite(f1) and f0 * f1 < 0:
            roots.append(optimize.brentq(f, al[i], al[i + 1], xtol=1e-10))
    return sorted(roots), (al, ks)


# ------------------------------------------------------------------------------------------- Monte Carlo check
def mc_kappa(a_minus, a_plus, eta, lam=0.0, b=1, d=1, n=100_000_000, seed=1, chunk=10_000_000, n_batches=20):
    """Plain Monte Carlo of the root of E R^s = 1 (sampling R directly from the formula). Returns (kappa, se)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    c, al = 1 - eta * lam, eta / b
    logRs = []
    done = 0
    while done < n:
        m = min(chunk, n - done)
        z = torch.randn(m, b, generator=g, device=DEV, dtype=DT)
        a2 = torch.where(z > 0, torch.tensor(a_plus ** 2, dtype=DT, device=DEV),
                         torch.tensor(a_minus ** 2, dtype=DT, device=DEV))
        z2 = z * z
        T = c - al * (a2 * z2).sum(1)
        R2 = T * T
        if d > 1:
            Q = 2 * torch._standard_gamma(torch.full((m,), (d - 1) / 2, dtype=DT, device=DEV), generator=g)
            R2 = R2 + al * al * (a2 * a2 * z2).sum(1) * Q
        logRs.append((0.5 * torch.log(R2)).float())
        done += m
    logR = torch.cat(logRs).double()

    def root(x):
        def lh(s):
            y = s * x
            return float(torch.logsumexp(y, 0) - math.log(x.numel()))
        lo, hi = 1e-3, 0.5
        while lh(hi) <= 0:
            lo, hi = hi, hi * 2
        return optimize.brentq(lh, lo, hi, xtol=1e-9)
    k = root(logR)
    ks = [root(ch) for ch in torch.chunk(logR, n_batches)]
    se = float(np.std(ks, ddof=1) / math.sqrt(n_batches))
    del logR
    torch.cuda.empty_cache()
    return k, se, float(np.mean(ks))


if __name__ == "__main__":
    import time
    for am, ap in [(1, 1), (0, 1), (0.5, 1)]:
        for eta in (1.0, 0.8, 0.6):
            t = time.time()
            r = kesten_index(am, ap, eta)
            print(am, ap, eta, r, f"{time.time() - t:.2f}s")

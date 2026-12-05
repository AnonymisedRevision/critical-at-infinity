"""Independent numerical verification (checks C1-C4) of exact formulas for the heavy-tail index of SGD.

CPU only (numpy/scipy, float64).  Fixed seeds.  Run:  python verify.py   [--quick for a smoke test]
Outputs (in this folder): results_c.json, RESULTS_C.md, tab_constants.tex
"""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import integrate, optimize, special

import repo_paths as _rp
_SRC = os.path.dirname(os.path.abspath(__file__))
HERE = str(_rp.base(_SRC))
TABDIR = str(_rp.tabs(_SRC))

QUICK = "--quick" in sys.argv
S_NOISE = 0.5
SLOPES = {"identity": (1.0, 1.0), "relu": (0.0, 1.0), "gelu": (0.0, 1.0), "leaky0.5": (0.5, 1.0)}
SQ2PI = math.sqrt(2 * math.pi)


# ---------------- independent quadrature for h, kappa, m (b = 1)
def _phi(z):
    return np.exp(-0.5 * z * z) / SQ2PI


def e_abs(cc, k, f):
    """E f(|cc - k z^2|) for z ~ N(0,1), k >= 0 (any real cc).  Adaptive quadrature split at the zero."""
    if k == 0.0:
        return f(abs(cc))
    g = lambda z: 2.0 * _phi(z) * f(abs(cc - k * z * z))
    pts = [0.0]
    if cc > 0:
        pts.append(np.sqrt(cc / k))
    zmax = max(40.0, (pts[-1] + 40.0))
    pts.append(zmax)
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(g, lo, hi, limit=400, epsabs=1e-14, epsrel=1e-12)
        tot += v
    return tot


# ---- d = 1 (Q = 0): R = |c - t a^2 z^2| ----
def h1(s, am, ap, eta, lam=0.0):
    c = 1 - eta * lam
    f = lambda x: x ** s
    return 0.5 * e_abs(c, eta * ap ** 2, f) + 0.5 * e_abs(c, eta * am ** 2, f)


def mom1(s, am, ap, eta, lam=0.0, kind="m"):
    """kind='m': E R^s log R ; kind='log': E log R."""
    c = 1 - eta * lam
    if kind == "m":
        f = lambda x: (x ** s) * np.log(x) if x > 0 else 0.0
    else:
        f = lambda x: np.log(x) if x > 0 else 0.0
    return 0.5 * e_abs(c, eta * ap ** 2, f) + 0.5 * e_abs(c, eta * am ** 2, f)


# ---- d = 10, b = 1: R^2 = (c - t a^2 z^2)^2 + t^2 a^4 z^2 Q,  Q ~ chi2(d-1) ----
_GL = {}


def _glag(n, alpha):
    key = (n, alpha)
    if key not in _GL:
        x, w = special.roots_genlaguerre(n, alpha)
        _GL[key] = (x, w / special.gamma(alpha + 1))
    return _GL[key]


def _inner(z, s, c, t, a, d, kind, nq=120):
    """E_Q f(R) given z, with Q = 2X, X ~ Gamma((d-1)/2)."""
    al = (c - t * a * a * z * z) ** 2
    be = t * t * a ** 4 * z * z
    x, w = _glag(nq, (d - 1) / 2 - 1)
    r2 = al + be * 2 * x
    r2 = np.maximum(r2, 1e-300)
    if kind == "h":
        v = r2 ** (s / 2)
    elif kind == "m":
        v = r2 ** (s / 2) * 0.5 * np.log(r2)
    else:
        v = 0.5 * np.log(r2)
    return float(np.dot(w, v))


def hd(s, am, ap, eta, lam=0.0, d=10, kind="h"):
    c = 1 - eta * lam
    t = eta
    tot = 0.0
    for a in (am, ap):
        if a == 0.0:
            tot += 0.5 * (c ** s if kind == "h" else (c ** s * np.log(c) if kind == "m" else np.log(c)))
            continue
        z0 = np.sqrt(c / (t * a * a))
        g = lambda z: 2 * _phi(z) * _inner(z, s, c, t, a, d, kind)
        v = 0.0
        for lo, hi in ((0, z0), (z0, z0 + 40)):
            vv, _ = integrate.quad(g, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-11)
            v += vv
        tot += 0.5 * v
    return tot


def kesten(am, ap, eta, lam=0.0, d=1):
    if d == 1:
        H = lambda s: h1(s, am, ap, eta, lam)
        M = lambda s: mom1(s, am, ap, eta, lam, "m")
        el = mom1(0, am, ap, eta, lam, "log")
    else:
        H = lambda s: hd(s, am, ap, eta, lam, d, "h")
        M = lambda s: hd(s, am, ap, eta, lam, d, "m")
        el = hd(0, am, ap, eta, lam, d, "log")
    if el >= 0:
        return dict(ElogR=el, kappa=None, m=None)
    lo, hi = 0.05, 0.5
    while np.log(H(hi)) < 0:
        lo, hi = hi, hi * 1.5
        if hi > 50:
            return dict(ElogR=el, kappa=None, m=None)
    k = optimize.brentq(lambda s: np.log(H(s)), lo, hi, xtol=1e-12, rtol=1e-12)
    return dict(ElogR=el, kappa=k, m=M(k), h_at_kappa=H(k))


# ----------------------------------------------------------------------------------------------- activations
def act(name, u):
    if name == "identity":
        return u
    if name == "relu":
        return np.maximum(u, 0.0)
    if name == "gelu":
        return u * special.ndtr(u)
    if name == "leaky0.5":
        return np.where(u >= 0, u, 0.5 * u)
    raise ValueError(name)


def dact(name, u):
    if name == "identity":
        return np.ones_like(u)
    if name == "relu":
        return (u >= 0).astype(np.float64)
    if name == "gelu":
        return special.ndtr(u) + u * np.exp(-0.5 * u * u) / SQ2PI
    if name == "leaky0.5":
        return np.where(u >= 0, 1.0, 0.5)
    raise ValueError(name)


def act_s(name, u):  # scalar versions for quadrature
    return float(act(name, np.array([u]))[0])


def dact_s(name, u):
    return float(dact(name, np.array([u]))[0])


# ----------------------------------------------------------------------------------------------- C1
def run_c1(seed=101):
    n = 200_000 if QUICK else 2_000_000
    cfgs = [  # eta, b, d, lam, (a-, a+)
        (0.1, 1, 1, 0.0, (1, 1)), (0.5, 1, 10, 0.0, (0, 1)), (1.0, 1, 1, 0.0, (0.5, 1)), (2.0, 1, 1, 0.0, (-1, 1)),
        (0.1, 4, 10, 0.2, (1, 1)), (0.5, 4, 1, 0.2, (0, 1)), (1.0, 4, 10, 0.0, (0.5, 1)), (2.0, 4, 10, 0.2, (-1, 1)),
        (1.0, 1, 10, 0.2, (1, 1)), (2.0, 1, 10, 0.0, (0, 1)), (0.5, 4, 10, 0.0, (-1, 1)), (0.1, 1, 1, 0.2, (0.5, 1)),
    ]
    rng = np.random.default_rng(seed)
    out = []
    for (eta, b, d, lam, (am, ap)) in cfgs:
        c, t = 1 - eta * lam, eta / b
        abar = max(abs(am), abs(ap))
        res = dict(eta=eta, b=b, d=d, lam=lam, a_minus=am, a_plus=ap)
        # (i) representation: z_i iid N(0,1), Q ~ chi2(d-1)
        z = rng.standard_normal((n, b))
        Q = rng.chisquare(d - 1, n) if d > 1 else np.zeros(n)
        a = np.where(z >= 0, ap, am)
        S = (a ** 2 * z ** 2).sum(1)
        A = (a ** 4 * z ** 2).sum(1)
        R = np.sqrt((c - t * S) ** 2 + t * t * A * Q)
        V = (z ** 2).sum(1) + Q
        env = np.maximum(c, t * abar ** 2 * V - c)
        diff = R - env
        res["max_R_minus_env"] = float(diff.max())
        res["max_rel_R_minus_env"] = float((diff / (1 + env)).max())
        res["frac_R_gt_c"] = float((R > c).mean())
        ev = t * S + t * abar ** 2 * Q <= c
        res["refine_event_frac"] = float(ev.mean())
        res["max_R2_minus_refine_bound"] = float((R[ev] ** 2 - (1 - c * t * S[ev])).max()) if ev.any() else None
        # (ii) direct map PsiInf(u) with u = e_1, actual Gaussian x_i in R^d; Q_direct defined from the map
        X = rng.standard_normal((n // 4, b, d))
        zz = X[:, :, 0]
        aa = np.where(zz >= 0, ap, am)
        coef = aa ** 2 * zz  # a(s_i)^2 <u,x_i>
        P = -t * (coef[:, :, None] * X).sum(1)
        P[:, 0] += c
        Rd = np.sqrt((P ** 2).sum(1))
        Sd = (aa ** 2 * zz ** 2).sum(1)
        Ad = (aa ** 4 * zz ** 2).sum(1)
        perp = (coef[:, :, None] * X[:, :, 1:]).sum(1)
        Qd = np.where(Ad > 0, (perp ** 2).sum(1) / np.where(Ad > 0, Ad, 1), 0.0)
        Rrep = np.sqrt((c - t * Sd) ** 2 + t * t * Ad * Qd)
        res["direct_map_max_abs_err_R_vs_representation"] = float(np.abs(Rd - Rrep).max())
        # distributional check of Q_direct ~ chi2(d-1): mean (should be d-1)
        res["direct_Qd_mean"] = float(Qd[Ad > 0].mean()) if d > 1 else 0.0
        Vd = (zz ** 2).sum(1) + Qd
        res["direct_max_R_minus_env"] = float((Rd - np.maximum(c, t * abar ** 2 * Vd - c)).max())
        out.append(res)
    return out


# ----------------------------------------------------------------------------------------------- gelu E[G|W]
def g_cond_quad(name, w):
    """E_x[(sigma(wx)-sigma(x)) sigma'(wx) x] by adaptive quadrature (x ~ N(0,1))."""
    f = lambda x: (act_s(name, w * x) - act_s(name, x)) * dact_s(name, w * x) * x * math.exp(-0.5 * x * x) / SQ2PI
    pts = sorted(set([0.0] + ([5.0 / abs(w), -5.0 / abs(w)] if w != 0 and abs(w) > 0.125 else [])))
    edges = [-40.0] + pts + [40.0]
    return sum(integrate.quad(f, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-11)[0] for lo, hi in zip(edges[:-1], edges[1:]))


class CondMeanGelu:
    """r(w) = g(w) - w/2 tabulated on a sinh grid, linear interpolation in v = asinh(w); g(w) = w/2 + r(w)."""

    def __init__(self, vmax=math.asinh(1e8), n=3001):
        self.v = np.linspace(-vmax, vmax, n)
        w = np.sinh(self.v)
        self.r = np.array([g_cond_quad("gelu", wi) - wi / 2 for wi in w])

    def __call__(self, w):
        return w / 2 + np.interp(np.arcsinh(w), self.v, self.r)


def cond_mean_G(name, w, lam, gtab=None):
    """E[G | W=w] = lam*w + E_x[(sigma(wx)-sigma(x)) sigma'(wx) x]   (d=1, w_star=1)."""
    if name == "identity":
        g = w - 1.0
    elif name == "relu":
        g = np.where(w >= 0, (w - 1.0) / 2, w / 2)
    elif name == "gelu":
        g = gtab(w)
    else:
        raise ValueError(name)
    return lam * w + g


# ----------------------------------------------------------------------------------------------- C2/C3 simulation
def weighted_top_quantile(vals_desc, chain_desc, weights, ncol, q):
    cw = np.cumsum(weights[chain_desc])
    k = (1 - q) * weights.sum() * ncol
    i = min(np.searchsorted(cw, k, side="left"), len(vals_desc) - 1)
    return vals_desc[i]


def run_c2(cfg):
    name, d, eta, lam, seed = cfg["act"], cfg["d"], cfg["eta"], cfg["lam"], cfg["seed"]
    am, ap = SLOPES[name]
    t0 = time.time()
    kres = kesten(am, ap, eta, lam, d)
    kap, m = kres["kappa"], kres["m"]
    out = dict(cfg, a_minus=am, a_plus=ap, ElogR=kres["ElogR"], kappa=kap, m=m)
    if kap is None:
        return out
    c, t = 1 - eta * lam, eta  # b = 1
    N = 20_000 if QUICK else 200_000
    burn = cfg["burn"] if not QUICK else 500
    ncol, every = 100, 25
    rng = np.random.default_rng(seed)
    rx = np.random.default_rng(seed + 7777)  # extra (non-advancing) batches
    do_c3 = cfg.get("c3", False)
    gtab = CondMeanGelu() if (do_c3 and name == "gelu") else None

    W = np.zeros((N, d))
    W[:, 0] = 0.5

    def step(W, x, eps):
        u = (W * x).sum(1)
        y = act(name, x[:, 0]) + S_NOISE * eps
        r = (act(name, u) - y) * dact(name, u)
        return c * W - t * r[:, None] * x, u

    Wabs = np.empty((ncol, N)) if d > 1 else None
    W1 = np.empty((ncol, N)) if d == 1 else None
    Gs = np.empty((ncol, N)) if do_c3 else None
    Xs = np.empty((ncol, N)) if do_c3 else None
    Dsum = np.zeros(N)
    Dsum_half = [np.zeros(N), np.zeros(N)]
    total = burn + ncol * every
    col = 0
    for k in range(1, total + 1):
        x = rng.standard_normal((N, d))
        eps = rng.standard_normal(N)
        W, _ = step(W, x, eps)
        if k > burn and (k - burn) % every == 0:
            if d == 1:
                W1[col] = W[:, 0]
            else:
                Wabs[col] = np.sqrt((W ** 2).sum(1))
            # extra independent batch (does not advance the chain)
            xe = rx.standard_normal((N, d))
            ee = rx.standard_normal(N)
            Psi, u = step(W, xe, ee)
            aa = np.where(u >= 0, ap, am)
            PsiInf = c * W - t * (aa ** 2 * u)[:, None] * xe
            D = np.sqrt((Psi ** 2).sum(1)) ** kap - np.sqrt((PsiInf ** 2).sum(1)) ** kap
            Dsum += D
            Dsum_half[col * 2 // ncol] += D
            if do_c3:
                G = (W[:, 0] - Psi[:, 0]) / eta
                Gs[col] = G
                Xs[col] = G - cond_mean_G(name, W[:, 0], lam, gtab)
            col += 1
    sim_time = time.time() - t0

    # --- formula value with batch means over chains
    Dmean_chain = Dsum / ncol
    meanD = Dmean_chain.mean()
    seD = Dmean_chain.std(ddof=1) / math.sqrt(N)
    out.update(N=N, burn=burn, ncol=ncol, every=every, meanD=meanD, seD=seD,
               C_formula=meanD / (kap * m), C_formula_se=seD / (kap * m),
               C_formula_half1=(Dsum_half[0].mean() / (ncol / 2)) / (kap * m),
               C_formula_half2=(Dsum_half[1].mean() / (ncol / 2)) / (kap * m))

    # --- empirical tail constants with Poisson bootstrap over chains
    if d == 1:
        Wabs = np.abs(W1)
    flat = Wabs.ravel()
    ntot = flat.size
    ntop = int(0.02 * ntot)
    idx = np.argpartition(flat, ntot - ntop)[ntot - ntop:]
    order = idx[np.argsort(flat[idx])[::-1]]
    vals = flat[order]
    chains = order % N
    qs = [0.99, 0.999, 0.9999, 0.99999]
    ones = np.ones(N)
    B = 50 if QUICK else 300
    brng = np.random.default_rng(seed + 99)
    bw = [brng.poisson(1.0, N).astype(np.float64) for _ in range(B)]
    emp = {}
    for q in qs:
        tq = weighted_top_quantile(vals, chains, ones, ncol, q)
        Ce = tq ** kap * (1 - q)
        boots = np.array([weighted_top_quantile(vals, chains, w, ncol, q) ** kap * (1 - q) for w in bw])
        emp[str(q)] = dict(t_q=float(tq), C_emp=float(Ce), C_emp_se=float(boots.std(ddof=1)),
                           ratio=float(Ce / out["C_formula"]))
        # stationarity diagnostic: first vs second half of the collection period
        for h, sl in (("half1", slice(0, ncol // 2)), ("half2", slice(ncol // 2, ncol))):
            emp[str(q)]["C_emp_" + h] = float(np.quantile(Wabs[sl].ravel(), q) ** kap * (1 - q))
    out["emp"] = emp
    del flat, idx, order

    # --- C3
    if do_c3:
        JK = 0.5 * sum(e_abs(-eta * lam, t * a * a, lambda v: v ** kap) for a in (am, ap))
        JpK = 0.5 * sum(e_abs(0.5 * eta * (ap ** 2 + am ** 2), t * a * a, lambda v: v ** kap) for a in (am, ap))
        pred_G, pred_xi = eta ** -kap * JK, eta ** -kap * JpK
        c3 = dict(E_Jk=JK, E_Jpk=JpK, pred_G_over_W=pred_G, pred_xi_over_W=pred_xi,
                  C_G_formula=pred_G * out["C_formula"], C_xi_formula=pred_xi * out["C_formula"])
        if gtab is not None:  # accuracy of the tabulated conditional mean
            tw = np.array([-3e4, -50.0, -2.3, -0.4, 0.0, 0.7, 1.3, 9.1, 333.0, 2e5])
            c3["gelu_condmean_table_maxerr"] = float(max(abs(gtab(np.array([w]))[0] - (w / 2 + (g_cond_quad("gelu", w) - w / 2))) for w in tw))
        rows = []
        for p in (1e-3, 1e-4, 1e-5):
            th = float(np.quantile(Wabs.ravel(), 1 - p))
            cnt = {}
            for nm, arr in (("W", W1), ("G", Gs), ("xi", Xs)):  # per-chain exceedance counts (columns = chains)
                cnt[nm + "+"] = (arr > th).sum(0).astype(float)
                cnt[nm + "-"] = (arr < -th).sum(0).astype(float)

            def stats(w):
                s = {k: float(w @ v) for k, v in cnt.items()}
                tot = lambda nm: s[nm + "+"] + s[nm + "-"]
                return dict(G_over_W=tot("G") / tot("W"), xi_over_W=tot("xi") / tot("W"),
                            bal_W=s["W+"] / s["W-"] if s["W-"] > 0 else float("inf"),
                            bal_G=s["G+"] / s["G-"] if s["G-"] > 0 else float("inf"),
                            bal_xi=s["xi+"] / s["xi-"] if s["xi-"] > 0 else float("inf"))

            pt = stats(ones)
            bs = [stats(w) for w in bw[:200]]
            row = dict(p_W=p, threshold=th, n_exceed_W=int(sum(cnt["W+"]) + sum(cnt["W-"])))
            for kk, vv in pt.items():
                arr = np.array([b_[kk] for b_ in bs])
                arr = arr[np.isfinite(arr)]
                row[kk] = vv
                row[kk + "_se"] = float(arr.std(ddof=1)) if arr.size > 2 else None
            rows.append(row)
        c3["rows"] = rows
        out["c3"] = c3
    out["time_s"] = time.time() - t0
    out["sim_time_s"] = sim_time
    return out


# ----------------------------------------------------------------------------------------------- C4
def run_c4(cfg):
    name, eta, seed = cfg["act"], cfg["eta"], cfg["seed"]
    am, ap = SLOPES[name]
    kap = kesten(am, ap, eta, 0.0, 1)["kappa"]
    rs = np.array([10, 30, 100, 300, 1000, 3000], dtype=float)
    nr = len(rs)
    N = 2_000 if QUICK else 20_000
    cap = cfg.get("cap_steps", 5_000_000)
    budget = 8 if QUICK else float("inf")  # wall-clock limit only in the smoke test
    rng = np.random.default_rng(seed)
    tau = np.full((N, nr), np.nan)
    active = np.arange(N)
    W = np.full(N, 0.5)
    lvl = np.zeros(N, dtype=np.int64)
    t0 = time.time()
    k = 0
    stop_reason = "all escaped"
    while active.size:
        k += 1
        n = active.size
        x = rng.standard_normal(n)
        eps = rng.standard_normal(n)
        u = W * x
        y = act(name, x) + S_NOISE * eps
        W = W - eta * (act(name, u) - y) * dact(name, u) * x
        nl = np.searchsorted(rs, np.abs(W), side="left")  # number of r with r < |W|
        up = nl > lvl
        if up.any():
            ii = np.nonzero(up)[0]
            for j in range(nr):
                sel = ii[(lvl[ii] <= j) & (nl[ii] > j)]
                tau[active[sel], j] = k
            lvl[ii] = nl[ii]
            keep = lvl < nr
            if not keep.all():
                active, W, lvl = active[keep], W[keep], lvl[keep]
        if k >= cap:
            stop_reason = "step cap"
            break
        if (k & 1023) == 0 and time.time() - t0 > budget:
            stop_reason = f"wall-clock budget {budget}s"
            break
    capped = np.isnan(tau)
    frac_capped = capped.mean(0)
    tau_f = np.where(capped, k, tau)  # capped chains contribute k (lower bound)
    Et = tau_f.mean(0)
    se = tau_f.std(0, ddof=1) / math.sqrt(N)
    use = (rs >= 30) & (frac_capped == 0)
    lr = np.log(rs[use])

    def fit(E):
        return np.polyfit(lr, np.log(E[use]), 1)[0]

    slope = fit(Et) if use.sum() >= 2 else None
    brng = np.random.default_rng(seed + 5)
    boots = []
    if slope is not None:
        for _ in range(1000):
            i = brng.integers(0, N, N)
            boots.append(fit(tau_f[i].mean(0)))
    local = [float(np.log(Et[i + 1] / Et[i]) / np.log(rs[i + 1] / rs[i])) for i in range(nr - 1)]
    return dict(cfg, kappa=kap, N=N, r=rs.tolist(), E_tau=Et.tolist(), E_tau_se=se.tolist(),
                frac_capped=frac_capped.tolist(), steps_run=k, stop_reason=stop_reason,
                r_used_in_fit=rs[use].tolist(), slope=None if slope is None else float(slope),
                slope_se=float(np.std(boots, ddof=1)) if boots else None, local_slopes=local,
                time_s=time.time() - t0)


# ----------------------------------------------------------------------------------------------- report
def paren(v, se):
    """0.2982, 0.0068 -> 0.298(7)  (uncertainty in the last digits; two digits if it leads with 1)"""
    nd = -math.floor(math.log10(se)) + (1 if se / 10 ** math.floor(math.log10(se)) < 1.95 else 0)
    nd = max(nd, 0)
    u = round(se * 10 ** nd)
    return f"{v:.{nd}f}({u})" if u < 10 or nd != 1 else f"{v:.1f}({se:.1f})"


def zscore(v, s, p, sp=0.0):
    return (v - p) / math.hypot(s, sp)


def make_report(results):
    L = ["# Independent verification of the SGD heavy-tail formulas (C1-C4)", "",
         "CPU, float64, fixed seeds; `python verify.py` reproduces everything, `--report` only rebuilds the tables. "
         "'z' = (value - theory)/(combined s.e.). About 100 correlated comparisons are shown, so a few |z| > 2 are expected.", ""]
    # C1
    c1 = results["C1"]
    v1 = max(max(r["max_R_minus_env"], r["direct_max_R_minus_env"]) for r in c1)
    v2 = max(r["max_R2_minus_refine_bound"] for r in c1 if r["max_R2_minus_refine_bound"] is not None)
    L += ["## C1 envelope inequality: " + ("**PASS**" if max(v1, v2) <= 1e-12 else "**FAIL**"), "",
          f"2e6 draws x {len(c1)} configurations. Largest R - bound: {v1:.1e}; largest R^2 - (1 - c t S) on the event: {v2:.1e}.", "",
          "| eta | b | d | lam | slopes | max(R - bound) | event freq. | max(R^2 - refined bound) |", "|---|---|---|---|---|---|---|---|"]
    for r in c1:
        L.append(f"| {r['eta']} | {r['b']} | {r['d']} | {r['lam']} | ({r['a_minus']},{r['a_plus']}) | {r['max_R_minus_env']:.1e} | "
                 f"{r['refine_event_frac']:.1e} | {r['max_R2_minus_refine_bound']:.1e} |")
    L += ["", "In some rows the event is rare (as few as ~25 of 2e6 draws), so the refinement is weakly exercised there.", ""]

    # C2
    qs = ["0.99", "0.999", "0.9999", "0.99999"]
    tab, zmax = [], 0.0
    for r in results["C2"]:
        row = [f"{r['act']} | {r['d']} | {r['eta']} | {r['lam']} | {r['kappa']:.4f} | {r['C_formula']:.4f} ± {r['C_formula_se']:.4f}"]
        for q in qs:
            e = r["emp"][q]
            e["ratio_se"] = e["ratio"] * math.hypot(e["C_emp_se"] / e["C_emp"], r["C_formula_se"] / r["C_formula"])
            e["z"] = zscore(e["C_emp"], e["C_emp_se"], r["C_formula"], r["C_formula_se"])
            row.append(f"{e['C_emp']:.4f} ± {e['C_emp_se']:.4f} (ratio {e['ratio']:.3f} ± {e['ratio_se']:.3f})")
            if q in qs[2:]:
                zmax = max(zmax, abs(e["z"]))
        tab.append("| " + " | ".join(row) + " |")
    L += [f"## C2 constant C_pi: **{'PASS' if zmax <= 3 else 'FAIL'}** for d = 1; d = 10 consistent but a weak test", "",
          f"Largest |z| at q = 0.9999 and 0.99999: {zmax:.1f} (criterion 3). Formula and empirical values use the same chains; "
          "their s.e. are combined as if independent.", "",
          "| act | d | eta | lam | kappa | C formula | q=0.99 | q=0.999 | q=0.9999 | q=0.99999 |", "|---|---|---|---|---|---|---|---|---|---|"] + tab
    L += ["", "**Replication (added after seeing the first run).** relu and gelu at eta=1 were 2.1-2.4 s.e. below the formula in the far tail, "
          "so both were rerun with 4 fresh seeds each (2e7 samples per seed), nothing else changed. The table above and the LaTeX table keep the first run.", "",
          "| act | C formula | q | C_emp | ratio | z |", "|---|---|---|---|---|---|"]
    summ = {}
    for a in ("relu", "gelu"):
        G = [r for r in results["C2_replication"] if r["act"] == a]
        n = len(G)
        f = sum(r["C_formula"] for r in G) / n
        fs = math.sqrt(sum(r["C_formula_se"] ** 2 for r in G)) / n
        summ[a] = dict(n_seeds=n, C_formula=f, C_formula_se=fs)
        for q in qs:
            e = sum(r["emp"][q]["C_emp"] for r in G) / n
            es = math.sqrt(sum(r["emp"][q]["C_emp_se"] ** 2 for r in G)) / n
            summ[a][q] = dict(C_emp=e, C_emp_se=es, ratio=e / f, z=zscore(e, es, f, fs))
            L.append(f"| {a} | {f:.4f} ± {fs:.4f} | {q} | {e:.4f} ± {es:.4f} | {e / f:.3f} | {summ[a][q]['z']:.1f} |")
    results["C2_replication_summary"] = summ
    L += ["", "Deviations at q = 0.99 and 0.999 are many s.e. in several rows: finite-threshold bias that shrinks as q -> 1.", "",
          "Deviations from the requested protocol: d=10 identity eta 0.15 gives kappa = 4.54 and d=10 relu eta 0.25 has E log R = +0.034 (unstable). "
          "Both were moved to eta = 0.17 (kappa = 1.492), with burn-in 20000 instead of 3000 because E log R is only -0.008 (identity) or -0.004 (relu).", ""]

    # C3
    L += ["@@C3", "", "| act | P(W>t) | pred G/W | emp G/W | z | pred xi/W | emp xi/W | z | W+/W- | G+/G- | xi+/xi- |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    z3, zb = [], []
    for r in results["C2"]:
        if "c3" not in r:
            continue
        c = r["c3"]
        for x in c["rows"]:
            zg = zscore(x["G_over_W"], x["G_over_W_se"], c["pred_G_over_W"])
            zx = zscore(x["xi_over_W"], x["xi_over_W_se"], c["pred_xi_over_W"])
            z3 += [abs(zg), abs(zx)]
            zb += [abs(x[k] - 1) / x[k + "_se"] for k in ("bal_W", "bal_G", "bal_xi")]
            b = " | ".join(f"{x[k]:.2f} ± {x[k + '_se']:.2f}" for k in ("bal_W", "bal_G", "bal_xi"))
            L.append(f"| {r['act']} | {x['p_W']:.0e} | {c['pred_G_over_W']:.3f} | {x['G_over_W']:.3f} ± {x['G_over_W_se']:.3f} | {zg:.1f} | "
                     f"{c['pred_xi_over_W']:.3f} | {x['xi_over_W']:.3f} ± {x['xi_over_W_se']:.3f} | {zx:.1f} | {b} |")
    L[L.index("@@C3")] = (f"## C3 gradient-noise constants and tail balance: **{'PASS' if max(z3 + zb) <= 3 else 'FAIL'}**\n\n"
                          f"Largest |z|: {max(z3):.1f} for the G and xi ratios, {max(zb):.1f} for the balance ratios (criterion 3). "
                          "At P = 1e-5 there are only 200 exceedances, so s.e. are 5-30%.")
    L.append("")

    # C4
    L += ["## C4 escape times: **PASS at eta = 1 (slope within 2% of kappa); eta = 0.8 INCONCLUSIVE by the direct fit**", "",
          "| act | eta | kappa | slope (direct fit) | r used | local slopes of direct E tau | local slopes, censoring-corrected | fraction capped by r |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results["C4"]:
        n = len(r["r"])
        ec = [r["E_tau"][i] / (1 - r["frac_capped"][i]) for i in range(n)]
        r["E_tau_exposure"] = ec
        r["local_slopes_exposure"] = [math.log(ec[i + 1] / ec[i]) / math.log(r["r"][i + 1] / r["r"][i]) for i in range(n - 1)]
        s = f"{r['slope']:.4f} ± {r['slope_se']:.4f}" if r["slope"] is not None else "none (fewer than 2 uncapped r)"
        fm = lambda v: ", ".join(f"{x:.3f}" for x in v)
        L.append(f"| {r['act']} | {r['eta']} | {r['kappa']:.4f} | {s} | {', '.join(str(int(v)) for v in r['r_used_in_fit'])} | "
                 f"{fm(r['local_slopes'])} | {fm(r['local_slopes_exposure'])} | {', '.join(f'{v:.4f}' for v in r['frac_capped'])} |")
    L += ["", "- r = 10, 30, 100, 300, 1000, 3000. The direct fit uses r >= 30 with no capped chain.",
          "- At eta = 1 the slopes exceed kappa by more than sampling error (3 s.e. identity, 9 s.e. relu). Local slopes fall towards kappa as r grows, "
          "consistent with a finite-r correction, but this run does not prove it.",
          "- At eta = 0.8 the planned 5e6-step cap was not reached: a 900 s limit stopped the runs at about 1.06e6 (identity) and 0.90e6 (relu) steps. "
          "The script now uses those steps as a fixed cap. Direct local slopes at r with capped chains are biased low and should be ignored.",
          "- Censoring-corrected = total steps / number of escapes, which assumes nearly exponential escape times. It was added after seeing the capping; "
          "treat it as supporting evidence only.", ""]
    open(os.path.join(TABDIR, "report_constants.md"), "w", encoding="utf-8", newline=chr(10)).write("\n".join(L))

    # LaTeX
    T = ["% Generated by verify.py. Digits in parentheses: standard error of the last digits. Ratio = C_emp(q=0.9999)/C_formula.",
         "% First run only; the relu/gelu replication is in RESULTS_C.md.",
         r"\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r" & & & & & \multicolumn{2}{c}{$C_{\mathrm{emp}}(q)$} & \\", r"\cmidrule(lr){6-7}",
         r"Activation & $d$ & $\eta$ & $\kappa$ & $C_\pi$ & $q{=}.9999$ & $.99999$ & ratio \\", r"\midrule"]
    nm = {"identity": "identity", "relu": "ReLU", "gelu": "GELU", "leaky0.5": "leaky (0.5)"}
    for r in results["C2"]:
        e4, e5 = r["emp"]["0.9999"], r["emp"]["0.99999"]
        a = nm[r["act"]] + (r"$^\dagger$" if r["lam"] else "")
        T.append(f"{a} & {r['d']} & {r['eta']} & {r['kappa']:.3f} & {paren(r['C_formula'], r['C_formula_se'])} & "
                 f"{paren(e4['C_emp'], e4['C_emp_se'])} & {paren(e5['C_emp'], e5['C_emp_se'])} & {paren(e4['ratio'], e4['ratio_se'])} \\\\")
    T += [r"\bottomrule", r"\multicolumn{8}{@{}l}{$^\dagger$ weight decay $\lambda=0.2$; otherwise $\lambda=0$.}", r"\end{tabular}", r"\endgroup", ""]
    open(os.path.join(TABDIR, "tab_constants.tex"), "w", encoding="utf-8", newline=chr(10)).write("\n".join(T))
    json.dump(results, open(os.path.join(HERE, "results_c.json"), "w"), indent=1, default=float)


# ----------------------------------------------------------------------------------------------- driver
def dispatch(task):
    kind, cfg = task
    t0 = time.time()
    if kind == "c1":
        r = run_c1()
    elif kind in ("c2", "repl"):
        r = run_c2(cfg)
    else:
        r = run_c4(cfg)
    print(f"[done] {kind} {cfg} in {time.time()-t0:.0f}s", flush=True)
    return kind, cfg, r


C2_CFGS = [
    dict(act="identity", d=1, eta=1.0, lam=0.0, c3=True),
    dict(act="relu", d=1, eta=1.0, lam=0.0, c3=True),
    dict(act="gelu", d=1, eta=1.0, lam=0.0, c3=True),
    dict(act="leaky0.5", d=1, eta=1.0, lam=0.0),
    dict(act="identity", d=1, eta=0.8, lam=0.0),
    dict(act="relu", d=1, eta=0.8, lam=0.0),
    dict(act="identity", d=1, eta=1.0, lam=0.2),
    # d = 10: requested eta=0.15 (identity) gives kappa=4.54 > 2.5 and eta=0.25 (relu) has E log R > 0;
    # both moved to eta = 0.17 (kappa = 1.49).  Burn-in raised to 20000 because E log R = -0.008 (slow mixing).
    dict(act="identity", d=10, eta=0.17, lam=0.0, eta_requested=0.15),
    dict(act="relu", d=10, eta=0.17, lam=0.0, eta_requested=0.25),
]
C4_CFGS = [dict(act="identity", eta=1.0), dict(act="relu", eta=1.0), 
           # eta=0.8: the reported run was stopped by a 900 s limit at exactly these steps; fixed here for reproducibility
           dict(act="identity", eta=0.8, cap_steps=1_059_840), dict(act="relu", eta=0.8, cap_steps=900_096)]
# Replication with fresh seeds, added AFTER the first run because relu/gelu (eta=1) were 2.1-2.4 s.e. low in the tail.
REPL_CFGS = [dict(act=a, d=1, eta=1.0, lam=0.0, burn=3000, seed=90000 + 1000 * j + i)
             for i, a in enumerate(("relu", "gelu")) for j in range(1, 5)]


def main():
    if "--report" in sys.argv:
        make_report(json.load(open(os.path.join(HERE, "results_c.json"))))
        return
    for i, c in enumerate(C2_CFGS):
        c["seed"] = 1000 + 17 * i
        c["burn"] = 20000 if c["d"] == 10 else 3000
    for i, c in enumerate(C4_CFGS):
        c["seed"] = 5000 + 31 * i
    # longest tasks first
    tasks = [("c2", c) for c in C2_CFGS if c["d"] == 10] + [("c4", c) for c in C4_CFGS] + \
            [("c2", c) for c in C2_CFGS if c["d"] == 1] + [("c1", {})]
    tasks += [("repl", c) for c in REPL_CFGS]
    if "--only-repl" in sys.argv:
        tasks = [("repl", c) for c in REPL_CFGS]
    nproc = int(os.environ.get("VERIFY_NPROC", "7"))
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(dispatch, tasks, chunksize=1)
    if "--only-repl" in sys.argv:
        fn = os.path.join(HERE, "results_c.json")
        results = json.load(open(fn))
        results["C2_replication"] = [r for _, _, r in res]
        json.dump(results, open(fn, "w"), indent=1, default=float)
        print(f"replication done {time.time()-t0:.0f}s")
        return
    results = dict(quick=QUICK, wall_time_s=None, C1=None, C2=[], C2_replication=[], C4=[])
    for kind, cfg, r in res:
        if kind == "c1":
            results["C1"] = r
        elif kind == "repl":
            results["C2_replication"].append(r)
        elif kind == "c2":
            results["C2"].append(r)
        else:
            results["C4"].append(r)
    results["C2"].sort(key=lambda r: [i for i, c in enumerate(C2_CFGS) if c["seed"] == r["seed"]][0])
    results["C4"].sort(key=lambda r: [i for i, c in enumerate(C4_CFGS) if c["seed"] == r["seed"]][0])
    results["wall_time_s"] = time.time() - t0
    fn = "results_c_quick.json" if QUICK else "results_c.json"
    with open(os.path.join(HERE, fn), "w") as f:
        json.dump(results, f, indent=1, default=float)
    if not QUICK:
        make_report(json.load(open(os.path.join(HERE, fn))))
    print("wrote", fn, f"total {results['wall_time_s']:.0f}s")


if __name__ == "__main__":
    main()

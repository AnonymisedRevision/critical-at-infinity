"""Population dynamics for the moment growth rate Lambda(s) of a homogeneous recession map (Algorithm of the paper).

For given s: N directions u_j on the unit sphere; n steps:  v_j = Psi(u_j) with a fresh batch per j;
Z_k = mean_j |v_j|^s;  u_j = v_j/|v_j|;  systematic resampling with probabilities prop. to |v_j|^s.
log Lambda(s) ~ average of log Z_k after burn-in;  kappa = positive root of log Lambda (convex, 0 at s = 0).

Implementation: K "lanes" (different s, step size or slopes) x R independent replicates x N particles are evolved in
parallel. Lanes share the random inputs (common random numbers: smooth in s and eta), replicates do not. The root is
found separately in every replicate from a quadratic interpolation of log Lambda on a narrow grid around it, and the
quoted standard error is the standard error over replicates. No labels, no activation, no training enter.
"""
import math

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------------------ recession maps
class Unit:
    """Psi(w) = c w - (eta/b) sum_i g(w.x_i) x_i,  g(z) = ap^2 z (z>=0), am^2 z (z<0), inputs from bdata."""

    def __init__(self, data, b=1, lam=0.0):
        self.d, self.b, self.lam = data["d"], b, lam
        self.dim = self.d
        self.mu = torch.tensor(data["mu"], device=DEV)
        self.sd = torch.tensor(data["sd"], device=DEV)
        self.lap, self.n = data["lap"], data["n"]

    def draw_x(self, R, N, gen):
        sh = (R, N, self.d)
        if self.lap:
            u = torch.rand(sh, device=DEV, generator=gen) * 2 - 1
            xi = -torch.sign(u) * torch.log1p(-u.abs().clamp(max=1 - 6e-8)) / math.sqrt(2.0)
        else:
            xi = torch.randn(sh, device=DEV, generator=gen)
        if self.n == 1:
            return self.mu[0] + self.sd[0] * xi
        i = torch.randint(self.n, (R, N), device=DEV, generator=gen)
        return self.mu[i] + self.sd[i] * xi

    def step(self, U, L, gen):
        K, R, N, _ = U.shape
        c = (1 - L["eta"] * self.lam)[:, None, None, None]
        V = U * c
        a = (L["eta"] / self.b)[:, None, None]
        a2p, a2m = (L["ap"] ** 2)[:, None, None], (L["am"] ** 2)[:, None, None]
        for _ in range(self.b):
            x = self.draw_x(R, N, gen)
            z = torch.einsum("krnd,rnd->krn", U, x)
            g = torch.where(z >= 0, a2p * z, a2m * z) * a
            V = V - g[..., None] * x
        return V


class TwoLayer:
    """Recession map of f(x) = sum_j v_j s(w_j.x) with fixed v_j = +-1/sqrt(m) and zero labels, on R^{m d}."""

    def __init__(self, data, m=8, b=1, lam=0.0):
        self.u = Unit(data, b, lam)
        self.m, self.d, self.b, self.lam = m, data["d"], b, lam
        self.dim = m * self.d
        self.v = torch.tensor([(1.0 if j % 2 == 0 else -1.0) / math.sqrt(m) for j in range(m)], device=DEV)

    def step(self, U, L, gen):
        K, R, N, _ = U.shape
        W = U.view(K, R, N, self.m, self.d)
        V = W * (1 - L["eta"] * self.lam)[:, None, None, None, None]
        a = (L["eta"] / self.b)[:, None, None, None]
        ap, am = L["ap"][:, None, None, None], L["am"][:, None, None, None]
        for _ in range(self.b):
            x = self.u.draw_x(R, N, gen)
            z = torch.einsum("krnmd,rnd->krnm", W, x)
            sl = torch.where(z >= 0, ap, am)
            f = (sl * z * self.v).sum(-1, keepdim=True)
            V = V - (a * f * self.v * sl)[..., None] * x[None, :, :, None, :]
        return V.reshape(K, R, N, self.dim)


# ------------------------------------------------------------------------------------------------ population dynamics
def _lanes(s, eta, am, ap):
    s, eta, am, ap = np.broadcast_arrays(*[np.atleast_1d(np.asarray(q, dtype=np.float64)) for q in (s, eta, am, ap)])
    return {k: torch.tensor(v.copy(), device=DEV, dtype=torch.float32) for k, v in
            dict(s=s, eta=eta, am=am, ap=ap).items()}


def log_lambda(model, s, eta, am, ap, N=2 ** 14, R=8, n=1000, burn=200, seed=0, lyap=False):
    """Returns array (K, R) of time-averaged log Z (and the two half-averages), K = number of lanes."""
    L = _lanes(s, eta, am, ap)
    K = len(L["s"])
    gen = torch.Generator(device=DEV).manual_seed(int(seed))
    U = torch.randn((1, R, N, model.dim), device=DEV, generator=gen)
    U = (U / U.norm(dim=-1, keepdim=True)).expand(K, R, N, model.dim).contiguous()
    sl = L["s"][:, None, None]
    grid = torch.arange(N, device=DEV, dtype=torch.float64)
    acc = torch.zeros((2, K, R), device=DEV, dtype=torch.float64)
    half = burn + (n - burn) // 2
    for k in range(n):
        V = model.step(U, L, gen)
        r = V.norm(dim=-1).clamp_min(1e-12)
        lr = torch.log(r)
        w = torch.exp(sl * lr).double()
        Z = w.mean(-1)
        if k >= burn:
            acc[0 if k < half else 1] += lr.double().mean(-1) if lyap else torch.log(Z)
        # d = 1: c - eta z^2 can be exactly 0 in float32; a direction must never become the zero vector
        U = torch.where(V < 0, -1.0, 1.0) if model.dim == 1 else V / r[..., None]
        if lyap:
            continue                       # s = 0: no reweighting, the average of log|v| is the Lyapunov exponent
        cum = torch.cumsum(w, -1)
        pos = (grid + torch.rand((K, R, 1), device=DEV, generator=gen, dtype=torch.float64)) / N * cum[..., -1:]
        idx = torch.searchsorted(cum, pos).clamp_max_(N - 1)
        U = torch.gather(U, 2, idx[..., None].expand(-1, -1, -1, model.dim))
    n0, n1 = half - burn, n - half
    a0, a1 = (acc[0] / n0).cpu().numpy(), (acc[1] / n1).cpu().numpy()
    return (a0 * n0 + a1 * n1) / (n0 + n1), a0, a1


def lyapunov(model, eta, am, ap, N=2 ** 14, R=8, n=3000, burn=1000, seed=0):
    a, _, _ = log_lambda(model, 0.0, eta, am, ap, N=N, R=R, n=n, burn=burn, seed=seed, lyap=True)
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(R))


def _root_quad(x, y):
    """root of a quadratic through (x, y) (least squares), the one closest to the sign change of y; nan if none."""
    c = np.polyfit(x, y, min(2, len(x) - 1))
    r = np.roots(c)
    r = r[np.abs(r.imag) < 1e-9].real
    if len(r) == 0:
        return float("nan")
    j = int(np.argmin(np.abs(y)))
    return float(r[np.argmin(np.abs(r - x[j]))])


def kappa(model, eta, am=0.0, ap=1.0, N=2 ** 15, R=8, n=2000, burn=500, seed=0, guess=None, verbose=False):
    """Kesten index for the given recession map. Returns dict(kappa, se, stable, ...)."""
    ly, lse = lyapunov(model, eta, am, ap, seed=seed + 1)
    out = dict(lyap=ly, lyap_se=lse, eta=float(eta), am=am, ap=ap)
    if guess is None:
        g = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0])
        a, _, _ = log_lambda(model, g, eta, am, ap, N=2 ** 13, R=4, n=800, burn=300, seed=seed + 2)
        m = a.mean(1)
        if (m > 0).all():
            out.update(stable=False, kappa=float("nan"), se=float("nan"), coarse=dict(s=g, logL=m))
            return out
        if (m < 0).all():
            out.update(stable=True, kappa=float("inf"), se=float("nan"), coarse=dict(s=g, logL=m))
            return out
        j = int(np.nonzero(m < 0)[0].max())          # last negative grid point (convexity: one sign change)
        guess = g[j] + (g[j + 1] - g[j]) * (-m[j]) / (m[j + 1] - m[j])
    for it in range(6):
        g = guess * np.array([0.9, 0.95, 1.0, 1.05, 1.1])
        a, a0, a1 = log_lambda(model, g, eta, am, ap, N=N, R=R, n=n, burn=burn, seed=seed + 10 + it)
        ks = np.array([_root_quad(g, a[:, r]) for r in range(R)])
        k = float(np.mean(ks))
        if verbose:
            print(f"    it{it}: guess={guess:.4f} -> {k:.4f} +- {np.std(ks, ddof=1) / math.sqrt(R):.4f}", flush=True)
        if math.isfinite(k) and g[0] <= k <= g[-1]:
            break
        guess = float(np.clip(k, guess * 0.6, guess * 1.6)) if math.isfinite(k) else guess * 1.2
    h0 = _root_quad(g, a0.mean(1))
    h1 = _root_quad(g, a1.mean(1))
    slope = float(np.polyval(np.polyder(np.polyfit(g, a.mean(1), 2)), k))
    out.update(stable=bool(ly < 0), kappa=k, se=float(np.std(ks, ddof=1) / math.sqrt(R)), reps=ks, half=[h0, h1],
               slope=slope, N=N, R=R, n=n, burn=burn, seed=seed)
    return out


def eta_for(model, target, am=0.0, ap=1.0, lo=0.02, hi=8.0, N=2 ** 14, R=8, n=1500, burn=400, seed=0, verbose=False):
    """Step size with kappa(eta) = target, i.e. root in eta of log Lambda_eta(target) = 0 (increasing in eta there)."""
    g = np.geomspace(lo, hi, 13)
    a, _, _ = log_lambda(model, target, g, am, ap, N=2 ** 13, R=4, n=800, burn=300, seed=seed)
    m = a.mean(1)
    j = int(np.nonzero(m < 0)[0].max())
    guess = math.exp(np.interp(0.0, [m[j], m[j + 1]], np.log([g[j], g[j + 1]])))
    for it in range(6):
        g = guess * np.array([0.92, 0.96, 1.0, 1.04, 1.08])
        a, _, _ = log_lambda(model, target, g, am, ap, N=N, R=R, n=n, burn=burn, seed=seed + 1 + it)
        k = _root_quad(g, a.mean(1))
        if verbose:
            print(f"    eta it{it}: {guess:.4f} -> {k:.4f}", flush=True)
        if math.isfinite(k) and g[0] <= k <= g[-1]:
            return float(k)
        guess = float(np.clip(k, guess * 0.6, guess * 1.6)) if math.isfinite(k) else guess * 1.1
    return float(k)

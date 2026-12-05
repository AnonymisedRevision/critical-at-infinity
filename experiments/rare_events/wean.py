"""Analysis of weighted-ensemble results: survival, local slope, plateau, crossover (t_x, P_x), comparison with direct runs."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import wesim as w
import westat as ws
import wecheck as wc

from tailindex import kesten as ks
import tailest as te

E = ws.E
LOGE = ws.LOGE
HW = 10          # half window of the local slope in fine bins (0.25 decade)


def kappa_th(act, d, b, eta):
    am = float(act.replace("leaky", "")) if act.startswith("leaky") else 0.0
    return ks.kesten_index(am, 1.0, eta, 0.0, b, d)["kappa"]


def gather(name, seeds):
    """per-replicate survival (Rt, NE) pooled over seeds and the two time halves: Sh (Rt, 2, NE); recs."""
    Ss, recs = [], []
    for s in seeds:
        try:
            rec = wc.load(name, s)
        except FileNotFoundError:
            continue
        Sr, _ = wc.surv_reps(rec)       # (R, 2, NE)
        Ss.append(Sr)
        recs.append(rec)
    if not Ss:
        return None, []
    return np.concatenate(Ss, 0), recs


def tcap_of(recs):
    return float(min(math.exp(r['edges'][-1]) for r in recs))


def local_analysis(Sh, kap, rse_max=0.15, tol=0.10, hw=HW, tcap=None, shape_only=False):
    """Sh (Rt, 2, NE). Returns dict with t, S, rse, slope, slope_se (replicate jackknife), valid mask, plateau results."""
    Sr = Sh.mean(1)
    m, rse = ws.pooled(Sr)
    k, kse, _ = ws.slope_jack(Sr, hw)
    ok = np.isfinite(k) & (m > 0) & (rse < rse_max)
    if shape_only:
        # level of S not converged (replicate scatter of S itself is large) but the SHAPE is reproducible: accept an edge if the
        # replicate-jackknife error of the local slope is small (< 5% of kappa)
        ok = np.isfinite(k) & (m > 0) & np.isfinite(kse) & (kse < 0.05 * kap)
    if tcap is not None:
        ok &= E <= tcap          # beyond the last WE bin edge the ensemble is not resampled any more
    # stationarity: halves
    m1, m2 = Sh[:, 0].mean(0), Sh[:, 1].mean(0)
    R = Sh.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        se1 = Sh[:, 0].std(0, ddof=1) / math.sqrt(R); se2 = Sh[:, 1].std(0, ddof=1) / math.sqrt(R)
        zhalf = (m1 - m2) / np.sqrt(se1 ** 2 + se2 ** 2)
        rhalf = m1 / m2
    out = dict(t=E, S=m, rse=rse, k=k, kse=kse, ok=ok, zhalf=zhalf, rhalf=rhalf, shape_only=shape_only)
    # reliable radius range
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        out.update(tx=None); return out
    jmax = idx[-1]
    # smallest jx with |k - kap| <= tol*kap for all reliable j in [jx, jmax]   (and at least 1 decade)
    good = ok & (np.abs(k - kap) <= tol * kap)
    jx = None
    for j in range(jmax, -1, -1):
        if ok[j] and not good[j]:
            break
        if ok[j]:
            jx = j
    if jx is not None and (LOGE[jmax] - LOGE[jx]) < math.log(10.0):
        jx = None
    out.update(jmax=int(jmax), tmax=float(E[jmax]), jx=jx)
    if jx is not None:
        out.update(tx=float(E[jx]), Px=float(m[jx]))
        # plateau slope (fixed definition, chosen before looking at agreement): OLS of log S on log t over the top two decades of the
        # reliable range, [max(tx, tmax/100), tmax]; the one over the whole [tx, tmax] is kept as plateau_full (contaminated by the approach)
        jp = max(jx, int(np.argmin(np.abs(LOGE - (LOGE[jmax] - 2 * math.log(10.0))))))
        def mk(j0):
            def fit(S):
                x = LOGE[j0:jmax + 1]; y = np.log(S[j0:jmax + 1])
                return -np.polyfit(x, y, 1)[0]
            full = fit(Sr.mean(0))
            loo = np.array([fit((Sr.sum(0) - Sr[r]) / (R - 1)) for r in range(R)])
            return float(full), math.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())
        pl, ple = mk(jp); plf, plfe = mk(jx)
        out.update(plateau=pl, plateau_se=ple, plateau_range=[float(E[jp]), float(E[jmax])], plateau_full=plf, plateau_full_se=plfe, jp=jp)
    else:
        out.update(tx=None)
        # report slope over the last decade of the reliable range
        j0 = int(np.argmin(np.abs(LOGE - (LOGE[jmax] - math.log(10.0)))))
        def fit(S):
            x = LOGE[j0:jmax + 1]; y = np.log(S[j0:jmax + 1])
            return -np.polyfit(x, y, 1)[0]
        full = fit(Sr.mean(0))
        loo = np.array([fit((Sr.sum(0) - Sr[r]) / (R - 1)) for r in range(R)])
        se = math.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())
        out.update(last_decade_slope=float(full), last_decade_slope_se=float(se), last_decade_range=[float(E[j0]), float(E[jmax])])
    return out


def direct_surv(path):
    d = json.loads(open(path, encoding="utf-8").read())
    h = te.untrim_hist(d["hist"])
    tot = h.sum((0, 1)) if h.ndim == 3 else h.sum(0)
    S, tail, n = te.surv(tot)
    return S, tail, n, d

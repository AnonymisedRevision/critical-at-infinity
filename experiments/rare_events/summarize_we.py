"""Summary of all weighted-ensemble production runs (every run is listed, converged or not) -> results/we_summary.md / .json"""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import wean as wa, westat as ws, wesim as w
import run_we_all as rw

SEEDS = (1, 2)
CHECK_T = [3, 10, 30, 100, 1e3, 1e4, 1e5, 1e6]
rows = []


def plateau_range(Sr, jx, jmax):
    R = Sr.shape[0]
    def fit(S): return -np.polyfit(ws.LOGE[jx:jmax + 1], np.log(S[jx:jmax + 1]), 1)[0]
    full = fit(Sr.mean(0)); loo = np.array([fit((Sr.sum(0) - Sr[r]) / (R - 1)) for r in range(R)])
    return full, math.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())


def summarize(name):
    c = rw.CASES[name]["chain"]
    kap = wa.kappa_th(c["act"], c["d"], c["b"], c["eta"])
    Sh, recs = wa.gather(name, SEEDS)
    if not recs:
        return None
    tcap = wa.tcap_of(recs)
    la = wa.local_analysis(Sh, kap, tcap=tcap)
    shape_only = False
    if la.get("tx") is None and la.get("tmax", 0) < 20:        # level of S not converged beyond the barrier: use the (reproducible) shape only
        la = wa.local_analysis(Sh, kap, tcap=tcap, shape_only=True); shape_only = True
    row = dict(name=name, act=c["act"], d=c["d"], b=c["b"], eta=c["eta"], kappa=kap, seeds=[r["seed"] for r in recs],
               nrep=int(Sh.shape[0]), chain_steps=float(sum(r["chain_steps"] for r in recs)), tmax=la["tmax"],
               complete=all(r["complete"] for r in recs), shape_only=shape_only, wall=float(sum(r["wall"] for r in recs)))
    row["slopes"] = {f"{t:g}": [float(la["k"][ws.at(t)]), float(la["kse"][ws.at(t)])] if la["ok"][ws.at(t)] else None for t in CHECK_T}
    row["S_at"] = {f"{t:g}": float(la["S"][ws.at(t)]) if la["ok"][ws.at(t)] else None for t in CHECK_T}
    row["kmax_slope"] = float(np.nanmax(la["k"][la["ok"]]))
    row["tx"] = la.get("tx"); row["Px"] = la.get("Px")
    if la.get("tx") is not None:
        jx = ws.at(la["tx"]); jm = la["jmax"]; jp = la["jp"]
        row["plateau"], row["plateau_se"] = la["plateau"], la["plateau_se"]
        row["plateau_range"] = la["plateau_range"]; row["plateau_full"] = la["plateau_full"]
        per_seed = []
        for r in recs:
            Sr_s, _ = wa.wc.surv_reps(r)
            per_seed.append(plateau_range(Sr_s.mean(1), jp, jm)[0])
        row["plateau_by_seed"] = per_seed
        sel = np.arange(jx, jm + 1)
        row["half_ratio_max_dev"] = float(np.nanmax(np.abs(la["rhalf"][sel] - 1)))
        row["half_z_max"] = float(np.nanmax(np.abs(la["zhalf"][sel])))
    else:
        row["last_decade_slope"] = la.get("last_decade_slope"); row["last_decade_slope_se"] = la.get("last_decade_slope_se")
        row["last_decade_range"] = la.get("last_decade_range")
        sel = np.nonzero(la["ok"])[0]
        row["half_ratio_max_dev"] = float(np.nanmax(np.abs(la["rhalf"][sel] - 1)))
        row["half_z_max"] = float(np.nanmax(np.abs(la["zhalf"][sel])))
    # level reproducibility of S at t = 10, 1e3 (replicate rse)
    Sr_ = Sh.mean(1); _, rse_ = ws.pooled(Sr_)
    row["rse_level"] = {f"{t:g}": float(rse_[ws.at(t)]) for t in (10, 1e3, 1e5)}
    return row


for name in rw.CASES:
    if name.startswith(("exact", "identity")) or "_d1_" in name:
        continue
    r = summarize(name)
    if r:
        rows.append(r)

L = ["# Weighted-ensemble production runs (teacher on), all runs", "",
     "slope = local slope -dlog S/dlog t (OLS over +-0.25 decade), replicate-jackknife se. tx = smallest t such that the slope stays within 10% of kappa "
     "up to the largest reliable t (rse<15%, t<=last WE bin edge) and the range is >= 1 decade; Px = S(tx); plateau = OLS slope over [max(tx,tmax/100), tmax] +- jackknife se "
     "(2 seeds x 8 replicates); by-seed = same range, one seed. half = max |S_first_half/S_second_half - 1| over the plateau range.", "",
     "| case | kappa | reps | chain-steps | tmax | slope@3 | @10 | @30 | @100 | @1e3 | @1e4 | @1e5 | @1e6 | max slope | tx | Px | plateau +- se | by seed | half dev |",
     "|" + "---|" * 19]
def f(x): return "--" if x is None else f"{x[0]:.2f}"
for r in rows:
    pl = f"{r['plateau']:.4f} +- {r['plateau_se']:.4f} (range {r['plateau_range'][0]:.2g}-{r['plateau_range'][1]:.2g}; over [tx,tmax]: {r['plateau_full']:.3f})" if r.get("tx") else f"NOT REACHED (last decade {r['last_decade_range'][0]:.3g}-{r['last_decade_range'][1]:.3g}: {r['last_decade_slope']:.2f} +- {r['last_decade_slope_se']:.2f})"
    bs = ", ".join(f"{x:.4f}" for x in r.get("plateau_by_seed", [])) or "--"
    if r.get("shape_only"):
        pl = "SHAPE ONLY (level of S not converged, rse(S) at t=10/1e3/1e5 = %.2f/%.2f/%.2f): " % tuple(r["rse_level"].values()) + pl
    L.append(f"| {r['name']} | {r['kappa']:.4f} | {r['nrep']} | {r['chain_steps']:.2e} | {r['tmax']:.2g} | " +
             " | ".join(f(r["slopes"][f"{t:g}"]) for t in CHECK_T) +
             f" | {r['kmax_slope']:.2f} | {('%.3g' % r['tx']) if r.get('tx') else '--'} | {('%.2e' % r['Px']) if r.get('Px') else '--'} | {pl} | {bs} | {r['half_ratio_max_dev']:.3f} |")
(w.HERE / "results" / "we_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline=chr(10))
(w.HERE / "results" / "we_summary.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8", newline=chr(10))
print("\n".join(L))

"""Figure figs/fig_w_deep.pdf/png and table tab_w_deep.tex (+ results/noise_summary.md) from results/we, results/noise and gaussian/results/E1."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import wean as wa, westat as ws, wesim as w, wecheck as wc
import run_we_all as rw
import style
from style import COL, LS, LAB
import tailest as te
import matplotlib.pyplot as plt

import repo_paths as _rp
FIGS = _rp.figs(w.SRC)
D = w.EXP / "results" / "E1"
EB = json.loads((D / "etas_B.json").read_text())
ACT4 = ["relu", "gelu", "silu", "softplus"]
ACTS = ACT4 + ["leaky0.5"]
KT = {"k1.2": 1.2, "k2.0": 2.0}


def case(act, d, k): return f"{act}_d{d}_b{8 if d == 50 else 4}_{k}"


def direct_path(act, d, ik):
    b, eta = (8, EB["d50_b8_lam0"][ik]) if d == 50 else (4, EB["d10_b4_lam0"][ik])
    return D / f"{act}_d{d}_b{b}_eta{eta:.6g}_lam0_default_tn1_vs0.5.json"


def load_we(act, d, k):
    name = case(act, d, k)
    Sh, recs = wa.gather(name, (1, 2))
    if Sh is None:
        return None
    c = rw.CASES[name]["chain"]
    kap = wa.kappa_th(c["act"], c["d"], c["b"], c["eta"])
    tc = wa.tcap_of(recs)
    return dict(name=name, kap=kap, Sh=Sh, recs=recs, la=wa.local_analysis(Sh, kap, tcap=tc),
                las=wa.local_analysis(Sh, kap, tcap=tc, shape_only=True))


# ------------------------------------------------------------------------------------------------ figure
fig = plt.figure(figsize=(style.DOUBLE, 2.75))
gs_ = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 0.92])
axa, axb, axc = (fig.add_subplot(gs_[0, i]) for i in range(3))

# (a) survival functions, d=50, b=8, kappa=1.2
for act in ACT4:
    r = load_we(act, 50, "k1.2")
    if r is None: continue
    la = r["la"]; ok = la["ok"]
    axa.loglog(la["t"][ok], la["S"][ok], color=COL[act], ls="-", lw=1.1, label=LAB[act], zorder=3)
    okx = r["las"]["ok"] & (la["t"] > la["t"][ok].max()) & (la["t"] <= wa.tcap_of(r["recs"]))
    if la["t"][ok].max() < 20 and okx.any():          # level of S not converged beyond the barrier: dashed, shape only
        axa.loglog(la["t"][okx], la["S"][okx], color=COL[act], ls=(0, (2, 1.5)), lw=0.8, zorder=2)
    Sd, tail, n, dd = wa.direct_surv(direct_path(act, 50, 0))
    okd = (tail >= 100) & (Sd > 0) & (ws.E > 1.0)
    sel = np.nonzero(okd)[0][::3]
    axa.loglog(ws.E[sel], Sd[sel], ls="none", marker="o", ms=1.6, mfc="none", mec="k", mew=0.4, zorder=4)
    # guide of slope -kappa, shifted up by a factor 4 above the curve end
    jg = ws.at(3e5); tg = np.array([2e2, 1e6])
    axa.loglog(tg, la["S"][jg] * 4 * (tg / ws.E[jg]) ** (-r["kap"]), color="0.45", ls=(0, (4, 2)), lw=0.6, zorder=1)
axa.plot([], [], ls="none", marker="o", ms=2.2, mfc="none", mec="k", mew=0.4, label="direct")
axa.plot([], [], color="0.45", ls=(0, (4, 2)), lw=0.6, label=r"slope $-\kappa$")
axa.text(1.3, 2e-35, "Softplus, dashed:" + chr(10) + "shape only (level" + chr(10) + "not converged)", fontsize=7, va="bottom", linespacing=1.0)
axa.set_xlabel(r"$t$"); axa.set_ylabel(r"$P(|W|>t)$"); axa.set_xlim(1, 2e6)
axa.set_ylim(1e-36, 3); axa.set_yticks(10.0 ** np.arange(-32, 1, 8)); axa.legend(loc="upper right", ncol=2, fontsize=7, columnspacing=0.8); style.panel(axa, r"(a) $d{=}50$, $b{=}8$, $\kappa{=}1.2$")

# (b) local slope vs t, both kappa, five activations
for k, ls_alpha in (("k1.2", 1.0), ("k2.0", 1.0)):
    for act in ACTS:
        r = load_we(act, 50, k)
        if r is None: continue
        la = r["la"]; ok = la["ok"] & (la["t"] >= 1.6)
        if la["tmax"] < 20:                       # level of S not converged: slope shape from edges with small replicate error, dashed
            la = r["las"]; ok = la["ok"] & (la["t"] >= 1.6)
        axb.loglog(la["t"][ok], la["k"][ok], color=COL[act], ls=LS.get(act, "-"), lw=1.0 if k == "k1.2" else 0.7,
                   alpha=1.0 if k == "k1.2" else 0.8, label=LAB[act] if k == "k1.2" else None)
for kv in (1.2, 2.0):
    axb.axhline(kv, color="k", lw=0.5, ls=(0, (2, 2)))
axb.axhline(15.15, color="k", lw=0.5, ls=(0, (2, 2)))
axb.text(7e5, 1.2 * 0.95, r"$\kappa{=}1.2$", fontsize=7, va="top", ha="right"); axb.text(7e5, 2.0 * 1.04, r"$\kappa{=}2$", fontsize=7, va="bottom", ha="right")
axb.text(7e5, 15.15 * 1.04, r"leaky: $\kappa{\approx}15$", fontsize=7, va="bottom", ha="right")
axb.set_xlabel(r"$t$"); axb.set_ylabel(r"local slope $-d\log S/d\log t$"); axb.set_xlim(1.5, 1e6); axb.set_ylim(0.8, 45)
axb.set_yticks([1, 2, 5, 10, 20]); axb.set_yticklabels(["1", "2", "5", "10", "20"]); axb.minorticks_off()
axb.legend(loc="upper right", fontsize=7, ncol=2, columnspacing=0.8); style.panel(axb, "(b) local slope, $d{=}50$")

# (c) pure-noise labels: measured vs predicted
NZ = w.HERE / "results" / "noise"
MK = {"d10_b4": "o", "d50_b8": "s"}
for cfg in ("d10_b4", "d50_b8"):
    for act in ACTS:
        for kt in ("1.2", "2.0"):
            p = NZ / f"noise_{act}_{cfg}_k{kt}.json"
            if not p.exists(): continue
            rec = json.loads(p.read_text()); e = rec["est"]; th = rec["theory"]["kappa"]
            axc.errorbar(th, e["kappa_fit2"], yerr=e["kappa_fit2_se"], color=COL[act], marker=MK[cfg], ms=3.2, mfc=COL[act], mec="k", mew=0.3, lw=0.6, ls="none", zorder=3)
    # teacher-on direct simulation of the same cases: grey crosses
    for act in ACTS:
        for ik in (0, 1):
            p = direct_path(act, 50 if cfg == "d50_b8" else 10, ik)
            if not p.exists(): continue
            dd = json.loads(p.read_text()); e = dd["est"]; th = dd["theory"]["kappa"]
            if e.get("kappa_fit2") == e.get("kappa_fit2") and e.get("kappa_fit2") is not None:
                axc.plot(th, e["kappa_fit2"], ls="none", marker="x" if cfg == "d50_b8" else "+", ms=3.5, mec="0.45", mew=0.6, zorder=2)
xx = np.array([1, 30]); axc.plot(xx, xx, "k", lw=0.5, zorder=1)
axc.set_xscale("log"); axc.set_yscale("log"); axc.set_xlim(1, 30); axc.set_ylim(0.5, 70)
axc.set_xlabel(r"predicted $\kappa$"); axc.set_ylabel(r"measured (direct, fit)")
axc.plot([], [], ls="none", marker="o", ms=3.2, mfc="0.7", mec="k", mew=0.3, label=r"noise $d{=}10$")
axc.plot([], [], ls="none", marker="s", ms=3.2, mfc="0.7", mec="k", mew=0.3, label=r"noise $d{=}50$")
axc.plot([], [], ls="none", marker="x", ms=3.5, mec="0.45", mew=0.6, label=r"teacher $d{=}50$")
axc.plot([], [], ls="none", marker="+", ms=3.5, mec="0.45", mew=0.6, label=r"teacher $d{=}10$")
axc.legend(loc="upper left", fontsize=7); style.panel(axc, "(c) pure-noise labels")
axc.set_xticks([1.2, 2, 5, 15]); axc.set_xticklabels(["1.2", "2", "5", "15"]); axc.set_yticks([0.5, 1, 2, 5, 15, 50]); axc.set_yticklabels(["0.5", "1", "2", "5", "15", "50"]); axc.minorticks_off()
style.save(fig, "fig_w_deep") if False else None
fig.savefig(FIGS / "fig_w_deep.pdf"); fig.savefig(FIGS / "fig_w_deep.png", dpi=220)
print("figure written")


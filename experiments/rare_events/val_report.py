"""Validation of the weighted-ensemble sampler against direct simulation (gaussian/results/E1) -> results/validation.md/json"""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import wean as wa, westat as ws, wecheck as wc, wesim as w
from scipy import stats

D = w.EXP / "results" / "E1"
cases = [("relu_d1_b1_eta0.8", D / "relu_d1_b1_eta0.8_lam0_default_tn1_vs0.5.json", 1, 1, 0.8, "relu"),
         ("relu_d1_b1_eta1", D / "relu_d1_b1_eta1_lam0_default_tn1_vs0.5.json", 1, 1, 1.0, "relu"),
         ("relu_d10_b4_k1.2", D / "relu_d10_b4_eta0.614914_lam0_default_tn1_vs0.5.json", 10, 4, 0.6149139949812799, "relu"),
         ("relu_d10_b4_k2.0", D / "relu_d10_b4_eta0.592593_lam0_default_tn1_vs0.5.json", 10, 4, 0.5925925925820691, "relu")]
lines = ["# Validation of the weighted-ensemble (WE) sampler", "",
         "Exact solvable cases (analytic survival function):", ""]
res = {}
# exact
for name, p, q in (("exact_affine_1_1.5", 1.0, 1.5), ("exact_affine_20_1.5", 20.0, 1.5)):
    Sr = np.concatenate([wc.pooled_S(wc.load(name, s)) for s in (1,)], 0)
    m, rse = ws.pooled(Sr)
    lines.append(f"* {name}: BetaPrime({p:g},{q:g}); ratio WE/exact at t=1e2,1e4,1e6,1e8: " +
                 ", ".join(f"{m[ws.at(t)] / stats.betaprime.sf(ws.E[ws.at(t)], p, q):.4f}" for t in (1e2, 1e4, 1e6, 1e8)) +
                 f"; exact S at t=1e8 = {stats.betaprime.sf(ws.E[ws.at(1e8)], p, q):.2e}; local slope at 1e8: {ws.slope(m)[ws.at(1e8)]:.3f} (kappa=1.5)")
lines += ["", "Barrier chain (Metropolis, f(x) ~ exp(-1.2 x + 60 e^-x), x=log r): ratio WE/exact S(t)=P(r>t)  (reaches S ~ 1e-31):", ""]
rec = wc.load("exact_barrier_60_1.2", 1); Sr = wc.pooled_S(rec); m, rse = ws.pooled(Sr)
x = np.linspace(0, 400, 40_000_001); f = np.exp(-1.2 * x + 60 * np.exp(-x) - 60)
cum = np.cumsum(f[::-1])[::-1]; Sex = cum / cum[0]
lines.append("| t | S WE | S exact | ratio | rse |"); lines.append("|---|---|---|---|---|")
bar = []
for t in (2, 5, 10, 30, 100, 1e3, 1e4, 1e5):
    j = ws.at(t); ex = Sex[int(round(math.log(ws.E[j]) / (x[1] - x[0])))]
    lines.append(f"| {ws.E[j]:.3g} | {m[j]:.3e} | {ex:.3e} | {m[j] / ex:.4f} | {rse[j]:.3f} |")
    bar.append(dict(t=float(ws.E[j]), S=float(m[j]), exact=float(ex)))
res["barrier"] = bar
lines += ["", "Direct simulation overlap (SGD chain of the paper; gaussian/results/E1). z = (S_WE - S_dir)/sqrt(se_dir^2 + se_WE^2), se_dir = 16-group "
          "jackknife of the direct run (only edges with >= 100 direct tail counts, t > 3), se_WE = standard error over the 16 WE replicates "
          "(2 seeds x 8). Last columns: slope of log S over [1e4, t_max] of the WE run, far beyond the direct range.", ""]
lines.append("| case | kappa_th | overlap t | overlap S | n edges | max abs z (>=100 counts) | max abs z (>=1e3 counts) | mean z | max abs(log ratio) | WE t_max, S(t_max) | WE slope over [1e4,t_max] +- se |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
import tailest as te
for name, path, d, b, eta, act in cases:
    kap = wa.kappa_th(act, d, b, eta)
    Sh, recs = wa.gather(name, (1, 2))
    if len(recs) == 0:
        continue
    Sr = Sh.mean(1); m, rse = ws.pooled(Sr); sew = m * rse
    dd = json.loads(open(path, encoding="utf-8").read()); h = te.untrim_hist(dd["hist"]).sum(0); G = h.shape[0]
    tot = h.sum(0); Sd, tail, n = te.surv(tot)
    loo = np.array([te.surv(tot - h[g])[0] for g in range(G)])
    sed = np.sqrt((G - 1) / G * ((loo - loo.mean(0)) ** 2).sum(0))
    ok = (tail >= 100) & (Sd > 0) & (ws.E > 3) & (sed > 0)
    z = (m - Sd) / np.sqrt(sed ** 2 + sew ** 2)
    lr = np.log(m[ok] / Sd[ok])
    la = wa.local_analysis(Sh, kap, tcap=wa.tcap_of(recs)); jm = la['jmax']
    jf = ws.at(1e4)
    def fit(S): return -np.polyfit(ws.LOGE[jf:jm + 1], np.log(S[jf:jm + 1]), 1)[0]
    R = Sr.shape[0]; full = fit(Sr.mean(0)); loo2 = np.array([fit((Sr.sum(0) - Sr[r]) / (R - 1)) for r in range(R)])
    se = math.sqrt((R - 1) / R * ((loo2 - loo2.mean()) ** 2).sum())
    lines.append(f"| {name} | {kap:.4f} | [{ws.E[ok][0]:.3g},{ws.E[ok][-1]:.3g}] | [{Sd[ok][-1]:.1e},{Sd[ok][0]:.1e}] | {ok.sum()} | "
                 f"{np.abs(z[ok]).max():.1f} | {np.abs(z[ok & (tail >= 1000)]).max():.1f} | {z[ok].mean():+.2f} | {np.abs(lr).max():.2f} | {ws.E[jm]:.3g}, {m[jm]:.1e} | {full:.4f} +- {se:.4f} |")
    res[name] = dict(kappa=kap, max_abs_z=float(np.abs(z[ok]).max()), mean_z=float(z[ok].mean()), slope_far=float(full), slope_far_se=float(se),
                     tmax=float(ws.E[jm]), Smin=float(m[jm]))
open(w.HERE / "results" / "validation.md", "w", encoding="utf-8", newline=chr(10)).write("\n".join(lines) + "\n")
(w.HERE / "results" / "validation.json").write_text(json.dumps(res, indent=1))
print("\n".join(lines))

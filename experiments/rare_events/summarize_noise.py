"""results/noise_summary.md: pure-noise direct simulations (all runs) vs prediction, with the teacher-on direct runs of E1 for comparison."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import wesim as w, run_noise as rn
import tailest as te

D = w.EXP / "results" / "E1"
L = ["# Pure-noise labels (y = 0.5 eps, teacher off), direct simulation", "",
     "fit2 = headline estimator of experiments/lib/tailest.py (WLS, log S = c - kappa log t + a/t, S in [10^-8.5, 1e-3], >= 200 counts/bin); deep = OLS slope over the "
     "deepest 2.5 decades of S; se = 16-group jackknife; z = (fit2 - kappa_th)/se; local slope at S=1e-3 / 1e-5 / 1e-7 level (OLS over +-0.5 decade); "
     "halves = fit2 of the two halves of the run; teacher-on = same estimator in gaussian/results/E1 (teacher on, same eta).", "",
     "| d,b | act | kappa_th | fit2 +- se | rel. dev | z | deep +- se | fit2[S<=1e-5] | halves | loc.slope at t=10, 100, 1e3, 1e4 | chain-steps | teacher-on fit2 | teacher-on deep |", "|" + "---|" * 13]
out = []
for cfg in ("d10_b4", "d50_b8"):
    for ik in (0, 1):
        for act in rn.ACTS:
            kt = (1.2, 2.0)[ik]
            p = rn.OUT / f"noise_{act}_{cfg}_k{kt}.json"
            if not p.exists():
                L.append(f"| {cfg} | {act} | k={kt} | NOT RUN |"); continue
            r = json.loads(p.read_text()); e = r["est"]; th = r["theory"]["kappa"]
            lt, lk = np.array(e["loc_t"]), np.array(e["loc_k"])
            ls = ", ".join((f"{lk[np.argmin(abs(np.log(lt / t)))]:.2f}" if len(lt) and abs(math.log(lt[np.argmin(abs(np.log(lt / t)))] / t)) < 0.3 else "--") for t in (10, 100, 1e3, 1e4))
            f2, se = e["kappa_fit2"], e["kappa_fit2_se"]
            tp = D / f"{act}_d{r['d']}_b{r['b']}_eta{r['eta']:.6g}_lam0_default_tn1_vs0.5.json"
            tf = td = "--"
            if tp.exists():
                dd = json.loads(tp.read_text()); ee = dd["est"]
                tf = f"{ee.get('kappa_fit2', float('nan')):.2f}"; td = f"{ee.get('kappa_deep', float('nan')):.2f}"
            L.append(f"| {r['d']},{r['b']} | {act} | {th:.3f} | {f2:.3f} +- {se:.3f} | {(f2 - th) / th:+.3f} | {(f2 - th) / se:+.1f} | "
                     f"{e['kappa_deep']:.3f} +- {e['kappa_deep_se']:.3f} | {e.get('kappa_fit2_deep', float('nan')):.2f} | "
                     f"{r['half_fit2'][0]:.2f}, {r['half_fit2'][1]:.2f} | {ls} | {r['chain_steps']:.1e} | {tf} | {td} |")
            out.append(dict(cfg=cfg, act=act, kappa_th=th, fit2=f2, se=se, deep=e["kappa_deep"], deep_se=e["kappa_deep_se"], chain_steps=r["chain_steps"]))
(w.HERE / "results" / "noise_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline=chr(10))
(w.HERE / "results" / "noise_summary.json").write_text(json.dumps(out, indent=1))
print("\n".join(L))

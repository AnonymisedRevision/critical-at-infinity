"""Helpers: load a we/*.json result and rebuild survival functions; exact-case comparison."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import wesim as w
import westat as ws

OUT = w.HERE / "results" / "we"

def load(name, seed):
    return json.loads((OUT / f"{name}_s{seed}.json").read_text(encoding="utf-8"))

def halves_full(rec):
    h = np.asarray(rec["halves"])            # (R, 2, n)
    lo = rec["lo"]
    H = np.zeros(h.shape[:2] + (w.NBF,))
    H[..., lo:lo + h.shape[-1]] = h
    return H

def surv_reps(rec):
    """survival per replicate and half: (R, 2, NBF-1) at the edges ws.E"""
    H = halves_full(rec)
    return np.stack([ws.surv_rep(H, 0, b, b + 1) for b in range(2)], 1), H

def pooled_S(rec):
    Sr, _ = surv_reps(rec)
    return Sr.mean(1)       # (R, NE) average of halves per replicate

if __name__ == "__main__":
    from scipy import stats
    for name, p, q in (("exact_affine_1_1.5", 1.0, 1.5), ("exact_affine_20_1.5", 20.0, 1.5)):
        rec = load(name, 1)
        Sr = pooled_S(rec)
        m, rse = ws.pooled(Sr)
        k = ws.slope(m)
        print(name, "R=", Sr.shape[0], "chain-steps", rec["chain_steps"])
        for t in (3, 10, 30, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9):
            j = ws.at(t)
            ex = stats.betaprime.sf(ws.E[j], p, q)
            print(f"  t={ws.E[j]:.3g} S={m[j]:.4e} rse={rse[j]:.3f} exact={ex:.4e} ratio={m[j]/ex:.4f} slope={k[j]:.3f}")

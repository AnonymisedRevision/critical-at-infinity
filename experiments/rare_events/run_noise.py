"""Direct simulation (experiments/lib/gpusim.py, teacher 'noise': y = 0.5*eps) at d=10,b=4 and d=50,b=8, same activations and step sizes as
in the teacher runs.  Resumable: one JSON per case in results/noise/ (histogram + tailest estimates + halves)."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, math, os, sys, time, zlib
sys.dont_write_bytecode = True
import numpy as np
import wesim as w            # puts experiments/gaussian/ on sys.path
import gpusim as gs
import tailest as te
from tailindex import kesten as ks

OUT = w.HERE / "results" / "noise"
OUT.mkdir(parents=True, exist_ok=True)
EB = json.loads((w.EXP / "results" / "E1" / "etas_B.json").read_text())
CFG = {"d10_b4": dict(d=10, b=4, etas=EB["d10_b4_lam0"], N=2 ** 18, steps=45_000, burn=20_000),
       "d50_b8": dict(d=50, b=8, etas=EB["d50_b8_lam0"], N=2 ** 16, steps=160_000, burn=50_000)}
ACTS = ["relu", "gelu", "silu", "softplus", "leaky0.5"]


def seed_of(*a):
    return zlib.crc32("|".join(map(str, a)).encode()) % (2 ** 31)


def run(cfgname, ik, act, force=False):
    cf = CFG[cfgname]; eta = cf["etas"][ik]; kt = (1.2, 2.0)[ik]
    path = OUT / f"noise_{act}_{cfgname}_k{kt}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    am = gs.ACT[act]["am"]
    th = ks.kesten_index(am, 1.0, eta, 0.0, cf["b"], cf["d"])
    r = gs.run_hist(act, d=cf["d"], b=cf["b"], eta=eta, lam=0.0, vs=0.5, teach="noise", N=cf["N"], burn=cf["burn"],
                    steps=cf["steps"], seed=seed_of("noise", act, cfgname, kt))
    h = r.pop("hist")
    est = te.estimate(h)
    halves = [te.estimate(h[i]) for i in (0, 1)]
    rec = dict(act=act, cfg=cfgname, kappa_target=kt, eta=eta, d=cf["d"], b=cf["b"], teach="noise", theory=th,
               chain_steps=r["chain_steps"], wall=r["wall"], seed=r["seed"], N=r["N"], burn=cf["burn"], steps=cf["steps"],
               n_nonfinite_final=r["n_nonfinite_final"], est=est,
               half_fit2=[x.get("kappa_fit2") for x in halves], half_deep=[x.get("kappa_deep") for x in halves],
               hist=te.trim_hist(h))
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, default=float)); os.replace(tmp, path)
    return rec


if __name__ == "__main__":
    t0 = time.time()
    for cfgname in CFG:
        for ik in (0, 1):
            for act in ACTS:
                rec = run(cfgname, ik, act)
                e = rec["est"]
                print(f"{cfgname} k={rec['kappa_target']} {act:9s} th={rec['theory']['kappa']:.3f} fit2={e['kappa_fit2']:.3f}+-{e['kappa_fit2_se']:.3f} "
                      f"deep={e['kappa_deep']:.3f}+-{e['kappa_deep_se']:.3f} steps={rec['chain_steps']:.1e} [{time.time() - t0:.0f}s]", flush=True)

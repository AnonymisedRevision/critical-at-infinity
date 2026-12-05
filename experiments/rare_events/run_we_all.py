"""Weighted-ensemble runs (validation + production).  Resumable: one JSON per (case, seed) in results/we/.
usage: python run_we_all.py [substring of the case names]      (default: all cases)"""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

import wesim as w
import westat as ws

OUT = w.HERE / "results" / "we"
OUT.mkdir(parents=True, exist_ok=True)
EB = json.loads((w.EXP / "results" / "E1" / "etas_B.json").read_text())
E10, E50 = EB["d10_b4_lam0"], EB["d50_b8_lam0"]

CASES = {}


def add(name, chain, segs, M, tau, burn, steps, u0=1.0, R=8, na=1):
    CASES[name] = dict(chain=chain, segs=segs, M=M, tau=tau, burn=burn, steps=steps, u0=u0, R=R, na=na)


# --- validation on exactly solvable chains
add("exact_affine_1_1.5", dict(mapt=1, p=(2, 5, 0)), [(2.0, 1e12, 0.25)], 256, 1, 2000, 20000)
add("exact_affine_20_1.5", dict(mapt=1, p=(40, 43, 0)), [(30.0, 1e10, 0.2)], 256, 1, 3000, 20000, u0=10.0)
add("exact_barrier_60_1.2", dict(mapt=2, p=(1.2, 60.0, 0.035)), [(math.exp(0.03), 30.0, 0.03), (30.0, 1e5, 0.1)], 128, 2,
    100_000, 200_000, u0=1.1)
# --- validation against direct simulation of SGD
for eta in (0.8, 1.0):
    add(f"relu_d1_b1_eta{eta:g}", dict(act="relu", d=1, b=1, eta=eta), [(1.5, 1e10, 0.25)], 256, 1, 4000, 20000)
add("identity_d1_b1_eta0.8", dict(act="identity", d=1, b=1, eta=0.8), [(1.5, 1e10, 0.25)], 256, 1, 4000, 20000)
for k, eta in zip(("k1.2", "k2.0"), E10):
    for act in ("relu", "softplus"):
        add(f"{act}_d10_b4_{k}", dict(act=act, d=10, b=4, eta=eta), [(1.5, 20.0, 0.06), (20.0, 1e8, 0.12)], 256, 1,
            15_000, 40_000)
# --- the open cases: d = 50, b = 8
for k, eta in zip(("k1.2", "k2.0"), E50):
    for act in ("relu", "gelu", "silu", "softplus", "leaky0.5"):
        if act == "leaky0.5":
            segs, burn, steps = [(1.3, 1e3, 0.04)], 20_000, 60_000
        else:
            r0 = 1.2 if act == "softplus" else 1.8
            segs, burn, steps = [(r0, 12.0, 0.03), (12.0, 60.0, 0.06), (60.0, 1e6, 0.12)], 100_000, 200_000
        add(f"{act}_d50_b8_{k}", dict(act=act, d=50, b=8, eta=eta), segs, 128, 2, burn, steps)

# --- softplus at d=50 needs angular cells in the weighted ensemble (radius bins alone: replicate scatter ~100x beyond t=3)
for k, eta in zip(("k1.2", "k2.0"), E50):
    add(f"softplus_d50_b8_{k}_na8", dict(act="softplus", d=50, b=8, eta=eta), [(1.2, 12.0, 0.05), (12.0, 60.0, 0.1), (60.0, 1e6, 0.25)],
        128, 2, 100_000, 200_000, R=4, na=8)

# --- pure-noise labels (teacher off) in the weighted ensemble: no barrier expected
for act in ("relu", "softplus", "leaky0.5"):
    segs, burn, steps = ([(1.3, 1e3, 0.04)], 20_000, 60_000) if act == "leaky0.5" else ([(1.2, 12.0, 0.03), (12.0, 60.0, 0.06), (60.0, 1e6, 0.12)], 100_000, 200_000)
    add(f"{act}_d50_b8_k1.2_noise", dict(act=act, d=50, b=8, eta=E50[0], teach="noise"), segs, 128, 2, burn, steps, R=4)

CONV_T = [3.0, 10.0, 30.0, 100.0, 1e3, 1e4, 1e5, 5e5]


def run_case(name, seed, force=False):
    path = OUT / f"{name}_s{seed}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    c = CASES[name]
    R_use = c["R"] if (seed == 1 or c.get('na', 1) > 1) else min(c["R"], 4)
    R_use = min(R_use, c["R"])       # compute budget: the second seed uses 4 replicates (documented in the report)
    ch = w.Chain(**c["chain"])
    edges = w.make_edges(c["segs"])
    r = w.run_we(ch, edges, M=c["M"], R_=R_use, na=c.get("na", 1), tau=c["tau"], burn=c["burn"], steps=c["steps"], nblk=10,
                 seed=1000 * seed + (sum(map(ord, name)) % 997), u0=c["u0"], label=name)
    H = r.pop("H")
    nb0 = r["nburn"]
    hf = (H.shape[1] - nb0) // 2
    halves = np.stack([H[:, nb0:nb0 + hf].mean(1), H[:, nb0 + hf:].mean(1)], 1)       # (R, 2, NBF)
    nz = np.nonzero(halves.reshape(-1, w.NBF).sum(0))[0]
    lo, hi = int(nz[0]), int(nz[-1]) + 1
    js = [ws.at(t) for t in CONV_T]
    Sb = [ws.surv_rep(H, 0, b, b + 1).mean(0)[js].tolist() for b in range(H.shape[1])]
    rec = dict(name=name, seed=seed, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                                        if k != "seed"},
               chain=ch.info, lo=lo, halves=halves[..., lo:hi].tolist(), conv_t=CONV_T, conv_S=Sb,
               total_weight=[float(H.sum(-1).min()), float(H.sum(-1).max())])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, path)
    return rec


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else ""
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2]
    t0 = time.time()
    for seed in seeds:
        for name in CASES:
            if any(p in name for p in pat.split(",")):
                done = (OUT / f"{name}_s{seed}.json").exists()
                r = run_case(name, seed)
                print(f"{name} seed={seed} {'cached' if done else 'done'} wall={r['wall']:.0f}s "
                      f"chain-steps={r['chain_steps']:.2e} B={r['B']} total={time.time() - t0:.0f}s", flush=True)

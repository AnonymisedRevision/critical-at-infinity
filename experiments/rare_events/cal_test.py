"""Kernel check: at a frozen large radius the growth exponent of the CUDA chain (teacher on) must equal the Kesten index
of tailindex/kesten.py.  Writes results/cal_test.json."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, sys
sys.dont_write_bytecode = True
import wesim as w
from tailindex import kesten as ks

EB = json.loads((w.EXP / "results" / "E1" / "etas_B.json").read_text())
cases = []
for k, eta in zip((1.2, 2.0), EB["d50_b8_lam0"]):
    for act, am in (("relu", 0.0), ("gelu", 0.0), ("silu", 0.0), ("softplus", 0.0), ("leaky0.5", 0.5)):
        cases.append((act, am, 50, 8, eta))
for k, eta in zip((1.2, 2.0), EB["d10_b4_lam0"]):
    for act, am in (("relu", 0.0), ("softplus", 0.0)):
        cases.append((act, am, 10, 4, eta))
cases.append(("relu", 0.0, 1, 1, 0.8)); cases.append(("relu", 0.0, 1, 1, 1.0))
out = []
for act, am, d, b, eta in cases:
    th = ks.kesten_index(am, 1.0, eta, 0.0, b, d)
    ch = w.Chain(act=act, d=d, b=b, eta=eta)
    row = dict(act=act, d=d, b=b, eta=eta, kappa_th=th["kappa"], ElogR_th=th["ElogR"])
    for rad in (1e3, 1e5):
        k, se, m1, v = w.frozen_exponent(ch, rad)
        row[f"kappa_frozen_{rad:g}"] = k; row[f"se_{rad:g}"] = se; row[f"ElogR_{rad:g}"] = m1
    out.append(row)
    print(f"{act:9s} d={d:2d} b={b} eta={eta:.6f} kappa_th={th['kappa']:.4f} ElogR_th={th['ElogR']:+.5f} | "
          f"frozen r=1e3: {row['kappa_frozen_1000']:.4f} (ElogR {row['ElogR_1000']:+.5f})  r=1e5: {row['kappa_frozen_100000']:.4f} "
          f"+-{row['se_100000']:.4f} (ElogR {row['ElogR_100000']:+.5f})", flush=True)
(w.HERE / "results").mkdir(exist_ok=True)
(w.HERE / "results" / "cal_test.json").write_text(json.dumps(out, indent=1))

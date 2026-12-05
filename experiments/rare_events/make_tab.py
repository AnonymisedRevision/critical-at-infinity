"""tab_w_deep.tex (booktabs, single column) from results/we_summary.json (run summarize_we.py first)."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import json, sys
sys.dont_write_bytecode = True
from pathlib import Path

import repo_paths as _rp

SRC = Path(__file__).resolve().parent
HERE = _rp.base(SRC)
TAB = _rp.tabs(SRC)
rows = json.loads((HERE / "results" / "we_summary.json").read_text(encoding="utf-8"))
LAB = {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU", "softplus": "Softplus", "leaky0.5": "Leaky 0.5"}
ACTS = ["relu", "gelu", "silu", "softplus", "leaky0.5"]


def sci(x):
    if x is None:
        return "--"
    m, e = f"{x:.1e}".split("e")
    return "$" + m + r"\!\times\!10^{" + str(int(e)) + "}$"


def two(x):
    return "--" if x is None else (f"{x:.0f}" if x >= 100 else f"{x:.1f}")


def pl(r):
    if not r.get("tx"):
        return f"{r['last_decade_slope']:.2f}" + r"$^\dagger$"
    se = max(r["plateau_se"], 1e-3)
    return f"{r['plateau']:.3f}({int(round(se * 1000))})" + (r"$^\ddagger$" if r.get("shape_only") else "")


def find(d, act, k):
    rows_ = [r for r in rows if "noise" not in r["name"] and "na8" not in r["name"]]
    c = [r for r in rows_ if r["d"] == d and r["act"] == act and abs(r["kappa"] - k) < 0.1 * k]
    c2 = [r for r in rows_ if r["d"] == d and r["act"] == act]
    if act.startswith("leaky"):       # kappa ~ 15.15 (first eta) / 15.47 (second eta): match by order of eta
        c2.sort(key=lambda r: -r["eta"])
        return c2[0 if k == 1.2 else 1] if len(c2) == 2 else (c2[0] if c2 else None)
    return c[0] if c else None


L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Weighted-ensemble tail of $|W|$ (teacher on, $\lambda{=}0$). $\kappa$: predicted index; plateau: slope of "
     r"$\log P(|W|>t)$ vs.\ $\log t$ over the top two decades of the reliable range (replicate standard error in brackets); "
     r"$t_x$ and $P_x=P(|W|>t_x)$: radius and probability from which the local slope stays within 10\% of $\kappa$. "
     r"$^\dagger$: not reached; slope over the last decade. $^\ddagger$: level of $P$ not converged (replicate scatter of $P$ itself $\gtrsim 50\%$, factor up to 100 at $t_x$); slope shape reproducible across replicates and samplers, so $t_x$ is reliable, $P_x$ only to within about two decades.}",
     r"\label{tab:w_deep}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{llcccc}", r"\toprule",
     r"$(d,b)$ & activation & $\kappa$ & plateau & $t_x$ & $P_x$ \\", r"\midrule"]
for gi, (d, b) in enumerate([(10, 4), (50, 8)]):
    for k in (1.2, 2.0):
        for act in ACTS:
            if d == 10 and act not in ("relu", "softplus"):
                continue
            r = find(d, act, k)
            if r is None:
                continue
            L.append(f"({d},{b}) & {LAB[act]} & {r['kappa']:.2f} & {pl(r)} & {two(r['tx'])} & {sci(r['Px'])} " + r"\\")
    if gi == 0:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(TAB / "tab_w_deep.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline=chr(10))
_b = [i for i, x in enumerate(L) if "begin{tabular}" in x][0]
_e = [i for i, x in enumerate(L) if "end{tabular}" in x][0]
(TAB / "tab_w_deep_body.tex").write_text("\n".join(L[_b:_e + 1]) + "\n", encoding="utf-8", newline=chr(10))   # tabular only: the paper adds its own caption
print("\n".join(L))

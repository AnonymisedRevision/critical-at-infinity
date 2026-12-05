"""Final figures of the paper (7.16 in wide, vector PDF + 220-dpi PNG). CPU only.
   python make_final.py [tails trichotomy design escape range]
Reads the stored results of experiments/gaussian, rare_events and data; writes figures/*.pdf, *.png, design_panel_a.json
   (into $FIGS_OUT if set)."""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import os, sys, math, json
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in ("data", "rare_events", "gaussian"):
    sys.path.insert(0, os.path.join(ROOT, "experiments", p))
import repo_paths as _rp
OUT = str(_rp.figs(HERE))
import numpy as np
from scipy import special, optimize
import style as st
from style import plt, CLS, COL, LS, LAB
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FixedFormatter
from matplotlib.colors import LogNorm
import common as C
import tailest as te
import run_e1
from tailindex import kesten as ks

W = st.DOUBLE
R = C.RES
J = lambda *p: te.load_json(os.path.join(R, *p))
THETA = 1.795561
mpl.rcParams["figure.constrained_layout.use"] = True


def rec(exp, act, **k):
    return J(exp, C.run_key(act, k.get("d", 1), k.get("b", 1), k.get("eta", 1.0), k.get("lam", 0.0), k.get("teach", "default"),
                            k.get("tnorm", 1.0), k.get("vs", 0.5), k.get("tag", "")) + ".json")


def sv(r):
    h = C.hist_of(r).sum((0, 1)); S, t, _ = te.surv(h)
    return te.edges_of(len(h)), S, t


def ticks(ax, which, vals, fmt=None):
    q = ax.xaxis if which == "x" else ax.yaxis
    q.set_major_locator(FixedLocator(vals))
    q.set_major_formatter(FixedFormatter([fmt(v) if fmt else f"{v:g}" for v in vals]))
    q.set_minor_formatter(NullFormatter())


def dec(ax, which, exps):
    """tick at 10^e for e in exps (log axis), minor ticks kept"""
    q = ax.xaxis if which == "x" else ax.yaxis
    q.set_major_locator(FixedLocator([10.0 ** e for e in exps]))
    q.set_major_formatter(mpl.ticker.LogFormatterSciNotation())
    q.set_minor_formatter(NullFormatter())


def new(h, ncols, legh=None, ratios=None, nrows=1):
    """figure of width 7.16 and height h; if legh (inches) is given, an extra bottom row (axes 'lax') hosts the legends"""
    f = plt.figure(figsize=(W, h))
    if legh is None:
        g = f.add_gridspec(nrows, ncols, width_ratios=ratios); lax = None
    else:
        g = f.add_gridspec(2, ncols, width_ratios=ratios, height_ratios=[h - legh - .27, legh])
        lax = f.add_subplot(g[1, :]); lax.axis("off")
    ax = [f.add_subplot(g[0, i]) for i in range(ncols)] if nrows == 1 else [f.add_subplot(g[r, i]) for r in range(nrows) for i in range(ncols)]
    f.get_layout_engine().set(w_pad=.025, h_pad=.025, wspace=.03, hspace=.04)
    return f, ax, lax


def finish(f, name, axes):
    for x, t in zip(axes, "abcdef"): st.panel(x, f"({t})")
    f.savefig(os.path.join(OUT, name + ".pdf")); f.savefig(os.path.join(OUT, name + ".png"), dpi=220); plt.close(f); print(name, "ok", flush=True)


def H(**k): return Line2D([], [], **k)


# ------------------------------------------------------------------------------------------------------------ 1. tails
def tails():
    acts = ["relu", "gelu", "silu", "softplus", "elu", "mish", "hardswish", "leaky0.5", "identity"]
    f, (a, b, c), lax = new(2.45, 3, legh=.17)
    for x in acts:
        r = rec("E1", x, eta=0.8); E, S, t = sv(r); k = r["theory"]["kappa"]
        m = (t >= 100) & (E > .3); a.loglog(E[m], S[m], color=COL[x], ls=LS[x])
        m = (t >= 1000) & (E > 1); b.loglog(E[m], E[m]**k * S[m], color=COL[x], ls=LS[x])
    for k, t0, s0, xy in ((1.546, 30, 1.2e-2, (1.2e3, 8e-4)), (1.956, 10, 5e-5, (4, 1.5e-7))):
        t = np.array([t0, t0 * 300.]); a.loglog(t, s0 * (t / t0)**-k, "k--", lw=.8); a.text(*xy, rf"$t^{{-{k}}}$", fontsize=7.5)
    a.set(xlabel=r"$t$", ylabel=r"$\mathbb{P}(|W|>t)$", xlim=(.3, 1e6), ylim=(1e-10, 2))
    b.set(xlabel=r"$t$", ylabel=r"$t^{\kappa}\,\mathbb{P}(|W|>t)$", xlim=(1, 1e5), ylim=(.018, .7))
    ticks(b, "y", [.02, .05, .1, .2, .5])
    for x in ("relu", "leaky0.5", "identity"):
        for eta, l in ((1., ":"), (.8, "-"), (.6, "--")):
            r = rec("E1", x, eta=eta); t, k = te.local_slope(C.hist_of(r).sum((0, 1)), .5, 3000)
            c.semilogx(t, k, color=COL[x], ls=l); c.axhline(r["theory"]["kappa"], color=".6", lw=.5, zorder=0)
    c.set(xlabel=r"$t$", ylabel=r"local slope $\kappa_{\rm loc}(t)$", xlim=(3, 1e7), ylim=(.9, 3.6))
    c.legend([H(color="k", ls=l) for l in (":", "-", "--")], [rf"$\eta={e}$" for e in ("1", "0.8", "0.6")], loc="upper right")
    for ax in (a, b, c): dec(ax, "x", [0, 2, 4, 6]) if ax is not a else None
    dec(a, "x", [1, 3, 5]); dec(a, "y", [-10, -8, -6, -4, -2, 0]); dec(b, "x", [0, 2, 4]); dec(c, "x", [2, 4, 6])
    lax.legend([H(color=COL[x], ls=LS[x]) for x in acts], [LAB[x] for x in acts], loc="center", ncol=9, handlelength=1.6, columnspacing=.9)
    finish(f, "fig_tails", (a, b, c))


# ------------------------------------------------------------------------------------------------------------ 2. trichotomy
def trichotomy():
    acts = ["relu", "tanh", "sigmoid", "softsign", "sp0.5", "sp0.75", "sp0.9"]; X = J("E2", "explosion.json")
    f, (a, b, c, d), lax = new(2.2, 4, legh=.30)
    for x in acts:
        r = rec("E1", x, eta=1.) if x == "relu" else rec("E2", x, eta=1., tag="_npd200"); E, S, t = sv(r); m = (t >= 100) & (E > .3)
        co = CLS["relu"] if x == "relu" else COL[x]
        a.loglog(E[m], S[m], color=co, ls=LS[x])
        t, k = te.local_slope(C.hist_of(r).sum((0, 1)), .5 if x == "relu" else .1, 1000); b.loglog(t, k, color=co, ls=LS[x])
    q = next(z for z in X if z["act"] == "repu2" and z["eta"] == .03); h = np.array(q["final_loghist"], float); e = 10.**np.arange(-6, 30, .1)
    a.loglog(e, (np.cumsum(h[::-1])[::-1] / q["N"])[:len(e)], color=CLS["super"], lw=1.4)
    a.set(xlabel=r"$t$", ylabel=r"$\mathbb{P}(|W|>t)$", xlim=(.3, 1e8), ylim=(1e-10, 2)); dec(a, "x", [0, 3, 6]); dec(a, "y", [-8, -4, 0])
    b.axhline(1.0908, color=".5", lw=.6)
    b.set(xlabel=r"$t$", ylabel=r"local slope $\kappa_{\rm loc}(t)$", xlim=(1, 1e8)); dec(b, "x", [0, 4, 8]); ticks(b, "y", [1, 2, 5, 20])
    L3 = (("zabsz", "-"), ("repu2", "--"), ("sp1.5", ":")); et = ((1., .5), (.1, 1.), (.03, 1.7))
    for x, l in L3:
        for eta, lw in et:
            q = next(z for z in X if z["act"] == x and z["eta"] == eta); c.semilogx(q["steps_grid"], q["frac"], color=COL[x], ls=l, lw=lw)
    c.set(xlabel=r"step $k$", ylabel="fraction exploded", xlim=(1, 2e4), ylim=(-.02, 1.04)); dec(c, "x", [0, 2, 4]); ticks(c, "y", [0, .5, 1])
    for x, l in L3:
        q = next(z for z in X if z["act"] == x and z["eta"] == .1)
        for i, s in enumerate(q["seqs"][:8]):
            s = np.array(s); s = s[-8:]; s = np.where(s > .3, s, np.nan); d.semilogy(np.arange(len(s)) - len(s) + 1, s, color=COL[x], ls=l, lw=.7)
    k = np.array([-3, 0]); d.semilogy(k, 400 * 3.**k, "k-", lw=1.4)
    d.set(xlabel=r"steps before overflow", ylabel=r"$\log_{10}|W_k|$"); ticks(d, "x", [-6, -4, -2, 0]); dec(d, "y", [0, 1, 2])
    r1 = [(H(color=CLS["relu"] if x == "relu" else COL[x], ls=LS[x]), LAB[x]) for x in acts] + [(H(color=".5", lw=.6), r"$\kappa{=}1.091$")]
    r2 = [(H(color=CLS["super"], lw=1.4), r"RePU$_2$, $\eta{=}0.03$")] + [(H(color=COL[x], ls=l), LAB[x]) for x, l in L3]
    r2 += [(H(color="k", lw=w), rf"$\eta{{=}}{e:g}$") for e, w in et] + [(H(color="k", lw=1.4), r"$\times3$ per step")]
    hs = r1 + r2; nc = 8; order = [i for c_ in range(nc) for i in (c_, c_ + nc)]
    lax.legend([hs[i][0] for i in order], [hs[i][1] for i in order], loc="center", ncol=nc, handlelength=1.3, columnspacing=.7, handletextpad=.3)
    finish(f, "fig_trichotomy", (a, b, c, d))


# ------------------------------------------------------------------------------------------------------------ 3. design
TH = optimize.brentq(lambda t: t * (math.log(2 * t) - 1) - .5, 1.0, 3.0)


def closed_form(x, d, b):
    a1 = 1 / (2 * math.log(2 * TH)); a2 = a1 * math.log(4 * TH / (2 * TH - 1))
    q = .5 * (1 + 2 * TH) ** -.5 + .5
    Cb = (1 + 2 * TH) ** (b / 2 - 1) * math.sqrt(8 * math.pi * TH) / (2 ** (b / 2) * special.gamma(b / 2)); nu = 2.0 ** -b
    cb = math.log(nu * Cb / (1 - q ** b)) / math.log(2 * TH)
    return TH / x - a1 * (b - 1) * np.log(1 / x) - a2 * (d - 1) - cb, cb


def design_panel_a():
    out = {"theta": TH, "cases": {}}
    xs = np.logspace(math.log10(.003), 0, 300)
    for d, b in ((1, 1), (10, 1), (1, 4), (10, 4)):
        kex = np.array([ks.kesten_index(0.0, 1.0, x * b, 0.0, b, d)["kappa"] for x in xs])   # eta = x*b, abar = 1
        cf, cb = closed_form(xs, d, b)
        rel = np.abs(cf - kex) / kex
        lim = {}
        for tol in (.01, .05):
            bad = np.nonzero(~(rel <= tol))[0]; bad = bad[np.isfinite(kex[bad]) | True]
            # largest x such that closed form is within tol for all grid x' <= x where the exact index exists
            ok_end = None
            for i, x in enumerate(xs):
                if np.isfinite(kex[i]) and not rel[i] <= tol: break
                if np.isfinite(kex[i]): ok_end = x
            lim[f"{int(tol*100)}%"] = ok_end
        out["cases"][f"d{d}_b{b}"] = dict(d=d, b=b, c_b=cb, x=xs.tolist(), kappa_exact=[None if not np.isfinite(v) else float(v) for v in kex],
                                           kappa_closed=cf.tolist(), rel_err=[None if not np.isfinite(v) else float(v) for v in rel],
                                           x_max_exact=float(xs[np.isfinite(kex)].max()), x_within=lim)
    json.dump(out, open(os.path.join(OUT, "design_panel_a.json"), "w"), indent=1)
    return out


def design():
    P = design_panel_a()
    print("c_1 =", P["cases"]["d1_b1"]["c_b"])
    for k, v in P["cases"].items(): print(k, "c_b=%.4f" % v["c_b"], "x_max exact=%.3f" % v["x_max_exact"], v["x_within"])
    f, ax, _ = new(4.1, 3, nrows=2); a, b, c, d, e, g = ax; cc = {"relu": CLS["relu"], "leaky0.5": CLS["leaky"], "identity": CLS["linear"]}
    colr = {"d1_b1": "#0072b2", "d10_b1": "#e69f00", "d1_b4": "#009e73", "d10_b4": "#7b3fa0"}
    for k, v in P["cases"].items():
        x = np.array(v["x"]); ke = np.array([np.nan if y is None else y for y in v["kappa_exact"]]); kc = np.array(v["kappa_closed"])
        a.semilogx(x, x * ke, color=colr[k], lw=1.2, label=rf"$d{{=}}{v['d']}$, $b{{=}}{v['b']}$")
        m = x * kc > 0; a.semilogx(x[m], (x * kc)[m], color=".25", ls=(0, (3, 1.5)), lw=.8)
    a.plot([], [], color=".25", ls=(0, (3, 1.5)), lw=.8, label="closed form")
    a.axhline(THETA, color="k", lw=.8, ls=":"); a.text(.0032, 1.85, r"$\theta_\star$", fontsize=7.5, ha="left", va="bottom")
    a.set(xlabel=r"$x=\eta/b$", ylabel=r"$x\,\kappa$", ylim=(0, 2.15), xlim=(.003, .3)); ticks(a, "x", [.01, .1])
    a.legend(loc="lower left", fontsize=7)
    ph = J("E3", "phase_fine.json"); X, Y = np.meshgrid(ph["etas"], ph["bs"]); co = J("E3", "phase.json"); iso = J("E3", "iso_kappa.json")
    for x, dd in ((b, 1), (c, 20)):
        K = np.array([[v if v is not None else np.nan for v in r] for r in ph[f"d{dd}"]], float); K = np.where(np.isposinf(K), 1e4, K)
        pc = x.pcolormesh(X, Y, K, norm=LogNorm(.3, 300), cmap="Blues", shading="nearest", rasterized=True)
        for kk, l in ((1, "-"), (2, "--"), (4, ":")): x.plot(iso[f"d{dd}_k{kk}"], iso["bs"], color="k", lw=.8, ls=l)
        x.plot(co[f"d{dd}"]["eta_c"], co["bs"], color=CLS["linear"], lw=1.5); x.set_facecolor(".85"); x.set(xscale="log", yscale="log", xlabel=r"$\eta$", ylabel=r"$b$", xlim=(.03, 8), ylim=(1, 64))
        ticks(x, "y", [1, 4, 16, 64]); ticks(x, "x", [.1, 1])
        x.text(.97, .04, "unstable", transform=x.transAxes, ha="right", fontsize=7.5)
    cb = f.colorbar(pc, ax=c, pad=.02, aspect=28); cb.set_label(r"$\kappa$"); cb.ax.tick_params(labelsize=7)
    c.legend([H(color="k", lw=.8, ls=l) for l in ("-", "--", ":")] + [H(color=CLS["linear"])], [r"$\kappa=1$", r"$\kappa=2$", r"$\kappa=4$", r"$\eta_c$"], loc="lower right", bbox_to_anchor=(1, .12))
    ac = J("E3", "alpha_curves.json")
    for k, l in (("d1_b1_eta1", ":"), ("d1_b1_eta0.8", "-"), ("d1_b1_eta0.6", "--"), ("d10_b4", "-.")):
        q = ac[k]; al = np.array(q["alpha"]); kv = np.array([np.nan if v is None else v for v in q["kappa"]], float); col = CLS["leaky"] if q["d"] == 1 else ".35"
        d.plot(np.r_[-al[::-1], al], np.r_[kv[::-1], kv], color=col, ls=l, label=(rf"$\eta={q['eta']:g}$" if q["d"] == 1 else rf"$d{{=}}10,b{{=}}4$"))
    d.set(xlabel=r"leak $\alpha$", ylabel=r"$\kappa$", ylim=(.8, 5.6)); d.legend(loc="upper left", ncol=2)
    q = ac["d1_b1_eta0.8"]; al = np.array(q["alpha"]); kv = np.array(q["kappa"]); e.plot(np.r_[-al[::-1], al], np.r_[kv[::-1], kv], color=CLS["leaky"], label="theory"); s = J("E3", "sims.json")
    for i, p in enumerate(s["alpha_pts"]): e.errorbar(p["alpha"], p["fit2"], yerr=p["se"], fmt="o", ms=4, color="k", mfc="none", label="simulated" if i == 0 else None)
    for i, p in enumerate(s["design"]): e.plot(p["alpha"], p["fit2"], "*", ms=6, color=CLS["linear"], label="designed" if i == 0 else None)
    e.axvline(.6436, color=".4", ls="--", lw=.8); e.text(.6, 1.6, r"$\alpha^\ast=0.644$", rotation=90, ha="right", va="bottom", fontsize=7.5)
    e.set(xlabel=r"leak $\alpha$", ylabel=r"$\kappa$ at $\eta=0.8$", ylim=(1.5, 2.3)); e.legend(loc="upper left")
    G = J("E3", "eta2.json")["grid"]; bb = np.logspace(0, math.log10(16), 60)
    for al, cl in ((0., CLS["relu"]), (.5, CLS["leaky"]), (1., CLS["linear"])):
        m2, m4 = (al**2 + 1) / 2, (al**4 + 1) / 2
        for D, l in ((1, "-"), (10, "--"), (50, ":")):
            g.loglog(bb, 2 * bb * m2 / ((D + 2) * m4 + (bb - 1) * m2**2), color=cl, ls=l, lw=.9); p = [z for z in G if z["alpha"] == al and z["d"] == D]
            g.plot([z["b"] for z in p], [z["eta2_calc"] for z in p], "o", ms=2.8, mfc="none", mew=.6, color=cl)
    g.set(xlabel=r"$b$", ylabel=r"$\eta_2$ ($\kappa=2$)"); ticks(g, "x", [1, 2, 4, 8, 16])
    g.legend([H(color="k", ls=l) for l in ("-", "--", ":")], [r"$d=1$", r"$d=10$", r"$d=50$"], loc="lower right")
    g.add_artist(g.get_legend()); g.legend([H(color=v) for v in cc.values()], ["ReLU", "Leaky 0.5", "Identity"], loc="upper left", ncol=2)
    g.set_ylim(.015, 25)
    finish(f, "fig_design", ax)


# ------------------------------------------------------------------------------------------------------------ 4. escape
def basin_data():
    import run_e9 as E9, report_e9 as R9, bcommon as B
    import make_figs_b as MB
    return E9, R9, MB


def escape():
    E9, R9, MB = basin_data(); Dd = R9.load()
    f, (a, b, c, d), lax = new(2.3, 4, legh=.30)
    od = [("relu", 1., "o"), ("relu", .8, "s"), ("relu", .6, "^"), ("gelu", .8, "v"), ("silu", .8, "D"), ("leaky0.5", .8, "P"), ("tanh", 1., "X"), ("softsign", 1., "*")]
    HA = []
    for x, eta, m in od:
        r = J("E4", f"{x}_eta{eta:g}.json"); fr, mn = np.array(r["frac"]), np.array(r["mean"]); lv = 2.**np.arange(len(fr)); co = CLS["leaky"] if x == "leaky0.5" else COL[x]
        ok = fr >= .99; cen = (fr < .99) & (fr >= .05)
        a.loglog(lv[ok], mn[ok], color=co, marker=m, ms=3.0, lw=.8); a.loglog(lv[cen], mn[cen], color=co, marker=m, ms=3.0, mfc="none", ls="")
        HA.append((H(color=co, marker=m, ms=3.2, lw=.8), rf"{LAB[x]}, $\eta{{=}}{eta:g}$"))
        if "slope5" in r:
            b.errorbar(r["kappa_th"], r["slope5"], yerr=r["slope5_se"], fmt=m, ms=4, color=co, mfc="none", lw=.7); b.errorbar(r["kappa_th"], r["slope3"], yerr=r["slope3_se"], fmt=m, ms=4, color=co, lw=.7)
    a.set(xlabel=r"radius $r$", ylabel=r"mean escape time $\mathbb{E}\tau_r$", xlim=(.8, 1e5), ylim=(3, 1e9)); dec(a, "x", [0, 2, 4]); dec(a, "y", [1, 3, 5, 7, 9])
    b.plot([1, 2.7], [1, 2.7], "k-", lw=.6, zorder=0)
    b.set(xlabel=r"predicted $\kappa$", ylabel=r"fitted slope of $\log\mathbb{E}\tau_r$", xlim=(1, 2.7), ylim=(1, 2.7)); ticks(b, "x", [1, 1.5, 2, 2.5]); ticks(b, "y", [1, 1.5, 2, 2.5])
    b.legend([H(ls="", marker="o", color="k", ms=3.8), H(ls="", marker="o", color="k", mfc="none", ms=3.8)], ["largest 3", "largest 5"], loc="upper left", handlelength=.8, borderaxespad=.1)
    # (c) landscape
    W_ = np.linspace(-4.6, 2.9, 1501); L = E9.landscape("relu", W_)
    c.plot(W_, L, color="k", lw=1.0)
    for seed in range(100_000):
        w = MB.traj(0.2, E9.VS, 400, seed); j = np.nonzero(w < -.2)[0]
        if len(j) and 60 < j[0] < 300 and (w[j[0]:] < -.2).all(): break
    ww = w[max(j[0] - 60, 0):min(j[0] + 60, len(w))]
    c.plot(ww, np.interp(ww, W_, L), "-", color="#d55e00", lw=.4, alpha=.6)
    s = c.scatter(ww, np.interp(ww, W_, L), c=np.arange(len(ww)), cmap="viridis", s=5, zorder=3, linewidths=0)
    cax = c.inset_axes([.26, .83, .46, .04]); cb = f.colorbar(s, cax=cax, orientation="horizontal"); cb.set_ticks([0, 60, 120]); cax.tick_params(labelsize=7, length=2, pad=1); cax.set_title("step", fontsize=7, pad=1)
    c.set(xlabel=r"$w$", ylabel="population loss", ylim=(.4, 2.7), xlim=(-4.6, 2.9)); ticks(c, "x", [-4, -2, 0, 2]); ticks(c, "y", [.5, 1, 1.5, 2])
    c.annotate("flat", (-2, .56), (-2.6, 1.15), ha="center", fontsize=7, arrowprops=dict(arrowstyle="-", lw=.4))
    c.annotate("sharp", (1, .56), (1.2, 1.15), ha="center", fontsize=7, arrowprops=dict(arrowstyle="-", lw=.4))
    # (d) exit time vs 1/eta
    col = {"relu": COL["relu"], "gelu": COL["gelu"], "silu": COL["softplus"], "sat8": "#cc79a7", "sat4": "#a0477e", "sat2": "#5e1f43"}
    mk = {"relu": "o", "gelu": "s", "silu": "^", "sat8": "v", "sat4": "D", "sat2": "X"}
    lab = {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU", "sat8": r"sat. $T{=}8$", "sat4": r"sat. $T{=}4$", "sat2": r"sat. $T{=}2$"}
    etas = sorted({k[1] for k in Dd if k[2] == E9.VS}); cap = 3e10; HD = []
    for act in ("relu", "gelu", "silu", "sat8", "sat4", "sat2"):
        r = [(e, Dd[(act, e, E9.VS)]) for e in etas if (act, e, E9.VS) in Dd]
        ok = [(1 / e, q["sharp"]) for e, q in r if math.isfinite(q["sharp"])]; no = [1 / e for e, q in r if not math.isfinite(q["sharp"])]
        if ok: d.semilogy(*zip(*ok), marker=mk[act], ms=2.8, lw=.8, color=col[act])
        if no: d.semilogy(no, [cap * {"sat8": 1, "sat4": 2.6, "sat2": 6.8}.get(act, 1)] * len(no), ls="", marker=r"$\uparrow$", ms=3.6, color=col[act])
        HD.append((H(color=col[act], marker=mk[act], ms=3.2, lw=.8), lab[act]))
    d.set(xlabel=r"$1/\eta$", ylabel="mean exit time, sharp basin", ylim=(5, 1e12)); ticks(d, "x", [2, 4, 6, 8, 10]); dec(d, "y", [2, 6, 10])
    HD.append((H(ls="", marker=r"$\uparrow$", color="k", ms=4), r"no exit in $3{\cdot}10^{10}$ steps"))
    n = len(HA); nc = 4
    l1 = lax.legend(*zip(*HA), loc="center left", ncol=nc, handlelength=1.0, columnspacing=.5, handletextpad=.3, bbox_to_anchor=(-.005, .5), title=None)
    lax.add_artist(l1)
    lax.legend(*zip(*HD), loc="center right", ncol=4, handlelength=1.0, columnspacing=.5, handletextpad=.3, bbox_to_anchor=(1.005, .5))
    finish(f, "fig_escape", (a, b, c, d))


# ------------------------------------------------------------------------------------------------------------ 5. range
def deep_data():
    import wean as wa, westat as ws, wesim as w, run_we_all as rw
    D = w.EXP / "results" / "E1"; EB = json.loads((D / "etas_B.json").read_text())

    def direct_path(act, d, ik):
        b, eta = (8, EB["d50_b8_lam0"][ik]) if d == 50 else (4, EB["d10_b4_lam0"][ik])
        return D / f"{act}_d{d}_b{b}_eta{eta:.6g}_lam0_default_tn1_vs0.5.json"

    def load_we(act, d, k):
        name = f"{act}_d{d}_b{8 if d == 50 else 4}_{k}"; Sh, recs = wa.gather(name, (1, 2))
        if Sh is None: return None
        c = rw.CASES[name]["chain"]; kap = wa.kappa_th(c["act"], c["d"], c["b"], c["eta"]); tc = wa.tcap_of(recs)
        return dict(kap=kap, recs=recs, la=wa.local_analysis(Sh, kap, tcap=tc), las=wa.local_analysis(Sh, kap, tcap=tc, shape_only=True))
    return wa, ws, direct_path, load_we


def rng():
    wa, ws, direct_path, load_we = deep_data()
    f, (a, b, c, d), lax = new(2.2, 4, legh=.30)
    s = J("E5", "summary.json"); kap = s["kappa_identity"]; T = [r["T"] for r in s["rows"] if r["T"]]; cm = plt.get_cmap("Blues"); HT = []
    for i, t in enumerate(T + [None]):
        E, S, n = sv(rec("E5", "identity" if t is None else f"temp{t:g}", lam=.5, teach="tanh")); m = (n >= 100) & (E > .3); co = CLS["linear"] if t is None else cm(.35 + .65 * i / 6)
        a.loglog(E[m], S[m], color=co, lw=1.3 if t is None else .9)
        if t in (1, 30, 1000, None): HT.append((H(color=co, lw=1.3 if t is None else .9), "Identity" if t is None else rf"$T{{=}}{t}$"))
    a.set(xlabel=r"$t$", ylabel=r"$\mathbb{P}(|W|>t)$", xlim=(.3, 1e6), ylim=(1e-9, 2)); dec(a, "x", [0, 3, 6]); dec(a, "y", [-8, -4, 0])
    P = list(s["rows"][0]["moments"]); mk = "osD^v"; gr = [CLS["relu"], "#3a94c9", "k", "#e08a4a", CLS["linear"]]
    for p, m, co in zip(P, mk, gr):
        b.loglog(T, [r["moments"][p][0] for r in s["rows"] if r["T"]], marker=m, ms=3, lw=.9, color=co, label=r"$p=\kappa$" if abs(float(p) - kap) < 1e-3 else rf"$p={float(p):g}$")
    b.set(xlabel=r"$T$", ylabel=r"$\mathbb{E}|W|^p$", ylim=(.35, 3000)); dec(b, "x", [0, 1, 2, 3]); dec(b, "y", [0, 1, 2, 3])
    b.legend(loc="upper left", handlelength=1.3, borderaxespad=.1, labelspacing=.1)
    ACT4 = ["relu", "gelu", "silu", "softplus"]; ACTS = ACT4 + ["leaky0.5"]
    for act in ACT4:
        r = load_we(act, 50, "k1.2")
        if r is None: continue
        la = r["la"]; ok = la["ok"]
        c.loglog(la["t"][ok], la["S"][ok], color=COL[act], ls="-", lw=1.0, zorder=3)
        okx = r["las"]["ok"] & (la["t"] > la["t"][ok].max()) & (la["t"] <= wa.tcap_of(r["recs"]))
        if la["t"][ok].max() < 20 and okx.any(): c.loglog(la["t"][okx], la["S"][okx], color=COL[act], ls=(0, (2, 1.5)), lw=.8, zorder=2)
        Sd, tail, n, dd = wa.direct_surv(direct_path(act, 50, 0)); okd = (tail >= 100) & (Sd > 0) & (ws.E > 1.0); sel = np.nonzero(okd)[0][::3]
        c.loglog(ws.E[sel], Sd[sel], ls="none", marker="o", ms=1.4, mfc="none", mec="k", mew=.4, zorder=4)
        jg = ws.at(3e5); tg = np.array([2e2, 1e6]); c.loglog(tg, la["S"][jg] * 4 * (tg / ws.E[jg]) ** (-r["kap"]), color="0.45", ls=(0, (4, 2)), lw=.6, zorder=1)
    c.set(xlabel=r"$t$", ylabel=r"$\mathbb{P}(|W|>t)$", xlim=(1, 2e6), ylim=(1e-36, 3)); dec(c, "x", [0, 3, 6]); dec(c, "y", [-32, -16, 0])
    for k in ("k1.2", "k2.0"):
        for act in ACTS:
            r = load_we(act, 50, k)
            if r is None: continue
            la = r["la"]; ok = la["ok"] & (la["t"] >= 1.6)
            if la["tmax"] < 20: la = r["las"]; ok = la["ok"] & (la["t"] >= 1.6)
            d.loglog(la["t"][ok], la["k"][ok], color=COL[act], ls=LS.get(act, "-"), lw=1.0 if k == "k1.2" else .6, alpha=1 if k == "k1.2" else .8)
    for kv in (1.2, 2.0, 15.15): d.axhline(kv, color="k", lw=.5, ls=(0, (2, 2)))
    d.set(xlabel=r"$t$", ylabel=r"local slope", xlim=(1.5, 1e6), ylim=(.8, 45)); ticks(d, "y", [1, 2, 5, 15]); dec(d, "x", [0, 3, 6]); d.minorticks_off()
    hs = HT + [(H(color=COL[x], ls=LS.get(x, "-")), LAB[x]) for x in ACTS]
    hs += [(H(ls="none", marker="o", ms=2.2, mfc="none", mec="k", mew=.4), "direct (c)"), (H(color="0.45", ls=(0, (4, 2)), lw=.6), r"slope $-\kappa$ (c)"),
           (H(color=COL["softplus"], ls=(0, (2, 1.5)), lw=.8), "shape only (c)"), (H(color="k", lw=.5, ls=(0, (2, 2))), r"predicted $\kappa$ (d)"),
           (H(color="k", lw=1.0), r"$\kappa{=}1.2$ (d)"), (H(color="k", lw=.6), r"$\kappa{=}2$ (d)")]
    nc = (len(hs) + 1) // 2; hs += [(H(ls=""), "")] * (2 * nc - len(hs)); order = [i for c_ in range(nc) for i in (c_, c_ + nc)]
    lax.legend([hs[i][0] for i in order], [hs[i][1] for i in order], loc="center", ncol=nc, handlelength=1.3, columnspacing=.6, handletextpad=.3)
    finish(f, "fig_range", (a, b, c, d))


if __name__ == "__main__":
    for w_ in sys.argv[1:] or ["tails", "trichotomy", "design", "escape", "rng"]:
        globals()[{"range": "rng"}.get(w_, w_)]()

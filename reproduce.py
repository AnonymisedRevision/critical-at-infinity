"""One entry point for everything in this repository.

    python reproduce.py list                  map: figure/table -> script -> stored results -> run time
    python reproduce.py paper                 rebuild all figures and tables from the stored raw results (CPU, minutes) into output/
    python reproduce.py check                 same, then compare the tables with the stored ones (identical / different)
    python reproduce.py quick                 short re-simulation of the central claims (about 10 min on a GPU, CPU: reduced budget)
    python reproduce.py full <name> [--out D] rerun one experiment from scratch into a NEW folder (default rerun/<name>)

Experiment names: gaussian, data, constants, deep, rare_events.  Stored results are never overwritten: every script reads and
writes through the environment variable RESULTS_ROOT (see experiments/lib/repo_paths.py).  Works from any directory.
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
EXPS = REPO / "experiments"
PY = sys.executable

# (kind, what, file, script, stored results, approximate run time of the original experiment, number in the paper)
ITEMS = [
    ("table", "measured and predicted index, 12 activations, Gaussian inputs", "tab_e1_main.tex", "gaussian/make_tables.py", "gaussian/results/E1", "GPU, about 1 h", "Table II"),
    ("table", "other dimensions, batch sizes and weight decays", "tab_e1_grid.tex", "gaussian/make_tables.py", "gaussian/results/E1", "GPU, about 1 h", "Table S2"),
    ("table", "the labels do not change the index", "tab_e1_nuisance.tex", "gaussian/make_tables.py", "gaussian/results/E1", "GPU, about 1 h", "Table S3"),
    ("table", "explosion of supercritical activations", "tab_e2_explosion.tex", "gaussian/make_tables.py", "gaussian/results/E2", "GPU, 6 min", "Table S6"),
    ("table", "quantiles and local slopes of the tails", "tab_e2_tails.tex", "gaussian/make_tables.py", "gaussian/results/E2", "GPU, 6 min", "not in the paper"),
    ("table", "tail-index programming", "tab_e3_design.tex", "gaussian/make_tables.py", "gaussian/results/E3", "GPU, 1 min", "Table S7"),
    ("table", "exponent of the mean escape time", "tab_e4_escape.tex", "gaussian/make_tables.py", "gaussian/results/E4", "GPU, 17 min", "Table S8"),
    ("table", "constant of the power law", "tab_constants.tex", "constants/verify.py --report", "constants/results_c.json", "CPU, 30 min (7 processes)", "Table S5"),
    ("table", "universality for arbitrary data (one unit)", "tab_e6a.tex", "data/report_e6a.py", "data/results/e6a", "GPU, 35 min", "Table S10"),
    ("table", "two-layer networks", "tab_e6b.tex", "data/report_e6b.py", "data/results/e6b", "GPU, 45 min", "Table S11"),
    ("table", "counting rule for deeper networks", "tab_e7.tex", "data/report_e7.py", "data/results/e7", "GPU, 25 min", "Table S14"),
    ("table", "exit from a sharp minimum", "tab_e9.tex", "data/report_e9.py", "data/results/e9.json", "GPU, 10 min", "Table S9"),
    ("table", "learning-rate limits predicted from unlabeled inputs", "tab_e10.tex", "data/report_e10_fine.py", "data/results/e10_fine", "GPU, about 25 min", "Table S12"),
    ("table", "largest learning rate of deep networks", "tab_d_lr.tex", "deep/make_tab_lr.py", "deep/runs/d1", "GPU, about 1.5 h", "Table III"),
    ("table", "tail index of the weight fluctuations in deep networks", "tab_d_alpha.tex", "deep/make_tab_extra.py", "deep/runs/d1", "GPU, about 25 min", "Table S13"),
    ("table", "memorized wrong labels", "tab_d_noise.tex", "deep/make_tab_extra.py", "deep/runs/d2", "GPU, about 25 min", "Table S15"),
    ("table", "rare-event simulation of the deep tail", "tab_w_deep_body.tex", "rare_events/make_tab.py", "rare_events/results/we", "GPU, about 3 h", "Table S4"),
    ("figure", "universality of the tail", "fig_tails", "figures/make_figures.py tails", "gaussian/results/E1", "CPU, seconds", "Fig. 2"),
    ("figure", "range of the power law", "fig_range", "figures/make_figures.py range", "gaussian/results/E5 and rare_events/results", "CPU, seconds", "Fig. 3"),
    ("figure", "the trichotomy", "fig_trichotomy", "figures/make_figures.py trichotomy", "gaussian/results/E2", "CPU, seconds", "Fig. 4"),
    ("figure", "design space of the tail index", "fig_design", "figures/make_figures.py design", "gaussian/results/E3", "CPU, seconds", "Fig. 5"),
    ("figure", "escape times and sharp minima", "fig_escape", "figures/make_figures.py escape", "gaussian/results/E4 and data/results/e9.json", "CPU, seconds", "Fig. 6"),
    ("figure", "universality beyond Gaussian data", "fig_b_universality", "data/make_figs_b.py universality", "data/results/e6a", "CPU, seconds", "Fig. 7"),
    ("figure", "counting rule", "fig_b_count", "data/make_figs_b.py degree", "data/results/e7", "CPU, seconds", "Fig. 8"),
    ("figure", "learning-rate limits predicted from unlabeled inputs", "fig_b_lr", "data/report_e10_fine.py", "data/results/e10_fine", "CPU, seconds", "Fig. 9"),
]

# CPU-only steps of `paper` (script relative to experiments/ or repo, arguments)
PAPER_STEPS = [
    ("experiments/gaussian/make_tables.py", []),
    ("experiments/constants/verify.py", ["--report"]),
    ("experiments/data/report_e6a.py", []),
    ("experiments/data/report_e6b.py", []),
    ("experiments/data/report_e7.py", []),
    ("experiments/data/report_e9.py", []),
    ("experiments/data/report_e10_fine.py", []),
    ("experiments/data/make_figs_b.py", ["universality", "degree"]),
    ("experiments/deep/make_tab_lr.py", []),
    ("experiments/deep/make_tab_extra.py", []),
    ("experiments/rare_events/make_tab.py", []),
    ("figures/make_figures.py", []),
]

# `full <name>`: steps in order (script, args).  GPU is needed except for `constants`.
FULL = {
    "gaussian": [("run_validate.py", []), ("run_e1.py", []), ("run_e1_extra.py", []), ("run_e2.py", []), ("run_e3.py", ["theory"]),
                 ("theory_extra.py", []), ("iso_kappa.py", []), ("run_e4.py", []), ("run_e5.py", []), ("run_e3.py", ["sim"]),
                 ("make_tables.py", [])],
    "data": [("run_valid.py", []), ("run_e6a.py", ["predict"]), ("run_e6a.py", ["simulate"]), ("run_e6a.py", ["f64"]),
             ("run_e6a.py", ["labels"]), ("run_e6a.py", ["report"]), ("run_e6b.py", ["predict"]), ("run_e6b.py", ["simulate"]),
             ("run_e6b.py", ["report"]), ("run_e7.py", ["exponents"]), ("run_e7.py", ["predict"]), ("run_e7.py", ["tails"]),
             ("run_e7.py", ["diverge"]), ("run_e7.py", ["report"]), ("run_e9.py", ["run"]), ("run_e9.py", ["report"]),
             ("e10.py", ["predict"]), ("e10.py", ["measure"]), ("e10.py", ["suppl"]), ("e10_fine.py", []),
             ("e10_radius.py", []), ("e10_long.py", []), ("report_e10_fine.py", []), ("make_figs_b.py", ["universality", "degree"])],
    "constants": [("verify.py", [])],
    "deep": [("run_d1.py", []), ("d2.py", ["--lrs", "0.001,0.002,0.004,0.008", "--epochs", "60", "--seeds", "0,1,2", "--eval_every", "2"]),
             ("make_tab_lr.py", []), ("make_tab_extra.py", [])],
    "rare_events": [("run_we_all.py", []), ("run_noise.py", []), ("summarize_we.py", []), ("summarize_noise.py", []),
                    ("val_report.py", []), ("make_tab.py", []), ("make_w_deep.py", [])],
}
# stored items an experiment needs from the stored results of ANOTHER experiment are read from the repository (read only)


def run(script, args, env, cwd=None, quiet=False):
    cmd = [PY, "-u", str(script)] + list(args)
    print("  $", " ".join(str(c) for c in cmd[1:]), flush=True)
    t = time.time()
    if quiet:
        r = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        txt = r.stdout.decode("utf-8", "replace")
        if r.returncode:
            print(chr(10).join(txt.splitlines()[-25:]))
    else:
        r = subprocess.run(cmd, env=env, cwd=cwd)
    print(f"    exit {r.returncode}  [{time.time() - t:.0f}s]", flush=True)
    return r.returncode


def cmd_list(_):
    print(f"{'kind':7s} {'what':58s} {'file':24s} {'script':40s} {'stored results':28s} {'original run time':24s} number in the paper")
    for k, w, f, s, r, t, n in ITEMS:
        print(f"{k:7s} {w:58s} {f:24s} {s:40s} {r:28s} {t:24s} {n}")


def paper_env(out):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               RESULTS_ROOT=str(out / "work"), TABS_OUT=str(out / "tables"), FIGS_OUT=str(out / "figures"))
    return env


def cmd_paper(args):
    out = REPO / "output"
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    for d in EXPS.iterdir():
        if d.is_dir() and d.name != "lib":     # work on a copy: report scripts write summaries next to the results
            shutil.copytree(d, work / d.name, ignore=shutil.ignore_patterns("*.py", "__pycache__", "tables"))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    env = paper_env(out)
    bad = 0
    for s, a in PAPER_STEPS:
        bad += run(REPO / s, a, env, quiet=True) != 0
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nTables in {out / 'tables'}, figures in {out / 'figures'}" + (f"   ({bad} step(s) failed)" if bad else ""))
    return bad


def cmd_check(args):
    bad = cmd_paper(args)
    out = REPO / "output" / "tables"
    same = diff = miss = 0
    for p in sorted(EXPS.glob("*/tables/*.tex")):
        q = out / p.name
        if not q.exists():
            print(f"missing    {p.name}")
            miss += 1
        elif filecmp.cmp(p, q, shallow=False):
            print(f"identical  {p.name}")
            same += 1
        else:
            print(f"different  {p.name}")
            diff += 1
    print(f"\n{same} identical, {diff} different, {miss} missing")
    return int(bool(bad or diff or miss))


def cmd_quick(args):
    import torch
    sys.path.insert(0, str(REPO))
    import quickstart as qs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        budget = dict(chains=2 ** 21, burn=500, snaps=120, gap=50)
    else:
        budget = dict(chains=2 ** 15, burn=300, snaps=10, gap=40)
    print(f"device {dev}; budget {budget}.  Setting: d = 1, b = 1, eta = 0.8, label noise only.")
    print("The predicted index is Algorithm 1 (deterministic); the measured one is the Hill estimate of a fresh simulation.\n")
    cases = ["relu", "gelu", "silu", "leaky0.5", "identity", "tanh"]
    rows = [qs.run(a, 0.8, 1, 1, seed=1, device=dev, **{"chains": budget["chains"], "burn": budget["burn"], "snaps": budget["snaps"], "gap": budget["gap"]}) for a in cases]
    print("\nsummary")
    ok = True
    for r in rows:
        if r["pred"] is None:
            print(f"  {r['act']:10s} tanh-type: no power law, as predicted" if r["est"] is None or r["est"][0] > 6 else f"  {r['act']:10s} UNEXPECTED heavy tail")
            continue
        e = r["est"]
        rel = abs(e[0] / r["pred"] - 1) if e else float("nan")
        print(f"  {r['act']:10s} predicted {r['pred']:.3f}  measured {e[0]:.3f}  relative difference {100 * rel:.1f}%")
        ok &= rel < 0.15
    print("agreement within 15%:", "yes" if ok else "NO (small CPU budget? rerun with more chains)")
    return 0 if ok else 1


def cmd_full(args):
    name = args.name
    if name not in FULL:
        sys.exit(f"unknown experiment {name!r}; choose from {', '.join(FULL)}")
    out = Path(args.out) if args.out else REPO / "rerun" / name
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; choose another --out (stored results are never overwritten)")
    root = out / "_root"
    (root / name).mkdir(parents=True)
    # cross-experiment inputs are read from the repository; own results go to the new folder
    env = dict(os.environ, RESULTS_ROOT=str(root), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    if name == "constants":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if name == "constants":   # quick re-run uses a small flag set unless --complete is given
        steps = [("verify.py", [] if args.complete else ["--quick"])]
    else:
        steps = FULL[name]
    if args.only:
        keep = set(args.only.split(","))
        steps = [(s, a) for s, a in steps if s in keep]
        if not steps:
            sys.exit(f"--only: none of {sorted(keep)} is a step of {name}")
    t0 = time.time()
    for s, a in steps:
        if run(EXPS / name / s, a, env) != 0:
            print("step failed; stopping")
            return 1
    print(f"\ndone in {time.time() - t0:.0f}s; results in {root / name}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("list", cmd_list), ("paper", cmd_paper), ("check", cmd_check), ("quick", cmd_quick)):
        sp.add_parser(n).set_defaults(f=f)
    p = sp.add_parser("full")
    p.add_argument("name")
    p.add_argument("--out", default=None, help="new results folder (default rerun/<name>)")
    p.add_argument("--only", default=None, help="comma-separated script names: run only these steps, e.g. run_e5.py")
    p.add_argument("--complete", action="store_true", help="constants only: the long version instead of the smoke test")
    p.set_defaults(f=cmd_full)
    a = ap.parse_args()
    sys.exit(a.f(a) or 0)


if __name__ == "__main__":
    main()

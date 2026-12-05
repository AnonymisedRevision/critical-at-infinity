"""Where things live.  Every experiment script gets its folders from here.

DATASETS_DIR   raw data sets (default: <repo>/datasets; filled by experiments/get_data.py)
RESULTS_ROOT   if set, results of experiment <name> are read from and written to $RESULTS_ROOT/<name>/ (when that folder
               exists); otherwise the stored results inside experiments/<name>/ are used.  Used by `reproduce.py full`
               so that stored results are never overwritten, and by `reproduce.py paper` to work on a copy.
TABS_OUT       if set, LaTeX tables are written there (all experiments into one folder)
FIGS_OUT       if set, figures are written there
"""
import os
from pathlib import Path

LIB = Path(__file__).resolve().parent
EXPERIMENTS = LIB.parent
REPO = EXPERIMENTS.parent


def datasets_dir():
    return Path(os.environ.get("DATASETS_DIR", REPO / "datasets"))


def _name(exp):
    return Path(exp).name


def base(exp):
    """Folder that holds results/, runs/, logs/ of experiment `exp` (a folder or its name)."""
    r = os.environ.get("RESULTS_ROOT")
    if r:
        p = Path(r) / _name(exp)
        if p.exists():
            return p
    return EXPERIMENTS / _name(exp)


def tabs(exp):
    p = Path(os.environ["TABS_OUT"]) if os.environ.get("TABS_OUT") else base(exp) / "tables"
    p.mkdir(parents=True, exist_ok=True)
    return p


def figs(exp):
    if os.environ.get("FIGS_OUT"):
        p = Path(os.environ["FIGS_OUT"])
    elif _name(exp) in ("figures", "lib"):
        p = REPO / "figures"
    else:
        p = base(exp) / "figs"
    p.mkdir(parents=True, exist_ok=True)
    return p

"""Figure style for IEEEtran two-column: exact widths (no tight bbox, so no rescaling), all text >= 7 pt, STIX serif, embedded
TrueType fonts. ONE hue per universality class (validated colour-blind-safe palette); line style / shade = activation."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SINGLE, DOUBLE = 3.5, 7.16

# Saved figures carry no creation time, creator or producer string (files are byte-reproducible and anonymous).
from matplotlib.figure import Figure as _Fig
_orig_savefig = _Fig.savefig


def _savefig(self, fname, *a, **k):
    s = str(fname).lower()
    md = dict(k.get("metadata") or {})
    if s.endswith(".pdf"):
        md.update({"CreationDate": None, "Creator": None, "Producer": None})
    elif s.endswith(".png"):
        md.update({"Software": None})
    k["metadata"] = md
    return _orig_savefig(self, fname, *a, **k)


_Fig.savefig = _savefig
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.3, "ytick.minor.width": 0.3,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.labelspacing": 0.2, "legend.columnspacing": 1.0,
    "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "figure.constrained_layout.use": True})
CLS = {"relu": "#0072b2", "leaky": "#009e73", "linear": "#d55e00", "selu": "#7b3fa0", "sub": "#cc79a7", "super": "#8c510a"}
CLSLAB = {"relu": r"ReLU class $(0,1)$", "leaky": r"leaky $(\alpha,1)$", "linear": r"linear $(\pm1,1)$", "selu": r"SELU $(0,1.05)$"}
COL = {"relu": "#003f63", "gelu": "#0072b2", "silu": "#3a94c9", "softplus": "#7fbfe3", "elu": "#005b8f", "mish": "#5aa9d6",
       "hardswish": "#1f84bd", "leaky0.2": "#4fc3a1", "leaky0.5": "#009e73", "identity": "#d55e00", "abs": "#f0a060", "selu": "#7b3fa0",
       "tanh": "#8f3f6b", "sigmoid": "#b85a90", "softsign": "#cc79a7", "sp0.5": "#5e1f43", "sp0.75": "#d891b8", "sp0.9": "#e5a9c9",
       "zabsz": "#8c510a", "sq": "#8c510a", "repu2": "#c98a45", "sp1.5": "#4d2c05"}
LS = {"relu": "-", "gelu": "--", "silu": "-.", "softplus": ":", "elu": (0, (5, 1)), "mish": (0, (3, 1, 1, 1, 1, 1)), "hardswish": (0, (1, 1)),
      "leaky0.5": "-", "identity": "-", "tanh": "-", "sigmoid": "--", "softsign": "-.", "sp0.5": ":", "sp0.75": (0, (5, 1)), "sp0.9": (0, (3, 1, 1, 1))}
LAB = {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU", "softplus": "Softplus", "elu": "ELU", "mish": "Mish", "hardswish": "Hardswish",
       "leaky0.2": "Leaky 0.2", "leaky0.5": "Leaky 0.5", "identity": "Identity", "abs": r"$|z|$", "selu": "SELU", "tanh": "tanh",
       "sigmoid": "sigmoid", "softsign": "softsign", "sp0.5": r"sp$_{0.5}$", "sp0.75": r"sp$_{0.75}$", "sp0.9": r"sp$_{0.9}$",
       "zabsz": r"$z|z|$", "sq": r"$z^2$", "repu2": r"RePU$_2$", "sp1.5": r"sp$_{1.5}$"}


def panel(ax, s):
    ax.set_title(s, loc="left", fontsize=8, fontweight="bold", pad=3)


def save(fig, name):
    import repo_paths
    d = str(repo_paths.figs(os.path.dirname(os.path.abspath(__file__))))
    fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(d, name + ".png"), dpi=220)
    plt.close(fig)

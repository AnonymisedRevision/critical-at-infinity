"""Quick start: simulate SGD on one unit, estimate the tail index of the weights, compare with Algorithm 1.

    python quickstart.py --activation gelu
    python quickstart.py --activation relu --eta 0.6 --batch 4 --dim 10
    python quickstart.py --activation tanh            (no power law)

Model: w in R^d, inputs x ~ N(0, I_d), label y = noise (the tail does not depend on the labels), loss (s(w.x) - y)^2 / 2,
mini-batch SGD with constant learning rate.  N independent chains are run in parallel; after a burn-in, |w| is recorded every
`gap` steps and the tail index is estimated with the Hill estimator on the largest 0.1 % of the pooled values.
Pure PyTorch, runs on CPU or GPU.  The estimate is approximate (statistical error about 3-5 % with the default budget).
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

# activation: (function, slope at -infinity, slope at +infinity); None slopes mean s s'/z -> 0 (no power law)
ACTIVATIONS = {
    "relu": (F.relu, 0.0, 1.0),
    "gelu": (F.gelu, 0.0, 1.0),
    "silu": (F.silu, 0.0, 1.0),
    "softplus": (F.softplus, 0.0, 1.0),
    "elu": (F.elu, 0.0, 1.0),
    "leaky0.5": (lambda z: F.leaky_relu(z, 0.5), 0.5, 1.0),
    "leaky0.2": (lambda z: F.leaky_relu(z, 0.2), 0.2, 1.0),
    "identity": (lambda z: z, 1.0, 1.0),
    "tanh": (torch.tanh, None, None),
}


def simulate(act, eta=0.8, batch=1, dim=1, chains=2 ** 17, burn=300, snaps=20, gap=40, noise=0.5, seed=0, device="cpu"):
    """Returns the pooled |w| values (one per chain and snapshot), or None if the chains blew up."""
    s = ACTIVATIONS[act][0]
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(chains, dim, device=device, generator=g) / math.sqrt(dim)
    out = []
    for t in range(burn + snaps * gap):
        grad = torch.zeros_like(w)
        for _ in range(batch):
            x = torch.randn(chains, dim, device=device, generator=g)
            z = (w * x).sum(1).requires_grad_(True)
            y = s(z)
            dz, = torch.autograd.grad(y.sum(), z)
            r = y.detach() - noise * torch.randn(chains, device=device, generator=g)
            grad += (r * dz)[:, None] * x
        w = w - eta / batch * grad
        if t >= burn and (t - burn) % gap == 0:
            n = w.norm(dim=1)
            if not torch.isfinite(n).all():
                return None
            out.append(n.cpu())
    return torch.cat(out)


def hill(x, frac=1e-3):
    """Hill estimator of the tail index from the largest `frac` of the sample; returns (kappa_hat, standard error)."""
    x = x[x > 0].double().sort(descending=True).values
    k = max(20, int(frac * len(x)))
    h = (torch.log(x[:k]) - torch.log(x[k])).mean().item()
    return 1.0 / h, 1.0 / h / math.sqrt(k)


def predict(act, eta, batch, dim):
    """Algorithm 1 (tailindex.kesten): kappa; None if the activation has no power law; 'unstable' if E log R >= 0."""
    am, ap = ACTIVATIONS[act][1:]
    if am is None:
        return None
    from tailindex import kesten
    r = kesten.kesten_index(am, ap, eta, 0.0, batch, dim)
    return r["kappa"] if r["stable"] else "unstable"


def run(act, eta, batch, dim, chains, burn, snaps, gap, seed, device, verbose=True):
    t0 = time.time()
    pred = predict(act, eta, batch, dim)
    w = simulate(act, eta, batch, dim, chains, burn, snaps, gap, seed=seed, device=device)
    est = None if w is None else hill(w)
    res = dict(act=act, eta=eta, pred=pred, est=est, seconds=time.time() - t0)
    if verbose:
        if pred is None:
            ps = "no power law"
        elif pred == "unstable":
            ps = "unstable"
        else:
            ps = f"{pred:.3f}"
        if est is None:
            ms = "diverged"
        else:
            ms = f"{est[0]:.3f} +- {est[1]:.3f}"
            if pred is None:
                ms += " (large, not a power-law index)"
        print(f"{act:10s} eta={eta:<5g} b={batch} d={dim}  predicted kappa: {ps:13s} measured (Hill): {ms:44s} [{res['seconds']:.0f}s]")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--activation", default="gelu", choices=sorted(ACTIVATIONS))
    ap.add_argument("--eta", type=float, default=0.8, help="learning rate")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dim", type=int, default=1, help="input dimension d")
    ap.add_argument("--chains", type=int, default=2 ** 17, help="number of independent SGD chains")
    ap.add_argument("--burn", type=int, default=300)
    ap.add_argument("--snapshots", type=int, default=20)
    ap.add_argument("--gap", type=int, default=40, help="steps between snapshots")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"device: {dev}")
    run(a.activation, a.eta, a.batch, a.dim, a.chains, a.burn, a.snapshots, a.gap, a.seed, dev)


if __name__ == "__main__":
    main()

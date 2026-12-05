"""Download every data set the experiments need into DATASETS_DIR (default: <repo>/datasets).

    python experiments/get_data.py              all data sets
    python experiments/get_data.py mnist ccpp   only some of them

Names: mnist, cifar10 (deep networks; need torchvision), sarcos, ccpp, kin8nm, airfoil (real-data experiments).
Layout produced (this is what the loaders expect):
    <DATASETS_DIR>/mnist.pt, cifar10.pt                 dict(xtr uint8, ytr, xte uint8, yte)
    <DATASETS_DIR>/e10/sarcos_inv.mat, sarcos_inv_test.mat
    <DATASETS_DIR>/e10/ccpp/CCPP/Folds5x2_pp.xlsx       (UCI id 294)
    <DATASETS_DIR>/e10/airfoil/airfoil_self_noise.dat    (UCI id 291)
    <DATASETS_DIR>/e10/openml/                           (kin8nm, OpenML data id 189, via scikit-learn)
The Gaussian-input experiments, constants and the rare-event simulation need no data.
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import repo_paths  # noqa: E402

ROOT = repo_paths.datasets_dir()
E10 = ROOT / "e10"
URLS = {
    "sarcos_inv.mat": "http://gaussianprocess.org/gpml/data/sarcos_inv.mat",
    "sarcos_inv_test.mat": "http://gaussianprocess.org/gpml/data/sarcos_inv_test.mat",
    "ccpp.zip": "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip",
    "airfoil.zip": "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip",
}


def fetch(name):
    out = E10 / name
    if not out.exists():
        E10.mkdir(parents=True, exist_ok=True)
        print("downloading", URLS[name])
        urllib.request.urlretrieve(URLS[name], out)
    return out


def sarcos():
    fetch("sarcos_inv.mat")
    fetch("sarcos_inv_test.mat")


def _unzip(zname, folder):
    z = fetch(zname)
    if not (E10 / folder).exists():
        zipfile.ZipFile(z).extractall(E10 / folder)


def ccpp():
    _unzip("ccpp.zip", "ccpp")          # contains CCPP/Folds5x2_pp.xlsx


def airfoil():
    _unzip("airfoil.zip", "airfoil")    # contains airfoil_self_noise.dat


def kin8nm():
    from sklearn.datasets import fetch_openml
    fetch_openml("kin8nm", version=1, as_frame=False, data_home=str(E10 / "openml"))


def _torchvision(name, cls):
    import numpy as np
    import torch
    import torchvision
    out = ROOT / f"{name}.pt"
    if out.exists():
        return
    raw = ROOT / "raw"
    tr = getattr(torchvision.datasets, cls)(str(raw), train=True, download=True)
    te = getattr(torchvision.datasets, cls)(str(raw), train=False, download=True)
    f = lambda ds: (torch.tensor(np.array(ds.data)).to(torch.uint8), torch.tensor(np.array(ds.targets)))
    (xtr, ytr), (xte, yte) = f(tr), f(te)
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte), out)
    print(name, tuple(xtr.shape), tuple(xte.shape))


def mnist():
    _torchvision("mnist", "MNIST")


def cifar10():
    _torchvision("cifar10", "CIFAR10")


ALL = dict(mnist=mnist, cifar10=cifar10, sarcos=sarcos, ccpp=ccpp, kin8nm=kin8nm, airfoil=airfoil)

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        if n not in ALL:
            sys.exit(f"unknown data set {n!r}; choose from {', '.join(ALL)}")
        print("==", n)
        ALL[n]()
    print("done; data in", ROOT)

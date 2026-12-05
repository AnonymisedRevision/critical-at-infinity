import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_frozen_predictions_match_their_hashes():
    res = REPO / "experiments/data/results"
    shas = sorted(res.glob("*.sha"))
    assert len(shas) >= 4
    for s in shas:
        js = s.with_suffix(".json")
        assert js.exists(), js
        want = s.read_text(encoding="utf-8").split()[0]
        assert hashlib.sha256(js.read_bytes()).hexdigest()[:16] == want, js.name


def test_deep_table_regenerates_identically(tmp_path):
    env = dict(os.environ, TABS_OUT=str(tmp_path), CUDA_VISIBLE_DEVICES="-1")
    env.pop("RESULTS_ROOT", None)
    for s in ("make_tab_lr.py", "make_tab_extra.py"):
        subprocess.run([sys.executable, str(REPO / "experiments/deep" / s)], env=env, check=True, stdout=subprocess.DEVNULL)
    for t in ("tab_d_lr.tex", "tab_d_alpha.tex", "tab_d_noise.tex"):
        assert (tmp_path / t).read_bytes() == (REPO / "experiments/deep/tables" / t).read_bytes(), t


def test_constants_table_regenerates_identically(tmp_path):
    env = dict(os.environ, TABS_OUT=str(tmp_path), CUDA_VISIBLE_DEVICES="-1")
    subprocess.run([sys.executable, str(REPO / "experiments/constants/verify.py"), "--report"], env=env, check=True,
                   stdout=subprocess.DEVNULL)
    assert (tmp_path / "tab_constants.tex").read_bytes() == (REPO / "experiments/constants/tables/tab_constants.tex").read_bytes()

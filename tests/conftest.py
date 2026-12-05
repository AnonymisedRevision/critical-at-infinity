import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # tests run on the CPU
sys.path[:0] = [str(REPO), str(REPO / "experiments" / "lib")]

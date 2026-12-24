"""Fresh-process checkpoint, inference and attribution measurements."""
import hashlib
import resource
import sys
from time import monotonic

start = monotonic()
import numpy as np
import torch
import torchvision
from src.model_loader import ROOT, SHA, load
from src.imaging import load_image
from src.explain import METHODS, predict, explain


def measure(stage):
    global start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak / (1024 if sys.platform == "linux" else 1024**2)
    print(f"{stage}: {monotonic()-start:.3f} s, process peak {mib:.1f} MiB", flush=True)
    start = monotonic()


measure("Imports")
if sys.platform == "linux":
    assert torch.version.cuda is None and torch.__version__ == "2.8.0+cpu"
    assert torchvision.__version__ == "0.23.0+cpu"
path = ROOT / "models/chex.pt"
mode = sys.argv[1]
if mode == "cold":
    assert not path.exists(), "Expected an empty checkpoint cache"
net = load()
assert next(net.parameters()).device.type == "cpu"
assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
print("Verified checkpoint", SHA)
measure("Download and load" if mode == "cold" else "Cached load")
x = load_image((ROOT / "assets/sample.jpeg").read_bytes()).tensor()
scores, elapsed = predict(net, x)
assert len(scores) == 11 and all(0 <= v <= 1 for v in scores.values())
print(f"CPU forward pass {elapsed:.4f} s")
measure("Sample preprocessing and prediction")
if mode != "cold":
    method = METHODS[int(mode)]
    a, _, delta = explain(net, x, "Effusion", method)
    assert a.shape == (224, 224) and np.isfinite(a).all() and np.ptp(a) > 0
    if method == METHODS[2]:
        assert np.isfinite(delta) and a.min() < 0 < a.max()
        print("16-step IG residual in logit units", delta)
    measure(method)

"""Characterise the fixed replacement and saliency representations without fitting."""

import cv2
import numpy as np
import pandas as pd

from src.explain import METHODS
from src.model_loader import LABELS, load

from .shared import D, dataset, frame

net = load()
folder = D / (D / "active").read_text()


def cells(a):
    return a.reshape(7, 32, 7, 32).mean((1, 3)).flatten()


rows = []
for i, (k, t) in enumerate(dataset()["pairs"]):
    x = frame(k).tensor()
    src = x.numpy()[0, 0]
    v = net.features(x).relu()[0].numpy()
    w = net.classifier.weight[LABELS[t]].numpy() / 49
    denominator = 2 * w**2 + w**3 * v.sum((1, 2))
    small = (denominator[w > 0] < 1e-6).mean()
    a = np.load(folder / f"{i}.npz")
    blur = cv2.GaussianBlur(src, (0, 0), 12)
    change = cells(abs(src - blur))
    for m in METHODS:
        z = a[m]
        pos = cells(z.astype(float).clip(0))
        top = np.argsort(-pos, kind="stable")[:10]
        rows.append(
            dict(
                method=m,
                top_change_ratio=change[top].mean() / change.mean(),
                zero_cells=sum(pos == 0),
                epsilon_share=small,
                negative_fraction=-z.clip(max=0).sum() / abs(z).sum(),
            )
        )
print(pd.DataFrame(rows).groupby("method").mean().to_string())

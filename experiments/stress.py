"""Post hoc numerical sensitivity and matched null experiments. Private output."""

import sys

import cv2
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients

from src.model_loader import LABELS, TABLE, load

from .shared import D, dataset, frame

net = load()
pairs = dataset()["pairs"]
cache = D / (D / "active").read_text()


def corr(a, b):
    return np.corrcoef(a.flatten(), b.flatten())[0, 1]


def rank(a):
    return np.argsort(
        -a.reshape(7, 32, 7, 32).mean((1, 3), dtype=float).flatten(), kind="stable"
    )


def ig():
    old = pd.read_csv(TABLE / "xai_raw_results.csv").dropna(subset=["delta"])
    for i in dict.fromkeys(
        list(old.loc[old.delta.abs().nlargest(3).index].pair - 1) + [0, 1, 2]
    ):
        k, t = pairs[i]
        x = frame(k).tensor()
        j = LABELS[t]
        ref = np.load(cache / f"{i}.npz")["Integrated Gradients"]
        zero = torch.zeros_like(x)
        blur = torch.from_numpy(cv2.GaussianBlur(x[0, 0].numpy(), (0, 0), 12))[
            None, None
        ]
        rows = []
        Z = {}
        for base, b in [("zero", zero), ("blur", blur)]:
            diff = (net(x) - net(b))[0, j].item()
            for n in [16, 32, 64, 128, 256] if base == "zero" else [64, 256]:
                a, d = IntegratedGradients(net).attribute(
                    x,
                    b,
                    target=j,
                    n_steps=n,
                    internal_batch_size=4,
                    return_convergence_delta=True,
                )
                a = a.numpy().squeeze()
                err = a.sum(dtype=float) - diff
                assert abs(err - d.item()) < 2e-5
                if base == "zero":
                    Z[n] = a
                if n == 16:
                    assert np.max(abs(ref - a)) < 1e-4
                p = a.clip(0)
                q = Z[n].clip(0)
                rows.append(
                    dict(
                        pair=i + 1,
                        base=base,
                        n=n,
                        logit_change=diff,
                        delta=d.item(),
                        error=err,
                        relative=abs(err / diff) if diff else np.nan,
                        r16=corr(a, ref),
                        rzero=corr(a, Z[n]),
                        positive_r=corr(p, q),
                        common10=len(set(rank(p)[:10]) & set(rank(q)[:10])),
                    )
                )
                print(i + 1, n, base, err, flush=True)
                pd.DataFrame(rows).to_csv(D / f"ig{i}.csv", index=False)


@torch.no_grad()
def random(neutral=False):
    curves = [
        pd.read_csv(TABLE / (s + "_results.csv")) for s in ["deletion", "insertion"]
    ]
    rows = []
    for i, (k, t) in enumerate(pairs):
        x = frame(k).tensor()
        j = LABELS[t]
        z = torch.from_numpy(cv2.GaussianBlur(x[0, 0].numpy(), (0, 0), 12))[None, None]
        if neutral:
            z = torch.zeros_like(x)
        maps = np.load(cache / f"{i}.npz")
        orders = {
            m: rank(maps[m].clip(0))
            for m in ["Grad-CAM", "Grad-CAM++", "Integrated Gradients"]
        }
        orders["signed"] = rank(maps["Integrated Gradients"])
        orders["Random"] = np.random.default_rng(412 + i).permutation(49)
        for seed in range(0 if neutral else 10):
            orders[str(seed)] = np.random.default_rng([8000 + seed, i]).permutation(49)
        for m, idx in orders.items():
            mask = (
                torch.from_numpy(np.argsort(idx).reshape(7, 7))
                .repeat_interleave(32, 0)
                .repeat_interleave(32, 1)[None, None]
                < torch.arange(0, 50, 7)[:, None, None, None]
            )
            batch = torch.cat([torch.where(mask, z, x), torch.where(mask, x, z)])
            scores = (
                torch.cat([net(a)[:, j].sigmoid() for a in batch.split(4)])
                .reshape(2, 8)
                .numpy()
            )
            for c, y, kind in zip(curves, scores, ["deletion", "insertion"]):
                if m != "signed" and not m.isdigit() and (not neutral or i < 3):
                    v = c[
                        (c.pair == i + 1)
                        & (c.method == m)
                        & (c.baseline == ("zero" if neutral else "blur"))
                    ].score
                    np.testing.assert_allclose(y, v, atol=1e-5)
                rows.append(
                    dict(
                        pair=i + 1,
                        method=m,
                        metric=kind,
                        auc=np.trapezoid(y.astype(float), dx=1 / 7),
                        start=y[0],
                        end=y[-1],
                    )
                )
        print(i + 1, flush=True)
        pd.DataFrame(rows).to_csv(
            D / ("neutral.csv" if neutral else "controls.csv"), index=False
        )


if __name__ == "__main__":
    if sys.argv[1] == "neutral":
        random(True)
    elif sys.argv[1] == "random":
        random()
    elif sys.argv[1] == "ig":
        ig()
    else:
        raise ValueError("Expected ig, random or neutral")

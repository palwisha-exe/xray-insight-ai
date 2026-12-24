"""Rebuild labels from source rows and discrimination from tied score groups."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = Path("data/external")
T = Path("results/tables")
d = json.loads((D / "private.json").read_text())
r = pq.read_table(
    D / "test.parquet", columns=["patient_id", "view_position", "label_names"]
).to_pylist()
assert len(r) == 2560 and all(
    v["patient_id"] != None
    and v["view_position"] in ("AP", "PA")
    and v["label_names"] != None
    for v in r
)
first = {}
for i in np.random.default_rng(412).permutation(len(r)):
    first.setdefault(r[i]["patient_id"], i)
assert list(first.values()) == [d["records"][k]["row"] for k in d["classification"]]
assert len({d["records"][k]["pid"] for k, t in d["pairs"]}) == 30
print(len(first), len(set(d["classification"]) & set(k for k, t in d["pairs"])))
raw = pd.read_csv(T / "raw_predictions.csv").set_index("case").sort_index()
assert raw.index.tolist() == list(range(1, 163))
labels = pd.read_csv(D / "references.csv")
m = pd.read_csv(T / "classification_metrics.csv").set_index("label")


def scores(y, s):
    order = np.argsort(-s)
    pos = np.cumsum(y[order])
    neg = np.cumsum(1 - y[order])
    ends = np.r_[np.diff(s[order]) != 0, True]
    p = pos[ends]
    n = neg[ends]
    return np.trapezoid(np.r_[0, p] / p[-1], np.r_[0, n] / n[-1]), (
        np.diff(np.r_[0, p]) * p / (p + n)
    ).sum() / p[-1]


rows = []
for l, a in m.iterrows():
    y = np.array([int(l in r[i]["label_names"]) for i in first.values()])
    s = raw[l].values
    b = labels[labels.label == l].sort_values("case")
    np.testing.assert_array_equal(y, b.ref)
    np.testing.assert_array_equal(s, b.score)
    assert np.isfinite(s).all() and a.uncertain == a.missing == 0
    pred = s >= a.threshold
    tp = sum(pred * y)
    fp = sum(pred * (1 - y))
    tn = sum(~pred * (1 - y))
    fn = sum(~pred * y)
    roc, ap = scores(y, s)
    np.testing.assert_allclose(
        [
            tp,
            fp,
            tn,
            fn,
            tp / (tp + fn),
            tn / (tn + fp),
            tp / (tp + fp),
            2 * tp / (2 * tp + fp + fn),
            roc,
            ap,
        ],
        a["TP FP TN FN sensitivity specificity precision F1 AUROC AP".split()],
    )
    bs = [
        scores(y[idx], s[idx])
        for idx in np.random.default_rng(412).integers(0, len(y), (1000, len(y)))
        if 0 < sum(y[idx]) < len(y)
    ]
    if y.sum() >= 5:
        np.testing.assert_allclose(
            np.quantile(bs, [0.025, 0.975], axis=0).T.flatten(),
            a["AUROC_lo AUROC_hi AP_lo AP_hi".split()],
        )
    rows.append([l, y.sum(), len(y) - y.sum(), y.mean(), roc, ap])
o = pd.DataFrame(rows, columns="label positive negative prevalence AUROC AP".split())
print(o.round(5).to_string(index=False), o[["AUROC", "AP"]].mean())
np.testing.assert_allclose(
    o[["AUROC", "AP"]].mean(), pd.read_csv(T / "macro.csv").iloc[0]
)
o.merge(m.reset_index()[["label", "AUROC_lo", "AUROC_hi", "AP_lo", "AP_hi"]]).to_csv(
    T / "verified.csv", index=False
)

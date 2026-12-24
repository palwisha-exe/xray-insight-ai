"""Reconcile source image bytes, tags, boxes and archived per-case results."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from skimage.metrics import structural_similarity

from src.model_loader import INFO, LABELS, ROOT, SHA, SHARED, TABLE, verify

from .prepare_dataset import CLASSES, HASH
from .shared import D, dataset

verify(ROOT / "models/chex.pt", SHA)
verify(D / "test.parquet", HASH)
d = dataset()
records = {a["row"]: (k, a) for k, a in d["records"].items()}
i = 0
for batch in pq.ParquetFile(D / "test.parquet").iter_batches(batch_size=32):
    for row in batch.to_pylist():
        if i in records:
            k, a = records[i]
            assert row["image"]["bytes"] == (D / (k + ".jpg")).read_bytes()
            assert (
                row["patient_id"] == a["pid"]
                and row["label_names"] == a["labels"]
                and row["view_position"] == a["view"]
            )
            assert a["boxes"] == [
                [CLASSES[z["label"]], z["bbox"]]
                for z in row["bboxes"]
                if CLASSES[z["label"]] in SHARED
            ]
        i += 1
assert i == 2560
print("source byte matches", len(records), flush=True)
folder = D / (D / "active").read_text()
read = lambda f: pd.read_csv(TABLE / (f + ".csv"))
for row in read("classification_metrics").itertuples():
    assert row.threshold == INFO["op_threshs"][LABELS[row.label]]
for name in json.loads((folder / "0.json").read_text()):
    expected = []
    for i in range(30):
        a = json.loads((folder / f"{i}.json").read_text())
        expected.extend(a.get(name, []))
    pd.testing.assert_frame_equal(pd.DataFrame(expected), read(name), check_dtype=False)
print("all private logs match", flush=True)
for i, (k, t) in enumerate(d["pairs"], 1):
    with np.load(folder / f"{i - 1}.npz") as a:
        for row in read("stability_results").query("pair==@i").itertuples():
            u, v = [
                a[n].astype(float).clip(0)
                for n in (row.method, row.method + row.perturbation)
            ]
            np.testing.assert_allclose(
                row.ssim, structural_similarity(u / u.max(), v / v.max(), data_range=1)
            )
        for row in read("localisation_results").query("pair==@i").itertuples():
            mask = np.zeros((224, 224), bool)
            for label, (x, y, w, h) in d["records"][k]["boxes"]:
                if label != t:
                    continue
                x0, y0, x1, y1 = (
                    np.ceil(np.array([x, y, x + w, y + h]) * 224 / 1024 - 0.5)
                    .astype(int)
                    .clip(0, 224)
                )
                mask[y0:y1, x0:x1] = True
            m = a[row.method].clip(0)
            top = np.argsort(-m.ravel(), kind="stable")[: round(0.2 * m.size)]
            inside = mask.ravel()[top].sum()
            np.testing.assert_allclose(
                row.overlap, inside / (mask.sum() + len(top) - inside)
            )
print("SSIM and overlap checks passed")

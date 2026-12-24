"""Aggregate post hoc checks without changing the primary study."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

D = Path("data/external")
T = Path("results/tables")
F = Path("results/figures")


def controls():
    c = pd.read_csv(D / "controls.csv")
    assert len(c) == 900
    rows = []
    for metric, g in c.groupby("metric"):
        w = g.pivot(index="pair", columns="method", values="auc")
        rnd = w[[str(i) for i in range(10)]]
        a = rnd.mean(axis=1)
        assert rnd.shape == (30, 10) and not w.isna().any().any()
        print(
            metric,
            "seed mean,SD,min,max",
            a.mean(),
            rnd.mean().std(),
            rnd.mean().min(),
            rnd.mean().max(),
        )
        for method in [
            "Grad-CAM",
            "Grad-CAM++",
            "Integrated Gradients",
            "signed",
            "Random",
            "ten-seed mean",
        ]:
            val = a if method == "ten-seed mean" else w[method]
            delta = (val - a).values
            rng = np.random.default_rng(739)
            idx = rng.integers(0, 30, (10000, 30))
            lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    method=method,
                    mean=val.mean(),
                    delta=delta.mean(),
                    lower=lo,
                    upper=hi,
                    random_sd=rnd.mean().std(),
                    better=int(
                        (delta * (1 if metric == "insertion" else -1) > 0).sum()
                    ),
                )
            )
        if metric == "deletion":
            q = g[g.method == "Random"]
            print(
                "blur increased",
                sum(q.end > q.start),
                "mean original",
                q.start.mean(),
                "mean blur",
                q.end.mean(),
            )
    zero = pd.read_csv(D / "neutral.csv")
    assert len(zero) == 300
    z = zero.groupby(["method", "metric"]).auc.mean()
    df = pd.DataFrame(rows)
    df["neutral_mean"] = [z.get((r.method, r.metric), np.nan) for r in df.itertuples()]
    df.loc[df.method == "ten-seed mean", ["delta", "lower", "upper", "better"]] = np.nan
    print(df.round(5).to_string(index=False))
    df.to_csv(T / "random_summary.csv", index=False)
    return df


def integration():
    df = pd.concat([pd.read_csv(f) for f in D.glob("ig*.csv")])
    assert len(df) == 42 and df.pair.nunique() == 6
    df["absolute"] = df.error.abs()
    df["abs_delta"] = df.delta.abs()
    out = (
        df.groupby(["base", "n"])
        .agg(
            cases=("pair", "size"),
            median_abs_delta=("abs_delta", "median"),
            median_error=("absolute", "median"),
            max_error=("absolute", "max"),
            median_relative=("relative", "median"),
            median_r16=("r16", "median"),
            min_r16=("r16", "min"),
            median_rzero=("rzero", "median"),
            positive_r=("positive_r", "median"),
            common10=("common10", "median"),
        )
        .reset_index()
    )
    print(out.round(5).to_string(index=False))
    out.to_csv(T / "ig_summary.csv", index=False)
    return out


def plot(a, b):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    z = b[b.base == "zero"]
    for col, k, label in [
        ("#086b71", "median_error", "Median"),
        ("#ae492f", "max_error", "Maximum"),
    ]:
        axes[0].plot(z.n.astype(str), z[k], "-o", color=col, label=label)
    axes[0].set(
        yscale="log",
        xlabel="Gauss–Legendre steps",
        ylabel="Absolute logit residual (log scale)",
        title="IG stress test · six selected pairs",
    )
    axes[0].legend()
    for j, (color, m) in enumerate([("#086b71", "deletion"), ("#ae492f", "insertion")]):
        d = a[a.metric == m].iloc[:4]
        axes[1].errorbar(
            d.delta,
            np.arange(4) + 0.18 * j,
            xerr=[d.delta - d.lower, d.upper - d.delta],
            fmt="o",
            color=color,
            label=m.capitalize(),
        )
    axes[1].set_yticks(
        np.arange(4) + 0.09, ["Grad-CAM", "Grad-CAM++", "IG positive", "IG signed"]
    )
    axes[1].set(
        xlabel="AUC difference vs random",
        title="Matched contrasts · 30 pairs",
        ylim=(-0.5, 4.6),
    )
    axes[1].axvline(0, color="grey", lw=1, ls="--")
    axes[1].legend(loc="upper center", ncol=2, fontsize=8)
    for ext in ["png", "pdf"]:
        fig.savefig(F / ("figure-17." + ext), dpi=300)
    f = F / "captions.txt"
    f.write_text(
        f.read_text().split("\nFigure 17.")[0]
        + "\nFigure 17. Post hoc checks. Zero-reference IG and paired 95% bootstrap intervals against ten random orders per pair. Negative favours deletion, positive favours insertion."
    )


if __name__ == "__main__":
    plot(controls(), integration())

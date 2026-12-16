"""Render one scientific figure per setting and preserve all numerical inputs."""

from pathlib import Path
import csv, json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def run(label, metrics, title, matrix, x, y, examples, caption, history=None):
    """Examples are named observations. An optional trace stores the entire fit."""
    return dict(
        label=label,
        metrics=metrics,
        title=title,
        matrix=np.asarray(matrix).round(6).tolist(),
        x=list(x),
        y=list(y),
        examples=examples,
        caption=caption,
        history=[] if history is None else np.round(history, 6).tolist(),
    )


def save(columns, runs, custom=False):
    """Use identical rows for the README, portfolio, CSV and chart."""
    summary = []
    for i, r in enumerate(runs):
        summary.append(dict(zip(columns, [r["label"], *r["metrics"]], strict=True)))
        if custom:
            continue
        a = np.asarray(r["matrix"])
        fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
        if a.ndim == 1:
            y = np.arange(len(a))
            ax.barh(
                y, a, color=["#2860c7" if v >= 0 else "#ce5e34" for v in a], height=0.6
            )
            ax.set_yticks(y, r["y"])
            ax.invert_yaxis()
            ax.axvline(0, color="#94a5c4", lw=1)
            ax.grid(axis="x", alpha=0.17)
            ax.set_axisbelow(True)
            ax.set_xlabel(r["x"][0])
        else:
            signed = a.min() < 0
            limit = max(abs(a).max(), 1e-7)
            im = ax.imshow(
                a,
                aspect="auto",
                interpolation="nearest",
                cmap="RdBu" if signed else "Blues",
                vmin=-limit if signed else 0,
                vmax=limit,
            )
            fig.colorbar(im, ax=ax, shrink=0.82)
            ax.set_xticks(
                range(len(r["x"])), r["x"], rotation=30 if len(r["x"]) > 6 else 0
            )
            ax.set_yticks(range(len(r["y"])), r["y"])
            if a.size <= 64:
                for (j, k), v in np.ndenumerate(a):
                    ax.text(
                        k,
                        j,
                        f"{v:.2f}".rstrip("0").rstrip("."),
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if abs(v) > 0.57 * limit else "#132c51",
                    )
        ax.set_title(
            r["title"], loc="left", fontsize=14, pad=14, color="#142b4b", weight="bold"
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10)
        fig.savefig(OUT / f"view-{i}.png", dpi=125)
        plt.close(fig)
    with (OUT / "comparison.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for key, data in [("summary", summary), ("evidence", runs)]:
        (OUT / (key + ".json")).write_text(
            json.dumps(
                data,
                default=lambda x: x.item(),
                allow_nan=False,
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
    print(summary)


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)

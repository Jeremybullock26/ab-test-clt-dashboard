"""Quick EDA of the customer-level population.

Prints summary statistics and writes:
  reports/eda_summary.md
  reports/figures/population_histograms.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS = ROOT / "data" / "processed" / "customers.parquet"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"

METRICS = {
    "is_repeat": "Repeat purchaser (0/1)",
    "n_orders": "Orders per customer",
    "revenue": "Net revenue per customer (GBP)",
}

# Reference palette (light mode)
SERIES = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def summarize(x: np.ndarray) -> dict:
    skew = stats.skew(x)
    return {
        "n": x.size,
        "mean": x.mean(),
        "median": np.median(x),
        "std": x.std(ddof=0),
        "min": x.min(),
        "p99": np.percentile(x, 99),
        "max": x.max(),
        "skewness": skew,
        "excess_kurtosis": stats.kurtosis(x),  # Fisher: normal = 0
        # Kohavi et al.'s rule of thumb for when the normal approximation of
        # the mean is trustworthy in an A/B test: n > 355 * skewness^2.
        "min_n_rule_355": int(np.ceil(355 * skew**2)),
        "top1pct_share": np.sort(x)[-max(1, x.size // 100):].sum() / x.sum(),
    }


def sample_mean_skew(x: np.ndarray, n: int, reps: int = 5000, seed: int = 0) -> float:
    """Skewness of the sampling distribution of the mean (vectorized)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(reps, n))
    return float(stats.skew(x[idx].mean(axis=1)))


def style(ax: plt.Axes, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel("Customers", color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(GRID)


def plot(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    bar_kw = dict(color=SERIES, edgecolor="white", linewidth=1)

    ax = axes[0, 0]
    counts = df["is_repeat"].value_counts().sort_index()
    ax.bar(["One-time (0)", "Repeat (1)"], counts.values, width=0.5, **bar_kw)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,} ({v / counts.sum():.0%})", ha="center",
                va="bottom", fontsize=9, color=TEXT)
    style(ax, "Repeat purchaser: a 0/1 'conversion' metric", "")

    ax = axes[0, 1]
    clipped = df["n_orders"].clip(upper=40)
    ax.hist(clipped, bins=np.arange(0.5, 41.5, 1), **bar_kw)
    style(ax, "Orders per customer (40+ grouped at 40)", "Orders")

    ax = axes[1, 0]
    ax.hist(df["revenue"], bins=120, **bar_kw)
    style(ax, "Net revenue per customer, linear scale", "Revenue (GBP)")
    ax.set_yscale("log")
    ax.set_ylabel("Customers (log scale)", color=TEXT_2, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"£{v / 1e3:,.0f}k"))

    ax = axes[1, 1]
    ax.hist(np.log10(df["revenue"]), bins=60, **bar_kw)
    style(ax, "Net revenue per customer, log10 scale", "Revenue (GBP, log scale)")
    ticks = np.arange(0, 7)
    ax.set_xticks(ticks, [f"£{10.0**t:,.0f}" for t in ticks])

    fig.suptitle(f"Online Retail II: the customer population ({len(df):,} customers, Dec 2009 to Dec 2011)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CUSTOMERS)

    rows = {}
    for col in METRICS:
        x = df[col].to_numpy(dtype=float)
        s = summarize(x)
        for n in (30, 100, 1000):
            s[f"skew_of_mean_n{n}"] = sample_mean_skew(x, n)
        rows[METRICS[col]] = s
    table = pd.DataFrame(rows)

    fmt = table.copy().astype(object)
    for idx in fmt.index:
        for c in fmt.columns:
            v = table.loc[idx, c]
            fmt.loc[idx, c] = f"{v:,.0f}" if idx in ("n", "min_n_rule_355") else f"{v:,.3f}"
    print(fmt.to_string())

    plot(df, FIG_DIR / "population_histograms.png")
    md = [
        "# EDA summary: customer-level population",
        "",
        fmt.to_markdown(),
        "",
        "`min_n_rule_355`: rule of thumb (Kohavi et al.) for the sample size per "
        "group above which the normal approximation of the mean is reliable: "
        "n > 355 × skewness².",
        "",
        "`skew_of_mean_nN`: skewness of 5,000 simulated sample means of size N "
        "(0 means symmetric, like a normal distribution).",
        "",
        "![Population histograms](figures/population_histograms.png)",
    ]
    (REPORTS / "eda_summary.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {REPORTS / 'eda_summary.md'} and {FIG_DIR / 'population_histograms.png'}")


if __name__ == "__main__":
    main()

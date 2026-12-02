"""Vectorized Central Limit Theorem simulations.

Everything here is plain numpy/scipy with no Streamlit, so it can be tested
and reused. The "population" is a 1-D float array (one value per customer);
samples are drawn from it *with replacement*, i.e. the customers are treated
as an empirical distribution that new users are drawn from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS_PATH = ROOT / "data" / "processed" / "customers.parquet"

# Upper bound on values held in memory at once while sampling
# (4M float64 = 32 MB per chunk).
CHUNK_ELEMS = 4_000_000


@dataclass(frozen=True)
class Metric:
    column: str
    label: str
    short: str
    kind: str  # "binary" | "count" | "currency"
    blurb: str


METRICS: dict[str, Metric] = {
    "is_repeat": Metric(
        "is_repeat", "Repeat purchaser (0/1)", "Repeat purchase", "binary",
        "A yes/no metric like a click or conversion: did the customer order "
        "more than once?",
    ),
    "n_orders": Metric(
        "n_orders", "Orders per customer", "Orders", "count",
        "A count metric: how many separate orders the customer placed.",
    ),
    "revenue": Metric(
        "revenue", "Net revenue per customer (GBP)", "Revenue", "currency",
        "A money metric: purchases minus returns. A few wholesale buyers "
        "spend hundreds of thousands of pounds.",
    ),
}


def load_customers(path: Path = CUSTOMERS_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/fetch_data.py` and "
            "`python src/clean_data.py` first."
        )
    return pd.read_parquet(path)


def population(df: pd.DataFrame, metric: str, cap_pct: float | None = None) -> np.ndarray:
    """Return the metric as a float array, optionally capped (winsorized) at a percentile."""
    x = df[METRICS[metric].column].to_numpy(dtype=np.float64)
    if cap_pct is not None and METRICS[metric].kind != "binary":
        x = np.minimum(x, np.percentile(x, cap_pct))
    return x


def skewness(x: np.ndarray) -> float:
    return float(stats.skew(x)) if np.ptp(x) > 0 else 0.0


def required_n(pop_skew: float) -> int:
    """Kohavi et al. rule of thumb: the normal approximation of the mean is
    reliable once n > 355 * skewness^2 (per group)."""
    return int(np.ceil(355 * pop_skew**2))


@dataclass
class SampleMeans:
    means: np.ndarray
    sds: np.ndarray  # per-sample standard deviation (ddof=1); NaN if n == 1
    n: int


def draw_sample_means(x: np.ndarray, n: int, reps: int, seed: int) -> SampleMeans:
    """Draw `reps` samples of size `n` with replacement, return each sample's mean and SD.

    Fully vectorized: draws an (rows, n) index matrix per chunk and reduces
    along axis 1. Chunking keeps memory bounded for large n * reps.
    """
    if n < 1 or reps < 1:
        raise ValueError("n and reps must be >= 1")
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    sds = np.full(reps, np.nan)
    rows_per_chunk = max(1, CHUNK_ELEMS // n)
    for start in range(0, reps, rows_per_chunk):
        stop = min(reps, start + rows_per_chunk)
        sample = x[rng.integers(0, x.size, size=(stop - start, n))]
        means[start:stop] = sample.mean(axis=1)
        if n > 1:
            sds[start:stop] = sample.std(axis=1, ddof=1)
    return SampleMeans(means, sds, n)


def ci_coverage(sm: SampleMeans, mu: float, level: float = 0.95) -> float:
    """Share of samples whose t-interval (mean ± t * s/sqrt(n)) contains the true mean.

    This is what an A/B test's confidence interval relies on. If the CLT has
    kicked in, coverage is close to `level`.
    """
    if sm.n < 2:
        return float("nan")
    t = stats.t.ppf(0.5 + level / 2, df=sm.n - 1)
    half = t * sm.sds / np.sqrt(sm.n)
    return float(np.mean(np.abs(sm.means - mu) <= half))


def normality_pvalue(means: np.ndarray, max_points: int = 5000) -> float:
    """Shapiro-Wilk p-value for the sample means (scipy is accurate up to 5000 points)."""
    m = means[:max_points]
    if np.ptp(m) == 0:
        return 0.0
    return float(stats.shapiro(m).pvalue)


def qq_points(means: np.ndarray, mu: float, se: float, k: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Standardized QQ points: theoretical N(0,1) quantiles vs (quantile - mu) / se."""
    k = min(k, means.size)
    probs = (np.arange(1, k + 1) - 0.5) / k
    theo = stats.norm.ppf(probs)
    emp = (np.quantile(means, probs) - mu) / se
    return theo, emp


def sweep(x: np.ndarray, ns: list[int], reps: int, seed: int) -> pd.DataFrame:
    """For each n: skewness of the sample means, Shapiro-Wilk p-value, CI coverage."""
    mu = x.mean()
    rows = []
    for i, n in enumerate(ns):
        sm = draw_sample_means(x, n, reps, seed + i)
        rows.append(
            {
                "n": n,
                "skew_of_means": skewness(sm.means),
                "shapiro_p": normality_pvalue(sm.means),
                "coverage": ci_coverage(sm, mu),
            }
        )
    return pd.DataFrame(rows)

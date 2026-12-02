"""Streamlit dashboard: why A/B tests on revenue need more users than tests on clicks.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src import clt

st.set_page_config(page_title="Revenue vs clicks: the CLT in A/B tests", layout="wide")

# Palette: categorical slots 1-2 of the reference palette.
BLUE = "#257de0"     # empirical / simulated
ORANGE = "#f47230"   # theoretical (always dashed + labeled, never color alone)
GRAY = "#8c8c8c"

N_OPTIONS = [2, 5, 10, 20, 30, 50, 100, 200, 500, 1_000, 2_000, 5_000,
             10_000, 20_000, 50_000, 100_000]
REPS_OPTIONS = [500, 1_000, 2_000, 5_000, 10_000, 20_000]
SWEEP_NS = [5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
SWEEP_REPS = 1_000
MAX_DRAWS = 200_000_000  # n * reps budget, roughly 2 s
CAP_OPTIONS = {"No cap": None, "Cap at 99th percentile": 99.0, "Cap at 95th percentile": 95.0}


# ---------------------------------------------------------------- data / cache
@st.cache_data(show_spinner=False)
def get_customers() -> pd.DataFrame:
    return clt.load_customers()


@st.cache_data(show_spinner=False)
def get_population(metric: str, cap: float | None) -> np.ndarray:
    return clt.population(get_customers(), metric, cap)


@st.cache_data(show_spinner="Drawing samples…", max_entries=32)
def get_sample_means(metric: str, cap: float | None, n: int, reps: int, seed: int):
    sm = clt.draw_sample_means(get_population(metric, cap), n, reps, seed)
    return sm.means, sm.sds


@st.cache_data(show_spinner="Running the sample-size sweep…", max_entries=32)
def get_sweep(metric: str, cap: float | None, seed: int) -> pd.DataFrame:
    return clt.sweep(get_population(metric, cap), SWEEP_NS, SWEEP_REPS, seed)


def fmt_value(v: float, kind: str) -> str:
    if kind == "currency":
        return f"£{v:,.2f}" if abs(v) < 1000 else f"£{v:,.0f}"
    if kind == "binary":
        return f"{v:.3f}"
    return f"{v:,.2f}"


def mean_bin_edges(means: np.ndarray, n: int, discrete: bool, target_bins: int = 70) -> np.ndarray:
    """Histogram edges for the sample means.

    Means of integer-valued data can only take values k/n. Bins narrower than
    that lattice leave empty gaps (a "comb") and inflate the density, so for
    discrete metrics the bin width is rounded up to a multiple of 1/n and the
    edges are centred between lattice points.
    """
    lo, hi = float(means.min()), float(means.max())
    if not discrete:
        return np.histogram_bin_edges(means, bins=target_bins)
    step = 1.0 / n
    width = step * max(1, np.ceil((hi - lo) / target_bins / step))
    return np.arange(lo - step / 2, hi + width, width)


def base_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        bargap=0.04,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        hovermode="closest",
    )
    fig.update_xaxes(title=x_title, showgrid=False, zeroline=False)
    fig.update_yaxes(title=y_title, zeroline=False)
    return fig


# ---------------------------------------------------------------- sidebar
try:
    customers = get_customers()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Controls")
    metric = st.radio(
        "A/B test metric",
        list(clt.METRICS),
        index=2,
        format_func=lambda k: clt.METRICS[k].label,
        help="The same customers, measured three ways.",
    )
    m = clt.METRICS[metric]
    cap_label = st.selectbox(
        "Cap extreme values",
        list(CAP_OPTIONS),
        disabled=m.kind == "binary",
        help="Winsorizing: values above the chosen percentile are replaced by that "
        "percentile. A common A/B testing trick for heavy-tailed metrics. "
        "Doesn't apply to 0/1 metrics.",
    )
    cap = None if m.kind == "binary" else CAP_OPTIONS[cap_label]
    n = st.select_slider("Sample size n (users per group)", N_OPTIONS, value=100,
                         format_func=lambda v: f"{v:,}")
    reps = st.select_slider("Number of samples (simulated experiments)", REPS_OPTIONS, value=5_000,
                            format_func=lambda v: f"{v:,}")
    seed = int(st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1))
    log_scale = st.toggle(
        "Log scale for the population chart",
        value=m.kind == "currency",
        disabled=m.kind == "binary",
        help="Plots the population on a log10 x-axis, so the long right tail is visible.",
    )
    st.caption(
        f"Samples are drawn **with replacement** from the {len(customers):,} customers, "
        "which are treated as the distribution new users come from."
    )

if n * reps > MAX_DRAWS:
    reps_used = max(r for r in REPS_OPTIONS if n * r <= MAX_DRAWS)
    st.sidebar.info(f"Using {reps_used:,} samples to keep n × samples under {MAX_DRAWS:,}.")
    reps = reps_used

# ---------------------------------------------------------------- compute
x = get_population(metric, cap)
mu, sigma = float(x.mean()), float(x.std(ddof=0))
se_theory = sigma / np.sqrt(n)
pop_skew = clt.skewness(x)
need_n = clt.required_n(pop_skew)

means, sds = get_sample_means(metric, cap, n, reps, seed)
sm = clt.SampleMeans(means, sds, n)
emp_mean, emp_se = float(means.mean()), float(means.std(ddof=1))
means_skew = clt.skewness(means)
shapiro_p = clt.normality_pvalue(means)
coverage = clt.ci_coverage(sm, mu)

# ---------------------------------------------------------------- header
st.title("Why A/B tests on revenue need more users than tests on clicks")
st.markdown(
    "An A/B test compares the **average** of a metric between two groups of users, and "
    "its confidence intervals assume that average is roughly **normally distributed**. "
    "The Central Limit Theorem says it will be, *once n is large enough*. How large "
    "depends on how skewed the metric is. Here the population is **"
    f"{len(customers):,} real customers** of a UK online gift retailer (UCI Online "
    "Retail II, Dec 2009 to Dec 2011)."
)
st.markdown(f"**Metric: {m.label}.** {m.blurb}" + (f" *{cap_label}.*" if cap else ""))

# ---------------------------------------------------------------- KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Population mean μ (theory)", fmt_value(mu, m.kind))
k1.caption(f"Mean of the {reps:,} sample means: **{fmt_value(emp_mean, m.kind)}**")
k2.metric("Standard error σ/√n (theory)", fmt_value(se_theory, m.kind))
k2.caption(f"SD of the sample means: **{fmt_value(emp_se, m.kind)}** "
           f"({(emp_se / se_theory - 1):+.1%} vs theory)")
k3.metric("95% CI actually covers μ", f"{coverage:.1%}" if np.isfinite(coverage) else "n/a")
k3.caption("Should be 95% if the normal approximation holds.")
k4.metric("Users per group needed (355 × skew²)", f"{need_n:,}")
k4.caption(f"Population skewness: **{pop_skew:.2f}**. You chose n = {n:,}.")

if n >= need_n:
    st.success(f"n = {n:,} meets the rule of thumb ({need_n:,}), so normal-based confidence "
               "intervals and p-values should be trustworthy here.", icon="✅")
elif np.isfinite(coverage) and coverage >= 0.935:
    st.info(f"n = {n:,} is below the rule-of-thumb {need_n:,}, but the rule is deliberately "
            f"conservative: here the 95% intervals still cover the true mean {coverage:.1%} of "
            "the time. Mild skew is forgiving.", icon="ℹ️")
else:
    st.warning(f"n = {n:,} is below the rule-of-thumb {need_n:,} for this metric. The sample "
               "means are still skewed, so a standard A/B test's 95% confidence intervals are "
               f"unreliable: they cover the true mean only {coverage:.0%} of the time.",
               icon="⚠️")

# ---------------------------------------------------------------- (a) population
col_a, col_b = st.columns(2)
with col_a:
    fig = go.Figure()
    if m.kind == "binary":
        vals, counts = np.unique(x, return_counts=True)
        fig.add_bar(x=["No (0)" if v == 0 else "Yes (1)" for v in vals], y=counts,
                    marker_color=BLUE, width=0.5, name="Customers",
                    hovertemplate="%{x}: %{y:,} customers<extra></extra>")
        x_title = m.short
    elif log_scale:
        lx = np.log10(np.maximum(x, 1e-9 if m.kind == "currency" else 1))
        counts, edges = np.histogram(lx, bins=60)
        centers = (edges[:-1] + edges[1:]) / 2
        lo, hi = 10 ** edges[:-1], 10 ** edges[1:]
        fig.add_bar(x=centers, y=counts, width=np.diff(edges), marker_color=BLUE, name="Customers",
                    customdata=np.c_[lo, hi],
                    hovertemplate="%{customdata[0]:,.0f} to %{customdata[1]:,.0f}: "
                                  "%{y:,} customers<extra></extra>")
        ticks = np.arange(np.floor(lx.min()), np.ceil(lx.max()) + 1)
        prefix = "£" if m.kind == "currency" else ""
        fig.update_xaxes(tickvals=ticks, ticktext=[f"{prefix}{10 ** t:,.0f}" for t in ticks])
        x_title = f"{m.short} (log scale)"
    else:
        fig.add_histogram(x=x, nbinsx=80, marker_color=BLUE, name="Customers",
                          hovertemplate="%{x}: %{y:,} customers<extra></extra>")
        x_title = m.short
    if m.kind != "binary":
        mean_x = np.log10(mu) if log_scale else mu
        fig.add_vline(x=mean_x, line=dict(color=ORANGE, width=2, dash="dash"),
                      annotation_text=f"mean μ = {fmt_value(mu, m.kind)}",
                      annotation_position="top right")
    base_layout(fig, "(a) The population: one value per customer", x_title, "Customers")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    if m.kind == "binary":
        st.caption(f"Only two possible values. {mu:.0%} of customers ordered more than once. "
                   "Skewness is mild, so averages settle down quickly.")
    else:
        top1 = np.sort(x)[-max(1, x.size // 100):].sum() / x.sum()
        st.caption(f"Nothing like a bell curve: median {fmt_value(np.median(x), m.kind)} vs mean "
                   f"{fmt_value(mu, m.kind)}, and the top 1% of customers account for "
                   f"**{top1:.0%}** of the total. "
                   + ("The log axis spreads out the long right tail." if log_scale else
                      "On a linear axis almost everyone is squeezed into the first bars. "
                      "Try the log-scale toggle."))

# ---------------------------------------------------------------- (b) sample means
with col_b:
    fig = go.Figure()
    edges = mean_bin_edges(means, n, discrete=m.kind in ("binary", "count") and cap is None)
    dens, edges = np.histogram(means, bins=edges, density=True)
    fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=dens, width=np.diff(edges), marker_color=BLUE,
                name=f"Simulated means ({reps:,})", opacity=0.9,
                customdata=np.c_[edges[:-1], edges[1:]],
                hovertemplate="mean %{customdata[0]:,.3f} to %{customdata[1]:,.3f}"
                              "<br>density %{y:.3g}<extra></extra>")
    grid = np.linspace(min(means.min(), mu - 4 * se_theory), max(means.max(), mu + 4 * se_theory), 400)
    fig.add_scatter(x=grid, y=stats.norm.pdf(grid, mu, se_theory), mode="lines",
                    line=dict(color=ORANGE, width=2, dash="dash"),
                    name="Normal(μ, σ/√n): what the CLT predicts",
                    hovertemplate="%{x}<br>normal density %{y:.3g}<extra></extra>")
    base_layout(fig, f"(b) Distribution of {reps:,} sample means, n = {n:,}",
                f"Sample mean of {m.short.lower()}", "Density")
    fig.update_yaxes(showticklabels=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Each bar counts simulated experiments: draw {n:,} customers, average them, repeat "
        f"{reps:,} times. The dashed curve is the normal shape the CLT promises. Skewness of "
        f"these means is **{means_skew:.2f}** (0 = symmetric). "
        + ("They match closely." if abs(means_skew) < 0.15 else
           "The long right tail and the peak sitting left of the curve's peak show the CLT "
           "hasn't kicked in yet.")
    )

# ---------------------------------------------------------------- (c) QQ plot
col_c, col_d = st.columns(2)
with col_c:
    theo, emp = clt.qq_points(means, mu, se_theory)
    lim = float(np.nanmax(np.abs(np.r_[theo, emp[np.isfinite(emp)]]))) * 1.05
    fig = go.Figure()
    fig.add_scatter(x=[-lim, lim], y=[-lim, lim], mode="lines",
                    line=dict(color=ORANGE, width=2, dash="dash"), name="Perfectly normal",
                    hoverinfo="skip")
    fig.add_scatter(x=theo, y=emp, mode="markers", marker=dict(color=BLUE, size=7),
                    name="Sample means",
                    hovertemplate="normal quantile %{x:.2f}<br>observed %{y:.2f}<extra></extra>")
    base_layout(fig, "(c) QQ plot of the sample means (standardized)",
                "Normal quantile (z)", "Observed quantile, (mean − μ) / SE")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Each dot pairs a quantile of the simulated means with the same quantile of a normal "
        "distribution. On the dashed line means normal. A curve bending **up on the right** "
        "means a heavier right tail than normal: big-spender samples produce extreme means "
        "more often than the bell curve allows."
    )

# ---------------------------------------------------------------- (d) vs n
with col_d:
    sw = get_sweep(metric, cap, seed)
    fig = go.Figure()
    fig.add_scatter(x=sw["n"], y=pop_skew / np.sqrt(sw["n"]), mode="lines",
                    line=dict(color=ORANGE, width=2, dash="dash"), name="Theory: skew / √n",
                    hovertemplate="n = %{x:,}<br>theory %{y:.2f}<extra></extra>")
    fig.add_scatter(x=sw["n"], y=sw["skew_of_means"], mode="lines+markers",
                    line=dict(color=BLUE, width=2), marker=dict(size=8),
                    name="Simulated", customdata=np.c_[sw["shapiro_p"], sw["coverage"]],
                    hovertemplate="n = %{x:,}<br>skewness %{y:.2f}<br>Shapiro p = "
                                  "%{customdata[0]:.3g}<br>95% CI coverage %{customdata[1]:.1%}"
                                  "<extra></extra>")
    fig.add_hline(y=0, line=dict(color=GRAY, width=1))
    fig.add_vline(x=n, line=dict(color=GRAY, width=1, dash="dot"))
    # On a log axis, annotation x is given in log10 units.
    fig.add_annotation(x=np.log10(n), y=1, yref="paper", text=f"your n = {n:,}",
                       showarrow=False, xanchor="left", yanchor="top", xshift=4)
    base_layout(fig, "(d) Skewness of the sample means as n grows",
                "Sample size n (log scale)", "Skewness of sample means")
    fig.update_xaxes(type="log")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Each point simulates {SWEEP_REPS:,} experiments at that n. Skewness of an average "
        "shrinks like 1/√n, so to halve it you need 4× the users. Hover a point for its "
        "normality test and CI coverage."
    )

# ---------------------------------------------------------------- (d, cont.) normality test + coverage
col_e, col_f = st.columns(2)
with col_e:
    p_plot = np.maximum(sw["shapiro_p"], 1e-16)
    fig = go.Figure()
    fig.add_hline(y=0.05, line=dict(color=ORANGE, width=2, dash="dash"),
                  annotation_text="p = 0.05", annotation_position="top left")
    fig.add_scatter(x=sw["n"], y=p_plot, mode="lines+markers", line=dict(color=BLUE, width=2),
                    marker=dict(size=8), name="Shapiro-Wilk p-value",
                    hovertemplate="n = %{x:,}<br>p = %{y:.3g}<extra></extra>")
    fig.add_vline(x=n, line=dict(color=GRAY, width=1, dash="dot"))
    base_layout(fig, "(d) Shapiro-Wilk normality test of the sample means",
                "Sample size n (log scale)", "p-value (log scale)")
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log", range=[-16.5, 0.3],
                     tickvals=[1e-16, 1e-12, 1e-8, 1e-4, 1e-2, 1],
                     ticktext=["10⁻¹⁶", "10⁻¹²", "10⁻⁸", "10⁻⁴", "0.01", "1"])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"The test asks: could these {SWEEP_REPS:,} means have come from a normal distribution? "
        "Below the dashed line the answer is \"no\" (p < 0.05). Values at the floor are "
        "p < 10⁻¹⁶. With 1,000 means the test is sensitive, so tiny departures still show up."
    )

with col_f:
    fig = go.Figure()
    fig.add_hline(y=0.95, line=dict(color=ORANGE, width=2, dash="dash"),
                  annotation_text="promised: 95%", annotation_position="top left")
    fig.add_scatter(x=sw["n"], y=sw["coverage"], mode="lines+markers",
                    line=dict(color=BLUE, width=2), marker=dict(size=8), name="Actual coverage",
                    hovertemplate="n = %{x:,}<br>covers μ %{y:.1%} of the time<extra></extra>")
    fig.add_vline(x=n, line=dict(color=GRAY, width=1, dash="dot"))
    base_layout(fig, "What it costs you: real coverage of a '95%' confidence interval",
                "Sample size n (log scale)", "Share of intervals containing μ")
    fig.update_xaxes(type="log")
    fig.update_yaxes(tickformat=".0%", range=[0.5, 1.0])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "For each simulated experiment we build the usual t-interval (mean ± t · s/√n) and check "
        "whether it contains the true mean. When it falls short of 95%, an A/B test on this metric "
        "will report 'significant' wins more often than it should."
    )

# ---------------------------------------------------------------- comparison table
st.subheader("Same customers, three metrics")
rows = []
for key, mm in clt.METRICS.items():
    c = None if mm.kind == "binary" else cap
    xx = get_population(key, c)
    s = clt.skewness(xx)
    rows.append({
        "Metric": mm.label + (f" ({cap_label.lower()})" if c else ""),
        "Population skewness": round(s, 2),
        f"Skew of the mean at n = {n:,}": round(s / np.sqrt(n), 3),
        "Users per group needed (355 × skew²)": f"{clt.required_n(s):,}",
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption(
    "The binary metric is ready for a standard A/B test with a few hundred users per group. "
    "Uncapped revenue needs hundreds of thousands. Capping the biggest spenders cuts that "
    "dramatically, at the price of measuring a slightly different quantity (capped revenue)."
)

with st.expander("About the data and method"):
    st.markdown(
        "- **Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) "
        "(CC BY 4.0). Cleaned to one row per customer: duplicates, rows without a customer ID, "
        "and non-product lines (postage, fees, adjustments) removed. Returns are netted against "
        "purchases.\n"
        "- **Sampling:** each simulated experiment draws n customers with replacement. All "
        "draws are a single vectorized numpy operation, chunked to bound memory.\n"
        "- **Theory lines:** μ and σ are the population mean and SD; the CLT predicts the "
        "sample mean is approximately Normal(μ, σ/√n), with skewness = population skewness / √n.\n"
        "- **Rule of thumb:** n > 355 × skewness² per group, from Kohavi, Tang & Xu, "
        "*Trustworthy Online Controlled Experiments* (2020)."
    )

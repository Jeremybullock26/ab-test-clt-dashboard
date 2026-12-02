"""Streamlit dashboard: why A/B tests on revenue need more users than tests on clicks.

Run with:  streamlit run app.py

Visual language: what we *simulated* is always cobalt ink; what *theory*
promises is always a dashed graphite line. The KPI cards pair the two the
same way.
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src import clt

st.set_page_config(page_title="Revenue vs clicks: the CLT in A/B tests", layout="wide")

# ---------------------------------------------------------------- design tokens
ACCENT = "#2457c5"       # simulated results (cobalt ink)
THEORY = "#171717"       # theoretical references, always dashed
POP_BAR = "#a3a3a3"      # the population itself: context, not the result
TEXT_2 = "#525252"
MUTED = "#737373"
GRID = "#ececec"
SANS = "IBM Plex Sans, sans-serif"
MONO = "IBM Plex Mono, monospace"

N_OPTIONS = [2, 5, 10, 20, 30, 50, 100, 200, 500, 1_000, 2_000, 5_000,
             10_000, 20_000, 50_000, 100_000]
REPS_OPTIONS = [500, 1_000, 2_000, 5_000, 10_000, 20_000]
SWEEP_NS = [5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
SWEEP_REPS = 1_000
MAX_DRAWS = 200_000_000  # n * reps budget, roughly 2 s
CAP_OPTIONS = {"No cap": None, "Cap at 99th percentile": 99.0, "Cap at 95th percentile": 95.0}

st.markdown(
    """
<style>
:root {
  --ink: #171717; --text-2: #525252; --muted: #737373;
  --hair: rgba(23, 23, 23, 0.08); --card: #ffffff; --accent: #2457c5;
  --good: #16a34a; --warn: #b45309; --bad: #dc2626;
}
.block-container { padding-top: 48px; max-width: 1440px; }
h1 { font-size: 32px !important; line-height: 1.15 !important; font-weight: 500 !important;
     letter-spacing: -0.01em; padding-bottom: 8px !important; }
.lede { color: var(--text-2); font-size: 16px; line-height: 24px; max-width: 46rem; margin: 12px 0 0; }
.metric-line { color: var(--text-2); font-size: 14px; line-height: 20px; margin: 16px 0 12px; }
.metric-line b { color: var(--ink); font-weight: 500; }

.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.kpi { background: var(--card); border: 1px solid var(--hair); border-radius: 12px; padding: 20px;
       box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04); }
.kpi .label { color: var(--text-2); font-size: 13px; line-height: 20px; }
.kpi .fig { font-size: 28px; line-height: 1; font-weight: 500; margin-top: 12px;
            font-variant-numeric: tabular-nums; color: var(--ink); }
.kpi .fig.sim { color: var(--accent); }
.kpi .vs { margin-top: 12px; font-family: "IBM Plex Mono", monospace; font-size: 12px;
           line-height: 16px; color: var(--muted); font-variant-numeric: tabular-nums; }
.kpi .vs .key { display: inline-block; width: 16px; vertical-align: middle; margin-right: 6px; }
.kpi .vs .key.theory { border-top: 1.5px dashed var(--ink); }
.kpi .vs .key.sim { border-top: 2px solid var(--accent); }
@media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

.verdict { display: flex; gap: 12px; align-items: baseline; margin: 16px 0 8px;
           padding: 12px 16px; border: 1px solid var(--hair); border-radius: 10px;
           background: var(--card); font-size: 14px; line-height: 20px; color: var(--text-2); }
.verdict .dot { flex: none; width: 8px; height: 8px; border-radius: 4px; transform: translateY(-1px); }
.verdict b { color: var(--ink); font-weight: 500; }
.verdict.good .dot { background: var(--good); }
.verdict.warn .dot { background: var(--warn); }
.verdict.bad .dot { background: var(--bad); }

.chart-head { display: flex; gap: 10px; align-items: baseline; margin: 32px 0 4px; }
.chart-head .tag { font-family: "IBM Plex Mono", monospace; font-size: 12px; color: var(--muted); }
.chart-head .title { font-size: 15px; line-height: 20px; font-weight: 500; color: var(--ink); }
[data-testid="stCaptionContainer"] { color: var(--text-2) !important; font-size: 13px; line-height: 20px; }

.side-label { color: var(--muted); font-size: 12px; line-height: 16px; margin: 24px 0 8px; }
.side-label:first-child { margin-top: 0; }
.section-title { font-size: 20px; line-height: 28px; font-weight: 500; margin: 48px 0 12px; }
</style>
""",
    unsafe_allow_html=True,
)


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


# ---------------------------------------------------------------- helpers
def fmt_value(v: float, kind: str) -> str:
    """One format per kind: whole pounds from £100 up, pence below."""
    if kind == "currency":
        return f"£{v:,.0f}" if abs(v) >= 100 else f"£{v:,.2f}"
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


def chart_head(tag: str, title: str) -> None:
    st.markdown(
        f'<div class="chart-head"><span class="tag">{tag}</span>'
        f'<span class="title">{html.escape(title)}</span></div>',
        unsafe_allow_html=True,
    )


def style(fig: go.Figure, x_title: str, y_title: str, height: int = 300,
          legend: bool = True) -> go.Figure:
    axis = dict(
        title=dict(font=dict(family=SANS, size=12, color=TEXT_2), standoff=12),
        tickfont=dict(family=MONO, size=11, color=MUTED),
        gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", automargin=True,
    )
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=28 if legend else 8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=12, color=TEXT_2),
        bargap=0.04, hovermode="closest", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(family=MONO, size=11, color=TEXT_2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=MONO, size=12), bgcolor="#ffffff", bordercolor=GRID),
    )
    fig.update_xaxes(**axis, title_text=x_title, showgrid=False)
    fig.update_yaxes(**axis, title_text=y_title)
    return fig


def theory_line(**kw) -> dict:
    return dict(color=THEORY, width=1.5, dash="dash", **kw)


def n_axis(fig: go.Figure) -> None:
    decades = [10, 100, 1_000, 10_000, 100_000]
    fig.update_xaxes(type="log", tickvals=decades, ticktext=["10", "100", "1k", "10k", "100k"])


def compact(v: float) -> str:
    return f"{v / 1000:,.0f}k" if v >= 1000 else f"{v:,.0f}"


def your_n(fig: go.Figure, n: int) -> None:
    fig.add_vline(x=n, line=dict(color=MUTED, width=1, dash="dot"))
    # On a log axis, annotation x is given in log10 units.
    fig.add_annotation(x=np.log10(n), y=1, yref="paper", text=f"your n {n:,}", showarrow=False,
                       xanchor="left", yanchor="top", xshift=4,
                       font=dict(family=MONO, size=11, color=MUTED))


def plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ---------------------------------------------------------------- sidebar
try:
    customers = get_customers()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.markdown('<div class="side-label">Experiment</div>', unsafe_allow_html=True)
    metric = st.radio(
        "Metric",
        list(clt.METRICS),
        index=2,
        format_func=lambda k: clt.METRICS[k].label,
        help="The same customers, measured three ways",
    )
    m = clt.METRICS[metric]
    cap_label = st.selectbox(
        "Cap extreme values",
        list(CAP_OPTIONS),
        disabled=m.kind == "binary",
        help="Winsorizing: values above the chosen percentile are replaced by that "
        "percentile. A common A/B testing fix for heavy-tailed metrics. "
        "Doesn't apply to 0/1 metrics.",
    )
    cap = None if m.kind == "binary" else CAP_OPTIONS[cap_label]
    n = st.select_slider("Users per group, n", N_OPTIONS, value=100,
                         format_func=lambda v: f"{v:,}")
    reps = st.select_slider("Simulated experiments", REPS_OPTIONS, value=5_000,
                            format_func=lambda v: f"{v:,}")
    seed = int(st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1))

    st.markdown('<div class="side-label">Display</div>', unsafe_allow_html=True)
    log_scale = st.toggle(
        "Log scale for the population",
        value=m.kind == "currency",
        disabled=m.kind == "binary",
        help="Plots the population on a log10 x-axis, so the long right tail is visible",
    )
    st.caption(
        f"Each experiment draws n users with replacement from the {len(customers):,} customers, "
        "treated as the distribution new users come from"
    )

if n * reps > MAX_DRAWS:
    reps_used = max(r for r in REPS_OPTIONS if n * r <= MAX_DRAWS)
    st.sidebar.caption(f"Using {reps_used:,} experiments to keep n × experiments under {MAX_DRAWS:,}")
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
coverage = clt.ci_coverage(sm, mu)

# ---------------------------------------------------------------- header
st.title("Why A/B tests on revenue need more users than tests on clicks")
st.markdown(
    '<p class="lede">An A/B test compares a metric\'s average between two groups and assumes '
    "that average is close to normally distributed. The Central Limit Theorem says it will be "
    "once n is large enough, and how large depends on how skewed the metric is. The population "
    f"here is {len(customers):,} real customers of a UK online gift retailer, Dec 2009 to "
    "Dec 2011.</p>",
    unsafe_allow_html=True,
)
cap_note = f" · {cap_label.lower()}" if cap else ""
st.markdown(
    f'<p class="metric-line"><b>{html.escape(m.label)}</b>{cap_note} · {html.escape(m.blurb)}</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- KPI cards
def kpi(label: str, fig: str, vs: str, key: str, sim: bool = False) -> str:
    return (
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="fig{" sim" if sim else ""}">{fig}</div>'
        f'<div class="vs"><span class="key {key}"></span>{vs}</div></div>'
    )


se_gap = emp_se / se_theory - 1
cov_text = f"{coverage:.1%}" if np.isfinite(coverage) else "n/a"
st.markdown(
    '<div class="kpis">'
    + kpi("Population mean μ", fmt_value(mu, m.kind),
          f"simulated {fmt_value(emp_mean, m.kind)}", "sim")
    + kpi("Standard error σ/√n", fmt_value(se_theory, m.kind),
          f"simulated {fmt_value(emp_se, m.kind)} ({se_gap:+.1%})", "sim")
    + kpi("Real coverage of a 95% interval", cov_text, "theory promises 95.0%", "theory", sim=True)
    + kpi("Users per group needed", f"{need_n:,}",
          f"355 × skew², skew {pop_skew:.2f}", "theory")
    + "</div>",
    unsafe_allow_html=True,
)

if n >= need_n:
    tone, head, body = ("good", "Enough users",
                        f"n = {n:,} meets the rule of thumb of {need_n:,}, so normal-based "
                        "confidence intervals and p-values can be trusted here")
elif np.isfinite(coverage) and coverage >= 0.935:
    tone, head, body = ("warn", "Below the rule, still close",
                        f"n = {n:,} is under the rule of thumb of {need_n:,}, which is deliberately "
                        f"conservative. The 95% intervals still cover the true mean {coverage:.1%} "
                        "of the time, because mild skew is forgiving")
else:
    tone, head, body = ("bad", "Not enough users",
                        f"n = {n:,} is under the rule of thumb of {need_n:,}. The sample means are "
                        "still skewed, so a standard A/B test's 95% intervals cover the true mean "
                        f"only {coverage:.0%} of the time")
st.markdown(f'<div class="verdict {tone}"><span class="dot"></span><span><b>{head}</b> · {body}'
            "</span></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- row 1: (a) population, (b) main chart
col_a, col_b = st.columns([1, 2], gap="large")
with col_a:
    chart_head("a", "The population, one value per customer")
    fig = go.Figure()
    if m.kind == "binary":
        vals, counts = np.unique(x, return_counts=True)
        fig.add_bar(x=["No (0)" if v == 0 else "Yes (1)" for v in vals], y=counts,
                    marker_color=POP_BAR, width=0.5, name="Customers",
                    hovertemplate="%{x}: %{y:,} customers<extra></extra>")
        x_title = m.short
    elif log_scale:
        lx = np.log10(np.maximum(x, 1e-9 if m.kind == "currency" else 1))
        counts, edges = np.histogram(lx, bins=48)
        centers = (edges[:-1] + edges[1:]) / 2
        lo, hi = 10 ** edges[:-1], 10 ** edges[1:]
        fig.add_bar(x=centers, y=counts, width=np.diff(edges), marker_color=POP_BAR,
                    name="Customers", customdata=np.c_[lo, hi],
                    hovertemplate="%{customdata[0]:,.0f} to %{customdata[1]:,.0f}: "
                                  "%{y:,} customers<extra></extra>")
        ticks = np.arange(np.floor(lx.min()), np.ceil(lx.max()) + 1)
        prefix = "£" if m.kind == "currency" else ""
        fig.update_xaxes(tickvals=ticks, ticktext=[f"{prefix}{compact(10 ** t)}" for t in ticks])
        x_title = f"{m.short}, log scale"
    else:
        fig.add_histogram(x=x, nbinsx=60, marker_color=POP_BAR, name="Customers",
                          hovertemplate="%{x}: %{y:,} customers<extra></extra>")
        x_title = m.short
    if m.kind != "binary":
        fig.add_vline(x=np.log10(mu) if log_scale else mu, line=theory_line())
        fig.add_annotation(x=np.log10(mu) if log_scale else mu, y=1, yref="paper",
                           text=f"mean {fmt_value(mu, m.kind)}", showarrow=False,
                           xanchor="left", yanchor="top", xshift=6,
                           font=dict(family=MONO, size=11, color=THEORY))
    style(fig, x_title, "Customers", height=380, legend=False)
    plot(fig)
    if m.kind == "binary":
        st.caption(f"Only two possible values: {mu:.0%} of customers ordered more than once. "
                   "The skew is mild, so averages settle down quickly.")
    else:
        top1 = np.sort(x)[-max(1, x.size // 100):].sum() / x.sum()
        st.caption(f"Nothing like a bell curve. The median is {fmt_value(np.median(x), m.kind)} "
                   f"against a mean of {fmt_value(mu, m.kind)}, and the top 1% of customers hold "
                   f"{top1:.0%} of the total. "
                   + ("The log axis spreads out the long right tail." if log_scale else
                      "On a linear axis nearly everyone is squeezed into the first bars."))

with col_b:
    chart_head("b", f"{reps:,} simulated sample means at n = {n:,}, against the CLT's normal curve")
    fig = go.Figure()
    edges = mean_bin_edges(means, n, discrete=m.kind in ("binary", "count") and cap is None)
    dens, edges = np.histogram(means, bins=edges, density=True)
    fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=dens, width=np.diff(edges), marker_color=ACCENT,
                opacity=0.85, name="simulated means",
                customdata=np.c_[edges[:-1], edges[1:]],
                hovertemplate="mean %{customdata[0]:,.3f} to %{customdata[1]:,.3f}"
                              "<br>density %{y:.3g}<extra></extra>")
    grid = np.linspace(min(means.min(), mu - 4 * se_theory), max(means.max(), mu + 4 * se_theory), 400)
    fig.add_scatter(x=grid, y=stats.norm.pdf(grid, mu, se_theory), mode="lines",
                    line=theory_line(), name="theory: Normal(μ, σ/√n)",
                    hovertemplate="%{x:,.3f}<br>normal density %{y:.3g}<extra></extra>")
    style(fig, f"Sample mean of {m.short.lower()}", "Density", height=380)
    fig.update_yaxes(showticklabels=False)
    if m.kind == "currency":
        fig.update_xaxes(tickprefix="£", tickformat="~s")
    plot(fig)
    st.caption(
        f"Each bar counts simulated experiments: draw {n:,} customers, average them, repeat "
        f"{reps:,} times. The skewness of these means is {means_skew:.2f}, where 0 is symmetric. "
        + ("They sit on the dashed curve." if abs(means_skew) < 0.15 else
           "The long right tail, and a peak left of the curve's, show the CLT hasn't kicked in yet.")
    )

# ---------------------------------------------------------------- row 2: (c) QQ, (d) skewness vs n
sw = get_sweep(metric, cap, seed)
col_c, col_d = st.columns([1, 2], gap="large")
with col_c:
    chart_head("c", "QQ plot of the sample means")
    theo, emp = clt.qq_points(means, mu, se_theory)
    lim = float(np.nanmax(np.abs(np.r_[theo, emp[np.isfinite(emp)]]))) * 1.05
    fig = go.Figure()
    fig.add_scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", line=theory_line(),
                    name="theory: normal", hoverinfo="skip")
    fig.add_scatter(x=theo, y=emp, mode="markers", name="simulated",
                    marker=dict(color=ACCENT, size=8, opacity=0.8),
                    hovertemplate="normal quantile %{x:.2f}<br>observed %{y:.2f}<extra></extra>")
    style(fig, "Normal quantile, z", "Observed, (mean − μ) / SE", height=320)
    plot(fig)
    st.caption("Each dot pairs a quantile of the simulated means with the same quantile of a "
               "normal. Dots on the dashed line mean normal. A bend upward on the right is a "
               "heavier right tail: big spenders produce extreme means more often than a bell "
               "curve allows.")

with col_d:
    chart_head("d", "Skewness of the sample means as n grows")
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=GRID, width=1))
    fig.add_scatter(x=sw["n"], y=pop_skew / np.sqrt(sw["n"]), mode="lines", line=theory_line(),
                    name="theory: skew / √n",
                    hovertemplate="n = %{x:,}<br>theory %{y:.2f}<extra></extra>")
    fig.add_scatter(x=sw["n"], y=sw["skew_of_means"], mode="lines+markers",
                    line=dict(color=ACCENT, width=2), marker=dict(size=8),
                    name="simulated", customdata=np.c_[sw["shapiro_p"], sw["coverage"]],
                    hovertemplate="n = %{x:,}<br>skewness %{y:.2f}<br>Shapiro p = "
                                  "%{customdata[0]:.3g}<br>95% CI coverage %{customdata[1]:.1%}"
                                  "<extra></extra>")
    your_n(fig, n)
    style(fig, "Users per group n, log scale", "Skewness of sample means", height=320)
    n_axis(fig)
    plot(fig)
    st.caption(f"Each point simulates {SWEEP_REPS:,} experiments at that n. The skewness of an "
               "average shrinks like 1/√n, so halving it takes 4× the users. Hover a point for "
               "its normality test and interval coverage.")

# ---------------------------------------------------------------- row 3: normality test, coverage
col_e, col_f = st.columns([1, 2], gap="large")
with col_e:
    chart_head("d", "Shapiro-Wilk test of the sample means")
    p_plot = np.maximum(sw["shapiro_p"], 1e-16)
    fig = go.Figure()
    fig.add_hline(y=0.05, line=theory_line())
    fig.add_annotation(x=0, xref="paper", y=np.log10(0.05), text="p = 0.05", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(family=MONO, size=11, color=THEORY))
    fig.add_scatter(x=sw["n"], y=p_plot, mode="lines+markers", line=dict(color=ACCENT, width=2),
                    marker=dict(size=8), name="simulated",
                    hovertemplate="n = %{x:,}<br>p = %{y:.3g}<extra></extra>")
    your_n(fig, n)
    style(fig, "Users per group n, log scale", "p-value, log scale", height=320, legend=False)
    n_axis(fig)
    fig.update_yaxes(type="log", range=[-16.5, 0.3],
                     tickvals=[1e-16, 1e-12, 1e-8, 1e-4, 1e-2, 1],
                     ticktext=["10⁻¹⁶", "10⁻¹²", "10⁻⁸", "10⁻⁴", "0.01", "1"])
    plot(fig)
    st.caption(f"Could these {SWEEP_REPS:,} means have come from a normal distribution? Below the "
               "dashed line the answer is no. Points on the floor are p < 10⁻¹⁶. With 1,000 means "
               "the test is sensitive, so tiny departures still show up.")

with col_f:
    chart_head("d", "What it costs: real coverage of a 95% confidence interval")
    fig = go.Figure()
    fig.add_hline(y=0.95, line=theory_line())
    fig.add_annotation(x=0, xref="paper", y=0.95, text="theory promises 95%", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(family=MONO, size=11, color=THEORY))
    fig.add_scatter(x=sw["n"], y=sw["coverage"], mode="lines+markers",
                    line=dict(color=ACCENT, width=2), marker=dict(size=8), name="simulated",
                    hovertemplate="n = %{x:,}<br>covers μ %{y:.1%} of the time<extra></extra>")
    your_n(fig, n)
    style(fig, "Users per group n, log scale", "Intervals containing μ", height=320, legend=False)
    n_axis(fig)
    fig.update_yaxes(tickformat=".0%", range=[0.5, 1.0])
    plot(fig)
    st.caption("For each simulated experiment we build the usual t-interval, mean ± t · s/√n, and "
               "check whether it contains the true mean. Below 95%, an A/B test on this metric "
               "reports significant wins more often than it should.")

# ---------------------------------------------------------------- comparison table
st.markdown('<div class="section-title">Same customers, three metrics</div>', unsafe_allow_html=True)
rows = []
for key, mm in clt.METRICS.items():
    c = None if mm.kind == "binary" else cap
    s = clt.skewness(get_population(key, c))
    rows.append({
        "Metric": mm.label + (f", {cap_label.lower()}" if c else ""),
        "Population skewness": round(s, 2),
        f"Skew of the mean at n = {n:,}": round(s / np.sqrt(n), 3),
        "Users per group needed": clt.required_n(s),
    })
st.dataframe(
    pd.DataFrame(rows), hide_index=True, width="stretch",
    column_config={"Users per group needed": st.column_config.NumberColumn(format="localized")},
)
st.caption("The 0/1 metric is ready for a standard A/B test with a few hundred users per group. "
           "Uncapped revenue needs hundreds of thousands. Capping the biggest spenders cuts that "
           "sharply, at the price of measuring a slightly different quantity, capped revenue.")

with st.expander("About the data and method"):
    st.markdown(
        "- **Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) "
        "(CC BY 4.0). Cleaned to one row per customer: duplicates, rows without a customer ID, "
        "and non-product lines (postage, fees, adjustments) removed. Returns are netted against "
        "purchases.\n"
        "- **Sampling:** each simulated experiment draws n customers with replacement. All "
        "draws are a single vectorized numpy operation, chunked to bound memory.\n"
        "- **Theory lines:** μ and σ are the population mean and SD. The CLT predicts the "
        "sample mean is approximately Normal(μ, σ/√n), with skewness = population skewness / √n.\n"
        "- **Rule of thumb:** n > 355 × skewness² per group, from Kohavi, Tang & Xu, "
        "Trustworthy Online Controlled Experiments (2020).\n"
        "- **Type:** IBM Plex Sans and Plex Mono (SIL Open Font License), served from `static/fonts`."
    )

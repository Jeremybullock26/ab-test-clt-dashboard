# Why A/B tests on revenue need more users than tests on clicks

An interactive Streamlit dashboard that uses the **Central Limit Theorem** to show
why a revenue metric needs far more users per group than a click-style 0/1
metric before a standard A/B test can be trusted. The population is real
customer data, not a textbook distribution.

![Dashboard screenshot](reports/figures/dashboard.png)

## The idea in one paragraph

An A/B test compares the *average* of a metric between two groups and builds
confidence intervals assuming that average is roughly normal. The CLT says it
will be, but only once n is large enough, and "large enough" grows with the
square of the metric's skewness. On the same 5,832 real customers (coverage from
20,000 simulated experiments, seed 42):

| Metric | Population skewness | Users per group needed (355 × skew²) | Real coverage of a "95%" CI at n = 100 |
|---|---|---|---|
| Repeat purchaser (0/1) | −1.0 | ~360 | 95.2% |
| Orders per customer | 12.0 | ~51,000 | 86.5% |
| Net revenue per customer | **26.8** | **~254,000** | **70.2%** |
| Net revenue, capped at the 99th percentile | 4.0 | ~5,600 | 91.4% |

At n = 100 the revenue confidence intervals miss the true mean about 30% of the
time, not 5%, so the test reports "significant" differences far too often.
Capping (winsorizing) the biggest spenders is the standard fix. The dashboard
lets you see why it works.

## What the dashboard shows

Sidebar controls: **metric** (0/1, count, revenue), **cap** (none, 99th or 95th
percentile), **sample size n** (2 to 100,000), **number of simulated samples**,
**random seed**, and **log scale** for the population chart.

- **(a) Population histogram:** one value per customer, on a linear or log axis.
- **(b) Distribution of sample means** with the CLT's prediction,
  Normal(μ, σ/√n), overlaid.
- **(c) QQ plot** of the standardized sample means against a normal.
- **(d) As a function of n:** skewness of the sample means (simulated vs the
  theoretical skew/√n), the Shapiro-Wilk normality test p-value, and the actual
  coverage of a nominal 95% t-interval.
- **KPIs:** theoretical vs empirical mean and standard error, CI coverage, and
  the rule-of-thumb sample size.
- **Explanations:** a plain-English caption under every chart, updated as you
  move the controls.

## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(CC BY 4.0): about 1.07M invoice lines from a UK online gift retailer, Dec 2009 to
Dec 2011. Many customers are wholesalers, which produces a very long revenue tail.

Cleaning (`src/clean_data.py`, counts in `data/processed/cleaning_log.json`):

| Step | Rows removed | Why |
|---|---|---|
| Exact duplicates | 34,335 | The two Excel sheets overlap in Dec 2010, and the source repeats some lines |
| Missing customer ID | 235,151 | A per-customer metric needs a customer |
| Non-product stock codes | 3,660 | Postage, fees, manual adjustments, bank charges, vouchers, test items |
| Price ≤ 0 | 60 | Free items carry no revenue |
| Customers with net revenue ≤ £0 | 43 customers | They only returned items bought before the data starts |

Returns (invoices starting with `C`) are **netted** against purchases, not
dropped. That matters: the two largest orders in the data (80,995 and 74,215
units) were cancelled straight away, and dropping cancellations would have
counted £245k of revenue that never happened. The biggest remaining customers
are real wholesale accounts with dozens to hundreds of orders, so they stay in.
That tail is the subject of the project.

## Method notes

- **Sampling is fully vectorized.** Each batch of simulated experiments is a
  single `rng.integers(size=(reps, n))` index matrix, reduced with `.mean(axis=1)`.
  It is chunked to keep memory bounded; 100M draws take about 1 second.
- **Samples are drawn with replacement.** The customers are treated as the
  distribution future users come from, which allows n larger than the
  population.
- **Normality test:** Shapiro-Wilk on the simulated means. With 1,000 means it
  is very sensitive, so it keeps rejecting small departures that wouldn't
  matter in practice. That's why the CI-coverage chart is included as the
  practical check.
- **Rule of thumb:** n > 355 × skewness² per group, from Kohavi, Tang & Xu,
  *Trustworthy Online Controlled Experiments* (2020). It is deliberately
  conservative: the 0/1 metric already has about 95% coverage at n = 100.

## Run it

Tests run on every push via GitHub Actions (`.github/workflows/tests.yml`).


```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/fetch_data.py      # downloads ~46 MB into data/raw/
python src/clean_data.py      # writes data/processed/ (reading the Excel file takes about a minute)
python src/eda.py             # summary stats + reports/figures/population_histograms.png

streamlit run app.py
```

Run the tests (sampling math, plus a smoke test of the app across metrics and
extreme n):

```bash
pytest -q
```

## Project layout

```
revenue-clt/
├── app.py                  # Streamlit dashboard (UI only)
├── src/
│   ├── fetch_data.py       # download + extract into data/raw/
│   ├── clean_data.py       # clean transactions, build customer table
│   ├── eda.py              # summary stats, skewness, kurtosis, histograms
│   └── clt.py              # vectorized sampling, CI coverage, normality sweep
├── tests/
│   ├── test_clt.py         # checks the simulation against known theory
│   └── test_app.py         # Streamlit AppTest smoke tests
├── data/
│   ├── raw/                # downloaded files (git-ignored)
│   └── processed/          # customers.parquet (the population), cleaning log
├── reports/
│   ├── eda_summary.md
│   └── figures/
├── .streamlit/config.toml
└── requirements.txt
```

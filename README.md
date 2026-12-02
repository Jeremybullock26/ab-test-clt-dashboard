# Why A/B tests on revenue need more users than tests on clicks

An interactive dashboard that uses the **Central Limit Theorem** and real
e-commerce data to answer a practical question: *how many users does an A/B
test need before its confidence intervals can be trusted, and why is the
answer so different for revenue than for a yes/no metric like a click?*

![The dashboard](reports/figures/dashboard.png)

---

## The short version

When you run an A/B test you compare the **average** of a metric between two
groups. The standard confidence intervals and p-values assume that average is
roughly **normally distributed**. The Central Limit Theorem (CLT) says it will
be, once the sample is large enough. How large depends on how **skewed** the
metric is.

I tested that on 5,832 real customers of an online retailer, measured three
ways, and simulated thousands of A/B-test-sized samples from them:

| Metric | How skewed | Users per group needed* | A "95%" interval at n = 100 actually covers the truth |
|---|---|---|---|
| Repeat purchaser (yes/no, like a click) | −1.0 | ~360 | **95.2%**, as promised |
| Orders per customer | 12.0 | ~51,000 | 86.5% |
| Net revenue per customer | **26.8** | **~254,000** | **70.2%** |
| Revenue, capped at the 99th percentile | 4.0 | ~5,600 | 91.4% |

\*Rule of thumb n > 355 × skewness², from Kohavi, Tang & Xu (2020).
Coverage is from 20,000 simulated experiments.

**The finding:** with 100 users per group, a 0/1 metric behaves exactly as the
textbook promises. Revenue does not: its "95%" confidence interval misses the
true mean about **30% of the time instead of 5%**, so a test on revenue reports
"significant" wins far more often than it should. Revenue needs hundreds of
times more users, and capping the biggest spenders (a standard industry fix)
recovers most of the gap.

---

## How the project unfolded

### 1. Choosing a dataset

I wanted real data with a heavy right tail, since that's where the CLT gets
interesting. I considered Hacker News scores, GitHub stars, PyPI downloads, the
Stack Overflow survey and earthquake magnitudes. I picked the
**[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)**
dataset (CC BY 4.0) because it supports a question data scientists actually
face: *is my A/B test on revenue trustworthy?*

It contains about 1.07 million invoice lines from a UK online gift retailer,
December 2009 to December 2011. Many of its customers are wholesalers, which
gives revenue an extremely long tail.

### 2. Cleaning: turning invoice lines into one row per customer

`src/clean_data.py` turns invoice lines into a table with one row per
customer, and that table is the **population** the dashboard samples from.
Every step is logged in `data/processed/cleaning_log.json`.

| Step | Rows removed | Why |
|---|---|---|
| Exact duplicates | 34,335 | The two Excel sheets overlap in December 2010, and some lines repeat |
| Missing customer ID | 235,151 (22%) | A per-customer metric needs a customer |
| Non-product stock codes | 3,660 | Postage, Amazon fees, bank charges, manual adjustments, gift vouchers, test items |
| Price ≤ 0 | 60 | Free items carry no revenue |
| Customers with net revenue ≤ £0 | 43 customers | They only returned items bought before the data starts |

The most important decision was **netting returns against purchases instead of
deleting them.** The two largest orders in the whole dataset (80,995 and 74,215
units, worth £245k together) were cancelled minutes later. Deleting
cancellations would have kept those orders as fake revenue and created two
fake "whales". After netting, those customers have small, realistic totals. The
big spenders that remain are real wholesale accounts with dozens to hundreds
of orders each, so they stay in: that tail is what the project is about.

Each customer gets three metrics, chosen to range from well-behaved to wild:

- **Repeat purchaser** (0/1): did they order more than once? This stands in for
  a click or conversion metric.
- **Orders per customer**: a count.
- **Net revenue per customer**: purchases minus returns, in GBP.

### 3. Exploring the data

`src/eda.py` produces summary statistics and the histograms below
(`reports/eda_summary.md` has the full table).

![Population histograms](reports/figures/population_histograms.png)

- **Revenue is extremely skewed.** Its skewness is 26.8 and its excess kurtosis
  937; a normal distribution has 0 for both. The median customer spends £844,
  the mean is £2,805, and the top 1% of customers account for 31% of all
  revenue.
- **On a log scale, revenue looks almost bell-shaped** (skewness 0.23). It's
  roughly log-normal, which is why the dashboard has a log-scale toggle.
- **Even averages of 1,000 customers stay skewed** for revenue (skewness 0.89),
  while repeat-purchase averages are symmetric by n = 30.

### 4. Simulating thousands of A/B tests

`src/clt.py` is a small, tested module that does the statistics:

- **Sampling:** draw *n* customers at random, with replacement, average them,
  and repeat thousands of times. Each batch is a single vectorized numpy
  operation, chunked to bound memory, so 100 million draws take about one
  second.
- **Interval coverage:** for each simulated sample, build the usual 95%
  t-interval (mean ± t · s/√n) and check whether it contains the true
  population mean. If the CLT has kicked in, about 95% should.
- **Sweep over n:** repeat the above for n from 5 to 100,000, recording the
  skewness of the sample means, a Shapiro-Wilk normality test, and the
  coverage.

The unit tests check the simulation against known theory. For example, the
skewness of an average of *n* draws must equal the population skewness divided
by √n, and the simulated values follow that line closely.

### 5. Building the dashboard

`app.py` is a Streamlit and Plotly app. The sidebar picks the **metric**, an
optional **cap** on extreme values, the **sample size n**, the **number of
simulated experiments**, a **random seed**, and a **log scale** for the
population chart.

| Chart | What it shows | What to look for |
|---|---|---|
| **a. Population** | One value per customer | How far from a bell curve the raw data is |
| **b. Sample means** | Thousands of simulated averages, against the normal curve the CLT predicts | Revenue at n = 100: a tall left-shifted peak and a long right tail that the dashed curve doesn't match |
| **c. QQ plot** | Simulated quantiles against normal quantiles | Dots bending up on the right mean a heavier tail than normal |
| **d. Skewness vs n** | How quickly averages become symmetric | Simulation (blue) tracking the theory line skew/√n (dashed) |
| **d. Normality test vs n** | Shapiro-Wilk p-value at each n | When the test stops rejecting normality |
| **d. Interval coverage vs n** | How often a "95%" interval really contains the truth | The practical cost: how far below 95% the line sits at your n |

At the top, four stat cards compare theory with simulation: the mean, the
standard error, the real interval coverage, and the rule-of-thumb sample size.
A one-line verdict says whether your chosen n is enough. Every chart has a
plain-English caption that updates as you move the controls.

### 6. Fixing what the first version got wrong

I checked the app by rendering it in a headless browser and looking at
screenshots. That caught three bugs that tests alone would have missed:

- **A broken log axis:** a label placed at "n = 100" was read by Plotly as
  10¹⁰⁰, stretching the skewness chart's axis to 10⁸⁵.
- **A "comb" histogram:** for the 0/1 metric, averages can only take values
  k/n, and bins narrower than that left gaps and doubled the plotted density.
  Bins now follow that spacing.
- **A self-contradicting warning:** it said intervals were "too narrow" while
  showing 95% coverage. The rule of thumb is conservative, so the verdict now
  depends on the simulated coverage itself.

### 7. Redesign

The first version used Streamlit's default look. I reworked it with
[unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0), a
design method for removing generic "AI-generated" styling. It works in passes:
spacing, color, icons, copy, type, layout, details.

![Before and after the redesign](reports/figures/redesign_before_after.png)

- **One visual rule throughout:** anything **simulated is blue**, and anything
  **theory predicts is a dashed dark line**. The stat cards use the same pairing.
- **Hierarchy:** one large main chart (b) instead of six equal boxes.
- **Color:** neutral grey surfaces. The only figure highlighted in color is the
  real interval coverage, the number that matters most.
- **Type:** IBM Plex Sans and Plex Mono (SIL Open Font License), bundled in
  `static/fonts/` so the app doesn't depend on an external font service.
- **Smaller fixes:** emoji status icons replaced by a quiet status line, one
  currency format, and decade ticks (10, 100, 1k…) on log axes.

---

## Limitations

- **Everyone in the data already bought something.** A real A/B test on
  revenue per *visitor* also includes the many visitors who spend £0, which
  makes the metric even more skewed. The sample sizes here are, if anything,
  optimistic.
- **Repeat purchase stands in for a click.** It's a genuine 0/1 metric from the
  same customers, not an actual click-through rate.
- **Sampling with replacement** treats the 5,832 customers as the distribution
  future users come from. That's what makes sample sizes above 5,832 possible
  to simulate.
- **Capping changes the question.** A capped-revenue test measures capped
  revenue. It's a trade of a little bias for a lot less variance.
- **The Shapiro-Wilk test is very sensitive.** With 1,000 simulated means it
  flags departures too small to matter in practice, which is why the dashboard
  also shows coverage, the practical check.
- **The 355 × skew² rule is a conservative guide**, not a hard threshold.

---

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The cleaned population (`data/processed/customers.parquet`, 172 KB) is
included, so the dashboard runs straight away. To rebuild everything from the
raw data:

```bash
python src/fetch_data.py      # downloads ~46 MB into data/raw/
python src/clean_data.py      # rebuilds data/processed/ (reading the Excel file takes about a minute)
python src/eda.py             # summary stats and the population histograms
```

Tests (the simulation math, plus a smoke test of the app across metrics and
extreme sample sizes) run on every push via GitHub Actions:

```bash
pytest -q
```

## Project layout

```
├── app.py                  # Streamlit dashboard
├── src/
│   ├── fetch_data.py       # download and extract the dataset
│   ├── clean_data.py       # clean transactions, build the customer table
│   ├── eda.py              # summary stats, skewness, kurtosis, histograms
│   └── clt.py              # vectorized sampling, interval coverage, sweep over n
├── tests/
│   ├── test_clt.py         # checks the simulation against known theory
│   └── test_app.py         # runs the app across metrics and extreme n
├── data/
│   ├── raw/                # downloaded files (not committed)
│   └── processed/          # customers.parquet (the population) and the cleaning log
├── reports/
│   ├── eda_summary.md
│   └── figures/
├── static/fonts/           # IBM Plex, self-hosted
├── .streamlit/config.toml  # theme and fonts
└── .github/workflows/      # CI: pytest on every push
```

## Credits

- **Data:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0.
- **Rule of thumb:** Kohavi, R., Tang, D. & Xu, Y. (2020). *Trustworthy Online
  Controlled Experiments*. Cambridge University Press.
- **Design method:** unslop by Damir Sokolovsky
  ([@heydamir](https://x.com/heydamir)), CC BY 4.0.
- **Fonts:** IBM Plex, SIL Open Font License 1.1.

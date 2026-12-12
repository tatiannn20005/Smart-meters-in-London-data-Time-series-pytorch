# Smart-meters-in-London-data-Time-series-pytorch
# Day-ahead probabilistic load forecasting for London households

Hourly electricity consumption of individual households is noisy, strongly seasonal and weather-dependent.
This project forecasts it **24 hours ahead** with prediction intervals, using time-series theory to build and
validate the models and comparing classical baselines, scikit-learn models and a PyTorch network under one
leakage-safe validation scheme.

- **Data:** London Smart Meters (half-hourly smart-meter readings, 2011-2014), plus hourly weather and bank holidays
- **Task:** every night at 00:00, forecast the next 24 hours for each household (median and 10%/90% quantiles)
- **Models:** naive and seasonal baselines, Ridge, histogram gradient boosting (mean and quantile), a 1D-CNN quantile network in PyTorch
- **Validation:** rolling-origin evaluation on 6 two-week folds across seasons, no look-ahead (enforced by tests)
- **Stack:** numpy, pandas, scikit-learn, PyTorch, matplotlib

## Headline results

Household-level error, averaged over the 6 validation folds (300 randomly sampled households):

| Model | WAPE | MASE | 80% interval coverage | vs. `median_7d` |
|---|---|---|---|---|
| `naive_24` (same hour yesterday) | 0.482 | 1.018 | - | +24.1% |
| `mean_7d` (mean of same hour, last 7 days) | 0.410 | 0.864 | - | +5.6% |
| **`median_7d`** (median of same hour, last 7 days) | 0.389 | 0.814 | - | reference |
| Gradient boosting, quantile (v2 features) | 0.367 | 0.774 | 0.806 | -5.5% |
| **PyTorch quantile CNN** | **0.366** | **0.772** | **0.800** | **-5.8%** |

What I take from this:

- **The quantile models (network and boosting) beat the strongest simple baseline on every fold** (6 of 6), by about 5-6% in WAPE.
  Against the mean-based baseline the gain looks like ~10%, but that comparison is not like-for-like: WAPE is an absolute-error metric,
  so a median-type model has an advantage over a mean-type one. `median_7d` is the fair reference.
- **The prediction intervals are well calibrated:** the 10-90% interval covers 80.0-80.6% of the observed values.
- **The neural network and the boosting model are on par** on this data (0.366 vs 0.367 WAPE, a difference well within what
  a different random seed could change). The network wins on 4 of 6 folds (all in winter), one fold is a tie, and boosting
  wins the summer fold.
- **Median forecasts under-predict total load** (bias -11% to -16% for median-type models, about -1% for mean-type
  models), so the right model depends on the goal (see [Choosing a model](#choosing-a-model)).

## Problem and data

**Dataset.** [London Smart Meters](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london): half-hourly
consumption (kWh) of 5,567 London households from November 2011 to February 2014, collected during the Low Carbon
London trial and published via the London Datastore. It ships with hourly weather (DarkSky), UK bank holidays and a
socio-economic classification of households (ACORN). The data are **not** redistributed in this repository.

**Subset used.**

| Step | Result |
|---|---|
| Every 5th block of the half-hourly data (22 blocks), standard-tariff households only | 905 households |
| Cleaning (see below) | 832 households, 2012-10-01 to 2014-02-27 (12,360 hours) |
| Random sample for model training and evaluation (`seed=0`) | 300 households (to fit in 6 GB of RAM) |

Households on the dynamic time-of-use tariff are excluded: their consumption may react to price signals that are not
part of the data.

**Cleaning.** Roughly 25% of the raw table is missing, but almost all of it sits at the *edges* of the series
(smart meters were rolled out gradually), not inside them. The rules are derived from the diagnostics in
`scripts/inspect_gaps.py` and recorded in `reports/cleaning_log.json`:

1. keep data from 2012-10-01 (earlier, too few households are active);
2. keep households with at least 365 active days and at most 5% internal gaps;
3. **never impute the target**: missing values are masked in the loss and in the metrics instead.

Hourly values are the sum of two half-hours; an hour with one missing half-hour stays missing.

**Exploratory analysis through time-series theory** (`scripts/eda.py`):

- a daily (24 h) and a weekly (168 h) cycle; the weekly effect is weak (weekends are only ~5% above weekdays);
- the aggregate series is non-stationary (seasonal mean and variance). Seasonal differencing `(1 - B^24) x_t` removes
  ~93% of the variance, yet the lag-1 autocorrelation of the differenced series is still 0.82, so structure
  (mostly weather) remains for the models to learn;
- ACF peaks at lags 24 and 168 (0.96 and 0.95) motivate the 168-hour history window;
- a strong negative relation between daily load and temperature (-0.89; part of it is the shared annual cycle);
- households differ a lot in scale (coefficient of variation 0.74), so each household is scaled by its training mean.

![ACF and PACF](docs/figures/eda_03_acf_pacf.png)
![Stationarity](docs/figures/eda_04_stationarity.png)

##  Approach

### Validation (the part that makes the numbers trustworthy)

Forecast origin is midnight; the horizon is 24 hours (direct multi-horizon strategy). Evaluation is **rolling-origin
with an expanding window**: the model is trained on everything before a cut-off and evaluated on the following
14 days, with a forecast issued every night. Six folds cover different seasons:

| Fold | Validation window | Training data |
|---|---|---|
| `extra_2013-07-01` | 2013-07-01 to 07-14 | 2012-10-01 to 2013-06-30 (no summer seen) |
| `extra_2013-10-01` | 2013-10-01 to 10-14 | up to 2013-09-30 |
| `extra_2013-12-19` | 2013-12-19 to 2014-01-01 (Christmas) | up to 2013-12-18 |
| `rolling_2` | 2014-01-17 to 01-30 | up to 2014-01-16 |
| `rolling_1` | 2014-01-31 to 02-13 | up to 2014-01-30 |
| `rolling_0` | 2014-02-14 to 02-27 | up to 2014-02-13 |

**No look-ahead.** Every feature of a target hour uses only data available at the forecast origin: lags of at least
24 hours, or statistics anchored at the origin. This is verified by unit tests that perturb the value at time `t0` and
assert that the features of all targets earlier than `t0 + 24 h` stay unchanged. Per-household scaling uses the training window only,
and the network's early stopping uses the last 14 days of the *training* period, never the evaluation window.

### Features (scikit-learn models)

- lags 24, 48, 72, 168, 336 h; mean of the same hour over the last 7 days; rolling means (24 h, 168 h) ending at `t-24`;
- weather: temperature, apparent temperature, humidity, wind speed (**actual** weather, i.e. a perfect weather forecast, see limitations);
- calendar: hour, day of week, weekend and bank-holiday flags, harmonics of the hour; ACORN group;
- **v2** adds origin-anchored "fresh" features: the last value before midnight and the means of the last 6 and 24 hours.

### Models

| Family | Details |
|---|---|
| Baselines | `naive_24`, `naive_168`, `mean_7d`, `mean_4w`, `median_7d` |
| Ridge | standardized features, `alpha=10` |
| Gradient boosting | `HistGradientBoostingRegressor`: squared loss (mean) and quantile loss at 0.1 / 0.5 / 0.9 |
| PyTorch network | 1D-CNN encoder of the last 168 h (load, missing-value mask, temperature), future weather and calendar covariates, household and ACORN embeddings, MLP head producing 24 x 3 quantiles; `q10 <= q50 <= q90` by construction (softplus increments); pinball loss with a mask for missing targets; AdamW, cosine schedule, early stopping; 353,524 parameters |

### Metrics

- **WAPE** = sum |y - y_hat| / sum |y|, volume-weighted;
- **MASE**, scaled by the in-sample seasonal-naive (24 h) error of each household, so values below 1 beat `naive_24`;
- **bias** = (sum y_hat - sum y) / sum y;
- **pinball loss** and **coverage** of the 10-90% interval for the probabilistic forecasts;
- WAPE of the **aggregate** (summed) load, to check forecasts at portfolio level.

All metrics ignore cells without an actual measurement.

##  Results

### All models (mean over the 6 folds)

| Model | WAPE | MASE | Agg. WAPE | Bias | Pinball | Coverage 80% |
|---|---|---|---|---|---|---|
| PyTorch quantile CNN | 0.366 | 0.772 | 0.136 | -13.5% | 0.058 | 0.800 |
| Boosting, quantile (v2) | 0.367 | 0.774 | 0.154 | -15.3% | 0.059 | 0.806 |
| Boosting, quantile (v1) | 0.371 | 0.782 | 0.157 | -15.6% | 0.060 | 0.804 |
| PyTorch CNN + lag branch (v2) | 0.373 | 0.786 | 0.116 | -11.4% | 0.061 | 0.798 |
| Boosting, mean (v2) | 0.387 | 0.817 | 0.056 | -1.3% | - | - |
| `median_7d` | 0.389 | 0.814 | 0.113 | -10.7% | - | - |
| Boosting, mean (v1) | 0.393 | 0.830 | 0.054 | -0.8% | - | - |
| Ridge (v2) | 0.407 | 0.863 | 0.056 | -0.2% | - | - |
| Ridge (v1) | 0.409 | 0.869 | 0.056 | -0.3% | - | - |
| `mean_7d` | 0.410 | 0.864 | 0.059 | -0.2% | - | - |
| `naive_24` | 0.482 | 1.018 | 0.067 | -0.2% | - | - |

(Lower is better for WAPE, MASE and pinball. `naive_168` and `mean_4w` were worse than `mean_7d` and are omitted here.)

### WAPE per fold

| Validation window | `naive_24` | `mean_7d` | `median_7d` | Ridge (v2) | Boosting mean (v2) | Boosting quantile (v2) | CNN quantile |
|---|---|---|---|---|---|---|---|
| 2013-07-01 | 0.461 | 0.392 | 0.367 | 0.388 | 0.370 | 0.348 | 0.357 |
| 2013-10-01 | 0.492 | 0.413 | 0.394 | 0.410 | 0.390 | 0.371 | 0.371 |
| 2013-12-19 (Christmas) | 0.498 | 0.437 | 0.420 | 0.430 | 0.406 | 0.391 | 0.384 |
| 2014-01-17 | 0.474 | 0.396 | 0.376 | 0.397 | 0.379 | 0.360 | 0.356 |
| 2014-01-31 | 0.478 | 0.402 | 0.379 | 0.399 | 0.380 | 0.363 | 0.361 |
| 2014-02-14 | 0.491 | 0.421 | 0.396 | 0.415 | 0.397 | 0.371 | 0.369 |

### Where the models fail

Error analysis over all folds (`scripts/error_analysis.py`), WAPE:

| Segment | CNN quantile | Boosting quantile (v2) | `median_7d` |
|---|---|---|---|
| Weekdays | 0.358 | 0.357 | 0.372 |
| Weekends | 0.380 | 0.386 | 0.421 |
| Bank holidays (3 days only) | 0.409 | 0.416 | 0.444 |
| Large households | 0.339 | 0.343 | 0.365 |
| Medium households | 0.399 | 0.398 | 0.419 |
| Small households | 0.418 | 0.416 | 0.438 |

- **Error depends strongly on the hour of the day:** about 0.24-0.27 at night, peaking around midday (0.455 at 12:00).
- **Small households are harder** in relative terms; ACORN groups differ little (0.364-0.373).
- **The advantage over the baseline is largest on weekends and holidays**, where the "previous 7 days" baseline is dominated by weekdays.
- **Calibration:** the share of observations below the predicted q10 / q50 / q90 is 0.098 / 0.500 / 0.899 for the network
  (0.098 / 0.496 / 0.902 for boosting v1). Per-fold coverage of the 10-90% interval ranges from 0.777 (Christmas) to 0.829 (summer).
- **A failure mode visible in the example plot:** a household with sharply time-locked peaks (a nightly pulse of about 3 kWh
  at 4-6 am). A "same hour as the previous days" baseline reproduces the pulse, while the network smooths it.

![WAPE by hour of day](docs/figures/error_01_wape_by_hour.png)
![Example forecasts with 10-90% intervals](docs/figures/error_02_examples.png)

### Two hypotheses from the error analysis

| Hypothesis | Change | Outcome |
|---|---|---|
| Boosting lacks fresh information right after midnight | Add origin-anchored features (last value, 6 h and 24 h means) | **Supported.** Better on 6 of 6 folds (-1.1% WAPE overall); the gain is concentrated at hour 0 (WAPE 0.310 to 0.281) |
| The network smooths time-locked peaks | Add a branch with the same-hour lags of the last 7 days and learn a residual on top of `median_7d` | **Rejected.** Worse overall on 6 of 6 folds (0.366 to 0.373), although better at hours 4-5 (0.253 to 0.243 and 0.266 to 0.256), where the peaks occur |

The negative result is kept on purpose: the version that did not help is reported next to the one that did.

### Choosing a model

| Goal | Recommended | Why |
|---|---|---|
| Accurate forecast and intervals for an individual household | CNN quantile or boosting quantile (v2) | Lowest WAPE and pinball loss, well-calibrated intervals |
| Forecast of the **total** load of the portfolio | Boosting with squared loss (v2) | Aggregate WAPE 0.056, bias -1.3%. Median models under-forecast the total by 11-16% because household consumption is right-skewed |

## Limitations

- **Actual weather is used instead of a weather forecast.** Results are therefore optimistic; real deployment would use forecast weather.
- **300-household sample**, not all 832 cleaned households (memory constraint).
- **Single random seed** for the network and no hyperparameter search. Differences of about 1% between the network and
  boosting are within what a different seed could change.
- **One summer fold** and only ~17 months of data: the annual cycle is learned via temperature, not from a repeated year.
  The summer fold is trained without ever seeing a summer.
- **Holiday conclusions rest on three bank-holiday days** (25-26 Dec 2013 and 1 Jan 2014).
- **Panel selection** (at least 365 active days) uses the whole period. It selects which households are modelled, not which
  values, so target values do not leak, but it is a selection effect worth knowing about.
- Residual diagnostics of the fitted models (autocorrelation of the residuals, Ljung-Box test) are not done yet.

## Reproducing the results

Requirements: Python 3.10+; `pandas numpy pyarrow matplotlib scikit-learn torch pytest`. CPU only (no GPU needed).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install pandas numpy pyarrow matplotlib scikit-learn torch pytest
```

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) and place the
   zip in the repository root. `scripts/extract_subset.py` expects the file name `archive (2).zip`; change `ZIP` at the
   top of the script if yours differs.
2. Run the pipeline (on Windows use `py` instead of `python`):

```bash
python scripts/extract_subset.py     # unpack weather, holidays, household info and 22 half-hourly blocks
python scripts/build_dataset.py      # half-hourly to hourly, tariff filter, weather/holiday/ACORN merge
python scripts/inspect_gaps.py       # diagnostics of missing data (optional)
python scripts/clean_dataset.py      # time window + household selection
python scripts/show_folds.py         # print the 6 folds and their data coverage (optional)
python scripts/eda.py                # exploratory analysis, figures in reports/eda/
python scripts/baselines.py          # simple baselines on all cleaned households
python scripts/train_sklearn.py      # Ridge + boosting, creates the 300-household sample (~7 min on CPU)
python scripts/train_torch.py        # PyTorch network (~35-40 min on a laptop CPU)
```

3. Second iteration (v2) and comparison. Environment variables are set differently per shell:

```bash
VARIANT=v2 python scripts/train_sklearn.py     # PowerShell: $env:VARIANT="v2"; py scripts/train_sklearn.py
VARIANT=v2 python scripts/train_torch.py       # (remove the variable afterwards: Remove-Item Env:VARIANT)
python scripts/error_analysis.py
python scripts/compare_results.py
```

Quick smoke test of the network (1 fold, 1 epoch, small data): `SMOKE=1 python scripts/train_torch.py`
(PowerShell: `$env:SMOKE="1"`). Run the tests with `python -m pytest -q`.

## Repository layout

```
.
├── scripts/                  # runnable steps of the pipeline (see section 5)
├── src/smartmeters/
│   ├── validation/folds.py   # rolling-origin folds and leakage guards
│   ├── evaluation/metrics.py # WAPE, MASE, bias, pinball, coverage, aggregate WAPE
│   ├── features.py           # lag, weather, calendar and origin-anchored features
│   ├── windows.py            # history-to-forecast windows for the network (numpy only)
│   └── nn.py                 # PyTorch quantile network, loss, training loop
├── tests/                    # unit tests, including look-ahead (leakage) checks
├── notebooks/                # EDA, model comparison, error analysis
├── reports/                  # result tables (CSV), cleaning log; predictions are not versioned
├── docs/figures/             # figures used in this README
└── data/                     # raw and processed data (not versioned)
```

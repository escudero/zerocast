# zerocast: can an AI that never saw Walmart forecast its sales?

🌐 **English** · [Português (Brasil)](README.pt-BR.md)

I trained a LightGBM on five years of Walmart sales. Against it I put three pretrained forecasting models that never saw a single Walmart sale: **Chronos-2**, **Chronos-Bolt** and **TimesFM 2.5**. Each one forecast the next 28 days of 30,490 products × stores, and I scored them with the official measure of the M5 competition.

> A personal study by **Claudio Escudero** ([claudioescudero.com](https://claudioescudero.com) · [linkedin.com/in/claudioescudero](https://www.linkedin.com/in/claudioescudero/)). It is not a product or a library.

<p align="center"><img src="docs/media/hero.png" width="820" alt="Horizontal bars of WRMSSE on the last 28 days, lower is better. LightGBM 0.618, blend 0.620, TimesFM 2.5 plus top-down 0.668, Chronos-2 plus top-down 0.690, Chronos-Bolt plus top-down 0.725, ETS 0.768, repeat last week 0.870, Chronos-2 alone 1.046, mean of 28 days 1.082, TimesFM alone 1.148, Chronos-Bolt alone 1.220, the three medians between 1.88 and 2.10"></p>
<sub>M5 (Walmart), 2016-04-25 to 2016-05-22, the last 28 days in the data. No model saw these days.</sub>

## In short

- ✅ **Trained wins, but not by much.** LightGBM scored 0.618. The best model that never saw Walmart, TimesFM 2.5, scored 0.668: 8% worse.
- ✅ **Product by product, it is a tie.** At the product × store level, TimesFM scored 0.839 and LightGBM 0.843. TimesFM had the lower error in 14,131 of the 30,490 series (46%).
- ❌ **Out of the box, the pretrained models lost to "repeat last week".** Used as they come, they scored 1.05 to 1.22, against 0.870 for repeating last week. Their median scored 1.9 to 2.1.
- ✅ **What fixed it: forecasting the totals too.** I asked the same model, still with no training, for the 70 store × department totals, and scaled the product forecasts to match them. TimesFM went from 1.148 to 0.668.
- ❌ **Where LightGBM is still better: the totals.** For total sales, LightGBM scored 0.461 and TimesFM 0.551. LightGBM sees prices, events and every series at once.
- ❌ **The blend did not help.** The 50/50 blend of TimesFM and LightGBM won on validation (0.526 against 0.539), but on test it scored 0.620 against 0.618.

### Terms

| Term | Meaning |
|---|---|
| series | The daily sales of one product in one store. M5 has 30,490 |
| zero-shot | The model forecasts data it never saw in training, with no fine-tuning |
| pretrained model (foundation model) | A neural network trained by its authors on millions of other time series. It reads the history of a series and returns the next days |
| quantiles | The pretrained models return the forecast as quantiles: 0.5 is the median, 0.9 a value that sales stay under 90% of the time |
| WRMSSE | The official M5 measure. For each of the 42,840 series of 12 levels (total, state, store, ..., product × store), the RMSE of the forecast divided by the RMSE of "same as yesterday" on its history, weighted by dollar sales. Lower is better |
| top-down reconciliation | Forecast a total, then scale the forecasts of its parts so they add up to it |
| LightGBM | Gradient boosting with decision trees, the base of most top M5 solutions |
| ETS | Exponential smoothing with a weekly season, one model per series |
| validation / test | Validation (2016-03-28 to 04-24) picks the variants and the number of LightGBM rounds. Test (2016-04-25 to 05-22) is used once, for the numbers here |

## How it works

```mermaid
flowchart LR
    D["M5: 30,490 series<br/>5 years of daily sales"] --> B["Baselines<br/>last week, mean, ETS"]
    D --> Z["Pretrained, zero-shot<br/>Chronos-2, Chronos-Bolt, TimesFM 2.5"]
    Z --> R["Top-down<br/>70 store × dept. totals"]
    D --> L["LightGBM<br/>prices, calendar, events"]
    B --> E["WRMSSE<br/>validation, then test"]
    R --> E
    L --> E
```

1. **Download** M5 and the three pretrained models at fixed revisions.
2. **Baselines.** Repeat last week (seasonal naive), the mean of the last 28 days, and ETS fitted on the last 365 days of each series.
3. **Pretrained models, zero-shot.** Each series gets its last 512 days and nothing else. Each model returns nine quantiles (0.1 to 0.9) per day. I kept two point forecasts: the median, and the mean of the nine quantiles.
4. **Top-down.** The same model forecasts the 70 store × department totals. Each product's forecast is scaled, day by day, so that its store × department adds up to that total.
5. **LightGBM.** One model for all series, trained on the last 365 days before each period, with the recipe of the M5 winners: Tweedie loss, sales lags of 28 days or more (so it forecasts all 28 days at once), rolling means, price, events and SNAP days.
6. **Score** every forecast with WRMSSE. Validation picks; test is used once.

## Results

| Model | Kind | Validation | Test |
|---|---|---|---|
| Repeat last week | baseline | 0.923 | 0.870 |
| Mean of 28 days | baseline | 1.098 | 1.082 |
| ETS | baseline | 0.786 | 0.768 |
| Chronos-Bolt small, median | zero-shot | 1.973 | 2.101 |
| Chronos-2, median | zero-shot | 1.747 | 1.912 |
| TimesFM 2.5, median | zero-shot | 1.752 | 1.883 |
| Chronos-Bolt small, mean of quantiles | zero-shot | 1.123 | 1.221 |
| Chronos-2, mean of quantiles | zero-shot | 0.926 | 1.047 |
| TimesFM 2.5, mean of quantiles | zero-shot | 1.039 | 1.148 |
| Chronos-Bolt small + top-down | zero-shot | 0.660 | 0.725 |
| Chronos-2 + top-down | zero-shot | 0.597 | 0.690 |
| **TimesFM 2.5 + top-down** | zero-shot | **0.555** | **0.668** |
| **LightGBM** | trained | 0.539 | **0.618** |
| TimesFM + top-down and LightGBM, 50/50 | blend | 0.526 | 0.620 |

LightGBM's validation number is a bit optimistic: early stopping chose its number of rounds on that same period.

### Level by level

<p align="center"><img src="docs/media/levels.png" width="760" alt="Bars of WRMSSE for each of the 12 levels on test. From total to store × department, LightGBM is lowest (0.46 to 0.66), TimesFM plus top-down next (0.55 to 0.70), ETS highest (0.69 to 0.80). At product, product × state and product × store, the three are tied around 0.84 to 0.85"></p>

At the bottom (product, product × state, product × store) the three models tie around 0.84. LightGBM pulls ahead from store × department up to the total. That is where prices, events and the link between series matter.

<p align="center"><img src="docs/media/zeros.png" width="640" alt="Bars of product × store error by share of zero-sale days. Below 50%: ETS 0.84, TimesFM 0.83, LightGBM 0.83. 95% or more: ETS 1.28, TimesFM 1.11, LightGBM 1.14"></p>

TimesFM is slightly better than LightGBM on the products that almost never sell (95% or more of days with zero sales). ETS is worst there.

### The total, day by day

<p align="center"><img src="docs/media/daily_total.png" width="820" alt="Line chart of total units sold per day in the test period, with weekend peaks. LightGBM and TimesFM plus top-down follow the actual line closely; ETS flattens the peaks. All three miss the peak of May 14 and 15, by up to 9,000 units"></p>

All three miss the weekend of May 14–15, by 5% to 15%. No event in the calendar explains it.

<p align="center"><img src="docs/media/examples.png" width="820" alt="Two example series. A steady hobbies product in Texas: TimesFM plus top-down forecasts above the actual, LightGBM and ETS closer. An intermittent household product in Wisconsin, which sells one unit on a few days: all three forecast a flat line between 0.05 and 0.13"></p>

## Why the pretrained models lost at first

The problem was not each forecast. It was their sum.

1. **The median kills sales.** A product that sells on 2 of 10 days has a median of 0. Added over 30,490 series, the median forecast left out a third of the units.
2. **The mean of the quantiles is still low, mostly on weekends.** Its sum came out 13% to 16% below the actual units, and up to 30% below on weekend days, while each product's forecast looked reasonable. WRMSSE gives half its weight to the 9 aggregate levels, so this error dominates.
3. **The fix uses the same model.** A store × department total is a smooth series, which the pretrained models forecast well. Scaling the products to match it raised the forecasts by 16% to 23% on average and cut TimesFM's error from 1.148 to 0.668.

## What went wrong along the way

| Problem | What I did |
|---|---|
| My first run kept only the median. Chronos-2 scored 1.75, twice as bad as repeating last week | Kept nine quantiles per day and compared the median with the mean of the quantiles on validation |
| Even with the mean, the sum of the forecasts came out 13–16% low, and up to 30% low on weekends, and the pretrained models still lost to repeating last week | Top-down reconciliation with the same model, on the 70 store × department totals |
| LightGBM was killed for lack of memory (4.8 GB, on a 12 GB machine shared with other work) at 540 training days | Built the features straight into a float32 matrix, and trained on 365 days: 3.4 GB |
| TimesFM 2.5 takes ~66 minutes per period on CPU, 10× Chronos-Bolt | Ran it once per period, in the background, and saved all quantiles |
| The free copy of M5 does not have the final 28 days of the competition, so my numbers cannot be compared with the leaderboard | Used the last 28 days in the data as test and the 28 days before as validation |
| The 50/50 blend won on validation but not on test | Reported LightGBM alone as the trained result. The blend stays in the table |
| The `timesfm` package (3.0.2) and `chronos-forecasting` (3.0.0) already ship newer models (TimesFM 3, Chronos-3) | Used only the three versions I had checked and downloaded |

## The data

| Dataset | Contents | Used |
|---|---|---|
| **M5 Forecasting** (Walmart, University of Nicosia / Kaggle), free copy [`kashif/M5`](https://huggingface.co/datasets/kashif/M5), revision `849da4b` | Daily unit sales of 3,049 products in 10 stores of 3 US states (CA, TX, WI), 2011-01-29 to 2016-05-22 (1,941 days); weekly prices; calendar with events and SNAP days | `sales_train_evaluation.csv` (122 MB), `calendar.csv`, `sell_prices.csv` (203 MB) |

## The models

| Model | Kind | Repository and revision | Size |
|---|---|---|---|
| **Chronos-2** (Amazon) | pretrained, zero-shot | [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2) `29ec376` | 478 MB |
| **Chronos-Bolt small** (Amazon) | pretrained, zero-shot | [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small) `772f3d2` | 191 MB |
| **TimesFM 2.5 200M** (Google) | pretrained, zero-shot | [`google/timesfm-2.5-200m-pytorch`](https://huggingface.co/google/timesfm-2.5-200m-pytorch) `1d95242` | 925 MB |
| **LightGBM** 4.7.0 | trained here | `pip install lightgbm` | — |
| **AutoETS** (statsforecast 2.1.1) | fitted here, per series | `pip install statsforecast` | — |

## How to reproduce

Linux or macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/). No GPU. About 4 GB of RAM and 2.3 GB of disk.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python scripts/01_fetch.py          # M5 and the three models, ~1.9 GB (~2 min)
python scripts/02_baselines.py      # last week, mean, ETS (~12 min)
python scripts/03_foundation.py     # three pretrained models, both periods (~3.5 h on CPU)
python scripts/03b_reconcile.py     # top-down with the same models (~5 min)
python scripts/04_lightgbm.py       # LightGBM, validation and test (~5 min)
python scripts/05_evaluate.py       # WRMSSE, levels, groups (~2 min)
python scripts/06_figures.py        # README images and video data (~1 min)
```

Times from a 16-thread laptop. Per period: Chronos-2 21–28 min, Chronos-Bolt 6–7 min, TimesFM 2.5 66 min. `03_foundation.py chronos_bolt` runs a single model. Each script has its parameters at the top.

## Repository layout

Each script is one step and reads only what the previous steps wrote.

| Script | What it does | Algorithms and techniques | Writes |
|---|---|---|---|
| [`01_fetch.py`](scripts/01_fetch.py) | Downloads M5 and the three models at fixed revisions. | Hugging Face Hub | `data/raw/`, the Hugging Face cache |
| [`02_baselines.py`](scripts/02_baselines.py) | The three baselines for both periods. | Seasonal naive, moving average, **AutoETS** (statsforecast) | `data/output/forecasts/` |
| [`03_foundation.py`](scripts/03_foundation.py) | Forecasts every series with each pretrained model, from the last 512 days. Saves nine quantiles, the median and the mean of the quantiles. | **Chronos-2**, **Chronos-Bolt**, **TimesFM 2.5**, zero-shot, quantile forecasts | `data/output/forecasts/` |
| [`03b_reconcile.py`](scripts/03b_reconcile.py) | Forecasts the 70 store × department totals with the same model and scales the product forecasts to match. | **Top-down proportional reconciliation** (hierarchical forecasting) | `data/output/forecasts/*_rec_*` |
| [`04_lightgbm.py`](scripts/04_lightgbm.py) | Builds the features and trains one model for validation and one for test. | **LightGBM**, Tweedie loss, direct multi-horizon model (lags ≥ 28 days), rolling means, early stopping | `data/output/forecasts/`, `lightgbm_log.json` |
| [`05_evaluate.py`](scripts/05_evaluate.py) | Scores everything, picks on validation, and breaks the error down by level, by share of zero days and by day. | **WRMSSE** (12 levels), RMSSE, head-to-head per series | `data/output/results.json` |
| [`06_figures.py`](scripts/06_figures.py) | Draws the README images and saves the series for the video. | matplotlib | `docs/media/*.png`, `data/output/video/` |
| [`common.py`](scripts/common.py) | Shared code: paths, periods, model revisions, loading and the WRMSSE. | Sparse aggregation matrix (SciPy) | — |

`data/` is not in git. Running the scripts rebuilds it.

## Limitations

- **One 28-day test window.** A different month could change the order between close models (for example TimesFM and Chronos-2). There is no confidence interval.
- **No comparison with the leaderboard.** The free copy ends on 2016-05-22, before the final 28 days of the competition.
- **Pretrained models saw only sales.** Chronos-2 can take prices and events as covariates. I did not use them, to keep the question "with nothing but the history".
- **512 days of context** for every pretrained model. Longer contexts could capture the yearly season better.
- **A simplified LightGBM.** One model, 365 days of training, no per-store models and no tuning beyond the number of rounds. The M5 winners used ensembles of many models.
- **The newest versions were not tested:** TimesFM 3 and Chronos-3 came out in the installed packages.

## Credits and licenses

- **Code:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), non-commercial use only.
- **Data:** M5 Forecasting – Accuracy, Walmart and the Makridakis Open Forecasting Center (University of Nicosia), through Kaggle; free copy on Hugging Face by `kashif`. Makridakis, Spiliotis and Assimakopoulos, *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting, 2022. The data are downloaded from their source, not redistributed.
- **Chronos-2 and Chronos-Bolt:** Amazon, Apache 2.0. Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024; *Chronos-2: From Univariate to Universal Forecasting*, 2025.
- **TimesFM 2.5:** Google Research, Apache 2.0. Das et al., *A decoder-only foundation model for time-series forecasting*, ICML 2024.
- **LightGBM:** Ke et al., NeurIPS 2017. **statsforecast:** Nixtla.
- **Related studies:** [shelfscope](https://github.com/escudero/shelfscope), the other half of the same LinkedIn vote: which 200 products a small store should carry.

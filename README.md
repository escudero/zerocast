# Sales forecasting: when do neural networks beat LightGBM?

**zerocast** · A personal study by [Claudio Escudero](https://claudioescudero.com) · [Português](README.pt-BR.md)

How many units of each product will a store sell each day for the next four weeks? I set aside 28 days of actual sales for 3,049 products across ten Walmart stores to check the forecasts.

LightGBM appears twice in the chart because I trained it two ways:

- **With sales, prices and a calendar**, LightGBM had the lowest overall error in the study. It also knew which product and store each sale came from.
- **With just 16 weeks of sales per forecast**, LightGBM finished behind all three neural networks I trained. N-BEATS scored **10.2% lower** than this version of LightGBM.

I used the scoring rule from the M5 forecasting competition. It measures error at 12 levels, from a single product in one store to total sales across all ten stores. **Lower scores mean better forecasts.**

![Test WRMSSE. Original LightGBM wins at 0.6180. With 112 days of sales only, N-BEATS wins at 0.7935.](docs/media/comparison.png)

[See the scores for both comparisons](docs/media/challengers.csv)

## What does each algorithm do with 16 weeks of sales?

To forecast sales for a Sunday, I'd start by looking at previous Sundays. That's one of the clues I gave LightGBM. I gave the neural networks the 112 daily sales figures in order and let them find their own patterns.

| Algorithm | How it makes a forecast |
|---|---|
| **N-BEATS** | Works in three stages. The first finds patterns in past sales. The next two look for what earlier stages missed. I add the three forecasts together. |
| **N-HiTS** | Starts with each week's peak sales, then looks for patterns over pairs of days and finally individual days. |
| **PatchTST** | Compares two-week stretches of sales to find recurring patterns. The first covers weeks 1 and 2, the next covers weeks 2 and 3, and so on. |
| **LightGBM** | Combines decision trees. For a Sunday forecast, it uses sales on the last four Sundays on record, recent sales averages and the number of days until that Sunday. |

## Can I get the store total right and still order the wrong stock?

If I forecast ten bags of coffee too many and ten bags of rice too few, the total number of units comes out exactly right. If I use that forecast to restock, I could end up with extra coffee and an empty rice shelf.

So I also checked the error for individual products in each store. Here's how that changes the ranking among the four sales-only models:

| Algorithm | Overall test error | Error by product and store |
|---|---:|---:|
| N-BEATS | **0.7935** | 0.8377 |
| N-HiTS | 0.7947 | **0.8362** |
| PatchTST | 0.8364 | 0.8399 |
| Sales-only LightGBM | 0.8834 | 0.8429 |

**N-BEATS** won overall by just 0.0012. For a restocking decision, I'd look at the last column, where **N-HiTS** had a slight edge. With only four weeks of test data, I'd run the comparison in other months before choosing between them.

I also changed how I trained LightGBM between the two rounds. I can't tell how much of the original model's advantage came from prices or the calendar alone.

[See how I trained the four models](scripts/07_challengers.py) · [See LightGBM with prices and calendar data](scripts/04_lightgbm.py)

## Why was my first TimesFM forecast so low?

I also tried three pretrained models: TimesFM 2.5, Chronos-2 and Chronos-Bolt. I gave each one 512 days of sales for each product in each store, with no additional training on Walmart data. The first problem showed up when I added the forecasts together.

Imagine a store that sells one pack of cookies on Tuesday, one on Friday and none on the other eight days of a ten-day period. The median is zero. Now imagine a hundred products selling at that rate. Their medians still add up to zero, but the store sells **20 units a day on average**.

For every 100 units the ten stores sold over the 28 test days, TimesFM predicted roughly:

- **69 units** when I used the median for each product.
- **84 units** when I averaged the nine estimates the model gave me for each product and day, from low to high.
- **95 units** when I also asked it to forecast department totals and scaled the product forecasts to match.

Those figures describe total sales volume. On the M5 scorecard, TimesFM's error fell from **1.8827 to 0.6680**. I tried the same three approaches with both Amazon models.

![TimesFM's error fell from 1.8827 to 1.1480 and then to 0.6680. After the department adjustment, Chronos-2 without a calendar scored 0.6900 and Chronos-Bolt 0.7253. Original LightGBM scored 0.6180.](docs/media/scales.png)

### When the adjustment made a product forecast worse

On May 8 at a Texas store, the forecasts for one department's products added up to 311 units. Asked about the department as a whole, TimesFM predicted 410. I increased every product forecast by the same proportion, about 32%. That's the *top-down* adjustment.

For one product, the forecast went from 24 units to 31. **The store sold 19.** The weighted average error across products and stores also rose slightly, from 0.8313 to 0.8392. The overall score improved thanks to better forecasts for [store, state and department totals](docs/media/levels.png).

[Follow two products](docs/media/examples.png) · [What if a product rarely sells?](docs/media/zeros.png) · [See the adjustment in Python](scripts/03b_reconcile.py)

## How much did a calendar help Chronos-2?

In the previous run, Chronos-2 only saw sales. This time I added a calendar when forecasting department totals. I kept each product's share of those totals fixed. The model now knew the weekday, the day of the month, whether an event was scheduled and each state's SNAP benefit dates.

The error fell from **0.6900 to 0.6583**. Chronos-2 overtook TimesFM (0.6680) to become the best pretrained model in this study. Its error was still 6.5% higher than the original LightGBM's (0.6180).

[See how I added the calendar](scripts/07b_calendar.py)

## Which Sunday would I need more stock for?

TimesFM expected the ten stores to sell more on Mother's Day. LightGBM picked the following Sunday. Both forecasts used sales through April 24, 2016.

![TimesFM expects more sales on May 8 than May 15. LightGBM gets the direction right but undershoots the peak.](docs/media/hero.png)

| Sunday | Units sold | Adjusted TimesFM 2.5 | Original LightGBM |
|---|---:|---:|---:|
| May 8 · Mother's Day | 45,609 | 52,257 | 44,292 |
| May 15 | 59,921 | 50,968 | 52,532 |

The stores sold **14,312 more units** on the second Sunday. LightGBM got the direction right but still fell **7,389 units short** of actual sales on May 15.

[Check the daily forecasts](docs/media/daily.csv) · [Browse all 14 scores from the first round](docs/media/scores.csv)

<details>
<summary>How I trained the models and checked the forecasts</summary>

**Dates.** I used March 28 to April 24, 2016 to choose model settings (validation) and April 25 to May 22 to measure the results (test). I'd already seen some test scores when I decided to investigate the totals and run the additional comparisons. These are exploratory results from the same period. The available data end before the competition's private scoring period.

**Scoring.** I used M5's WRMSSE. For each series I divided the mean squared forecast error by the mean squared daily change since its first sale, then took the square root. Within each level I weighted series by revenue over the preceding 28 days. I averaged the 12 level scores. The result isn't a percentage.

**Original LightGBM.** I trained one model across all ten stores with 365 days of examples and earlier history for rolling averages. Each round adds a tree to correct errors left by earlier trees. I chose 156 rounds on validation with Tweedie loss. I used weekly prices from the dataset, including those for the forecast period.

To forecast Sunday, May 22, I used sales from five Sundays: April 24, 17, 10 and 3, and March 27. Those are lags of 28, 35, 42, 49 and 56 days. That let me forecast four weeks at once without feeding one week's predictions into the next.

**Models using 112 days of history per forecast.** I trained compact versions of all three networks from scratch in PyTorch with seed 7 and 1,200 AdamW updates in batches of 256 normalized windows. LightGBM used 50,000 windows, one row per forecast day and 156 rounds with Tweedie loss. For each fit I sampled examples from the last 365 eligible start dates.

| Algorithm | Validation | Test |
|---|---:|---:|
| N-BEATS | 0.8253 | 0.7935 |
| N-HiTS | 0.8361 | 0.7947 |
| PatchTST | 0.8631 | 0.8364 |
| Mean of the three networks | 0.8387 | 0.8050 |
| Sales-only LightGBM | 0.8918 | 0.8834 |

**Pretrained models.** I used nine quantiles, from the 10th through the 90th percentile, for each of the 30,490 product and store combinations. For the *top-down* adjustment, I made a second forecast for each of seven departments in each store, or 70 totals per day. I can't verify whether the authors used M5 during pretraining.

In the May 8 example at store `TX_3`, I divided the `HOBBIES_1` department forecast (410.42) by the sum of the product forecasts (310.53). I multiplied each forecast by that factor, about 1.322. The forecast for `HOBBIES_1_158` went from 23.64 to 31.24.

```python
# One department, one store, one day. Leave all-zero forecasts alone.
if products.sum() > 0:
    products = products * (department_total / products.sum())
```

**First round.** TimesFM had the lowest validation error among the pretrained models without calendar inputs. A 50/50 blend of TimesFM and LightGBM won validation (0.5261), but it finished behind LightGBM alone on test (0.6199 versus 0.6180).

| Method | Overall test error | Error by product and store |
|---|---:|---:|
| Repeat last week | 0.8697 | 1.1004 |
| Exponential smoothing (ETS) | 0.7684 | 0.8506 |
| TimesFM 2.5 with department adjustment | 0.6680 | 0.8392 |
| Original LightGBM | 0.6180 | 0.8427 |

</details>

<details>
<summary>Reproduce the study: data, commands and scripts</summary>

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
| **N-BEATS, N-HiTS and PatchTST** | compact versions I trained in PyTorch | [`07_challengers.py`](scripts/07_challengers.py) | — |
| **AutoETS** (statsforecast 2.1.1) | fitted here, per series | `pip install statsforecast` | — |

## How to reproduce

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). No GPU. I used a 12 GB laptop.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python scripts/01_fetch.py          # M5 and the three models, ~1.9 GB (~2 min)
python scripts/02_baselines.py      # last week, mean, ETS (~12 min)
python scripts/03_foundation.py     # three pretrained models, both periods (~10 h logged on CPU)
python scripts/03b_reconcile.py     # top-down with the same models (~5 min)
python scripts/04_lightgbm.py       # LightGBM, validation and test (~5 min)
python scripts/05_evaluate.py       # WRMSSE, levels, groups (~2 min)
python scripts/06_figures.py        # README images and video data (~1 min)
python scripts/07_challengers.py    # N-BEATS, N-HiTS, PatchTST, LightGBM (~5 min)
python scripts/07b_calendar.py      # Chronos-2 + SNAP (~1 min)
python scripts/08_compare.py        # WRMSSE
python scripts/09_scoreboard.py     # comparison.png
```

On my laptop, Chronos-2 took 21–28 minutes per period and Chronos-Bolt took 6–7 minutes. TimesFM 2.5 took 8 hours and 6 minutes for validation and 1 hour and 6 minutes for test. Each script has its parameters at the top.

## Repository layout

Scripts 01–06 reproduce the first comparison. Scripts 07–09 add the 16-week sales-only experiment and the Chronos-2 calendar test.

| Script | What it does | Algorithms and techniques | Writes |
|---|---|---|---|
| [`01_fetch.py`](scripts/01_fetch.py) | Downloads M5 and the three models at fixed revisions. | Hugging Face Hub | `data/raw/`, the Hugging Face cache |
| [`02_baselines.py`](scripts/02_baselines.py) | Makes three simple forecasts to use as benchmarks. | Seasonal naive, moving average, **AutoETS** (statsforecast) | `data/output/forecasts/` |
| [`03_foundation.py`](scripts/03_foundation.py) | Forecasts every series with each pretrained model, from the last 512 days. Saves nine quantiles, the median and the mean of the quantiles. | **Chronos-2**, **Chronos-Bolt**, **TimesFM 2.5**, zero-shot, quantile forecasts | `data/output/forecasts/` |
| [`03b_reconcile.py`](scripts/03b_reconcile.py) | Forecasts the 70 store × department totals with the same model and scales the product forecasts to match. | **Top-down proportional reconciliation** (hierarchical forecasting) | `data/output/forecasts/*_rec_*` |
| [`04_lightgbm.py`](scripts/04_lightgbm.py) | Builds the features and trains one model for validation and one for test. | **LightGBM**, Tweedie loss, direct multi-horizon model (lags ≥ 28 days), rolling means, early stopping | `data/output/forecasts/`, `lightgbm_log.json` |
| [`05_evaluate.py`](scripts/05_evaluate.py) | Compares forecasts by day, by M5 level and by how often a product sells nothing. | **WRMSSE** (12 levels), RMSSE, head-to-head per series | `data/output/results.json` |
| [`06_figures.py`](scripts/06_figures.py) | Draws the README images and saves the series for the video. | matplotlib | `docs/media/*.png`, `docs/media/*.csv`, `data/output/video/` |
| [`07_challengers.py`](scripts/07_challengers.py) | Trains four models to forecast 28 days from 112 days of sales. | N-BEATS, N-HiTS, PatchTST, LightGBM | `data/output/forecasts/`, `challenger_seconds.json` |
| [`07b_calendar.py`](scripts/07b_calendar.py) | Uses the calendar to forecast sales for seven departments in each of ten stores. | Chronos-2 + SNAP, top-down | `data/output/forecasts/chronos2_calendar_*` |
| [`08_compare.py`](scripts/08_compare.py) | Compares nine setups on the validation and test periods. | WRMSSE | `docs/media/challengers.csv` |
| [`09_scoreboard.py`](scripts/09_scoreboard.py) | Draws the opening chart in English and Portuguese. | matplotlib | `docs/media/comparison*.png` |
| [`common.py`](scripts/common.py) | Shared code: paths, periods, model revisions, loading and the WRMSSE. | Sparse aggregation matrix (SciPy) | — |

`data/` is not in git. Running the scripts rebuilds it.

</details>

## Credits and licenses

- **Code:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), non-commercial use only.
- **Data:** M5 Forecasting – Accuracy, Walmart and the Makridakis Open Forecasting Center (University of Nicosia), through Kaggle; free copy on Hugging Face by `kashif`. Makridakis, Spiliotis and Assimakopoulos, *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting, 2022. The data are downloaded from their source, not redistributed.
- **Chronos-2 and Chronos-Bolt:** Amazon, Apache 2.0. Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024; *Chronos-2: From Univariate to Universal Forecasting*, 2025.
- **TimesFM 2.5:** Google Research, Apache 2.0. Das et al., *A decoder-only foundation model for time-series forecasting*, ICML 2024.
- **LightGBM:** Ke et al., NeurIPS 2017. **statsforecast:** Nixtla.
- **[N-BEATS](https://arxiv.org/abs/1905.10437)** (Oreshkin et al., ICLR 2020), **[N-HiTS](https://arxiv.org/abs/2201.12886)** (Challu et al., AAAI 2023), **[PatchTST](https://arxiv.org/abs/2211.14730)** (Nie et al., ICLR 2023).

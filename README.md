# Sales forecasting: when do neural networks beat LightGBM?

**zerocast** · A personal study by [Claudio Escudero](https://claudioescudero.com) · [Português](README.pt-BR.md)

LightGBM with prices, calendar and product IDs won on Walmart sales. When I gave four models only the last 112 days of sales, that round's LightGBM finished last. N-BEATS reduced error by **10.2%** relative to it.

![Test WRMSSE. Original LightGBM wins at 0.6180. With 112 days of sales only, N-BEATS wins at 0.7935.](docs/media/comparison.png)

[Scores by level and period](docs/media/challengers.csv) · [Neural training](scripts/07_challengers.py) · [Chronos-2 with calendar](scripts/07b_calendar.py)

## What does each algorithm do with 16 weeks of sales?

I trained three compact PyTorch variants from scratch to predict the next 28 days for each product in each store. That's 30,490 series. I gave this round's LightGBM the same input window.

| Algorithm | How it uses the 16 weeks | Validation | Test | Test: product × store |
|---|---|---:|---:|---:|
| N-BEATS | Each block explains part of the history and passes the residual to the next. I add the three forecasts. | 0.8253 | **0.7935** | 0.8377 |
| N-HiTS | Pools over 7, 2 and 1 days. Interpolation turns the coarser forecasts back into daily values. | 0.8361 | 0.7947 | **0.8362** |
| PatchTST | Splits the series into 15 overlapping two-week patches a week apart. Attention connects the patches. | 0.8631 | 0.8364 | 0.8399 |
| Sales-only LightGBM | Uses recent same-weekday sales, rolling averages and the forecast horizon. | 0.8918 | 0.8834 | 0.8429 |

Validation picked N-BEATS. It beat N-HiTS by just 0.0012 on test. Averaging the three networks scored 0.8050. With one test window and one seed, I wouldn't count on that small lead holding up.

The networks used 1,200 AdamW updates with batches of 256 normalized windows. LightGBM used 50,000 windows, one row per horizon and 156 rounds with Tweedie loss. Each fit sampled from the last 365 eligible forecast origins. Features and training budgets also changed from the original LightGBM. I can't attribute its advantage to calendar inputs alone.

## What if Chronos-2 knows the date?

I kept product shares fixed and changed only the forecasts for the 70 store and department totals. I supplied weekday, day of month, an event flag and the state's SNAP benefit calendar. Without fine-tuning, error fell from **0.6900 to 0.6583**. That beat reconciled TimesFM (0.6680) but remained 6.5% above the original LightGBM (0.6180).

I reused the original dates after seeing the first results. This is an exploratory comparison. The chart below shows the original experiment before adding calendar inputs to Chronos-2.

![M5 test WRMSSE: direct LightGBM 0.618; after top-down reconciliation, TimesFM 0.668, Chronos-2 0.690 and Chronos-Bolt 0.725.](docs/media/scales.png)

[Reconciliation in Python](scripts/03b_reconcile.py) · [LightGBM training](scripts/04_lightgbm.py) · [All scores](docs/media/scores.csv)

## 1. Where did a third of the sales go?

Imagine a hundred products that each sell one unit on two days out of ten. Each product's median is zero. Adding the medians, I'd expect no sales. Going by historical averages, I'd expect twenty units.

Across Walmart's 30,490 series, the TimesFM medians added up to just 69% of the units sold on test. I averaged nine quantiles instead, from the 10th to the 90th percentile. That approximates the mean but leaves out the tails. I got to 84% of units sold. Still short.

## 2. How do you reconcile 30,490 forecasts with 70 totals?

I ran the same model at two scales. First, one product per store. Then, the total for each department in each store. For each day I kept each product's predicted share but replaced the sum with the department forecast.

```python
# One department, one store, one day. Leave all-zero forecasts alone.
if products.sum() > 0:
    products = products * (department_total / products.sum())
```

On **May 8** at `TX_3`, product forecasts in `HOBBIES_1` added up to 310.53 units. TimesFM predicted 410.42 for the department. I multiplied the forecasts by **1.322**. The prediction for `HOBBIES_1_158` went from 23.64 to 31.24. The store sold **19**.

The correction went the wrong way for that product. Even across all products, the product-by-store error rose slightly, from 0.831 to 0.839. The gain came from the [aggregate levels of M5](docs/media/levels.png).

## 3. How does LightGBM forecast four weeks without tomorrow's sales?

I trained one tree model across all stores. Each round adds a tree to reduce the loss left by earlier trees. I chose Tweedie loss for the combination of frequent zeros and occasional large sales. Validation picked 156 rounds.

To forecast **May 22**, the last test day, I used sales from April 24, 17, 10 and 3 and March 27. Those are lags of 28, 35, 42, 49 and 56 days. The 7- to 112-day rolling averages also end on April 24. That lets me forecast all 28 days at once without feeding predictions back into the model.

TimesFM received 512 days of sales with no fine-tuning. LightGBM got 365 days of training examples per fit, earlier history for rolling averages, prices, calendar information and events. I compared complete approaches, so I can't isolate the effect of training alone.

| Test error · lower is better | M5 score | Product × store only |
|---|---:|---:|
| Repeat last week | 0.870 | 1.100 |
| Exponential smoothing (ETS) | 0.768 | 0.851 |
| TimesFM 2.5 with department adjustment | 0.668 | **0.839** |
| LightGBM | **0.618** | 0.843 |

TimesFM's M5 score was 8.1% worse than LightGBM's. If I only cared about individual products in each store, I'd pick TimesFM by a hair. The M5 score gives each of 12 levels equal weight, so getting the totals right changes the result.

[Compare all 12 levels](docs/media/levels.png) · [Follow two products](docs/media/examples.png) · [What if a product rarely sells?](docs/media/zeros.png)

## Two Sundays the models saw differently

On Mother's Day 2016, ten stores sold **45,609 units**. The following Sunday they sold **59,921**. If I'd planned those two days with TimesFM, I'd have expected the bigger weekend on the wrong Sunday.

![TimesFM expects more sales on May 8 than May 15. LightGBM gets the direction right but undershoots the peak.](docs/media/hero.png)

| Sunday | Units sold | Adjusted TimesFM 2.5 | LightGBM |
|---|---:|---:|---:|
| May 8 | 45,609 | 52,257 | 44,292 |
| May 15 | 59,921 | 50,968 | 52,532 |

[Check the daily forecasts](docs/media/daily.csv) · [Browse all 14 scores](docs/media/scores.csv)

Both forecasts start from the same cutoff: April 24. LightGBM got the direction right but still fell **7,389 units short** on the second Sunday. The dataset calendar lists no event that day.

<details>
<summary>How I scored forecasts and what I knew when I made my choices</summary>

I used M5's WRMSSE. For each series I divided the mean squared forecast error by the mean squared daily change since its first sale, then took the square root. Within each level I weighted series by revenue over the preceding 28 days. I averaged the 12 level scores. The result isn't a percentage.

Validation ran from March 28 to April 24, 2016. Test ran from April 25 to May 22. Validation picked 156 rounds for LightGBM and TimesFM among the pretrained models. A 50/50 blend won validation (0.526) but scored 0.620 on test.

I'd already seen Chronos test errors when I started investigating the totals. I treat reconciliation as exploratory. I'd need another window to confirm the gain. The available data end before the competition's private scoring period. I also can't verify whether M5 was part of the networks' original pretraining data.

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

Times from a 16-thread laptop. Per period: Chronos-2 21–28 min, Chronos-Bolt 6–7 min, TimesFM 2.5 486 min (val), 66 min (test). `03_foundation.py chronos_bolt` runs a single model. Each script has its parameters at the top.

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
| [`06_figures.py`](scripts/06_figures.py) | Draws the README images and saves the series for the video. | matplotlib | `docs/media/*.png`, `docs/media/*.csv`, `data/output/video/` |
| [`07_challengers.py`](scripts/07_challengers.py) | 112 → 28 | N-BEATS, N-HiTS, PatchTST, LightGBM | `data/output/forecasts/`, `challenger_seconds.json` |
| [`07b_calendar.py`](scripts/07b_calendar.py) | 70 × 28 | Chronos-2 + SNAP, top-down | `data/output/forecasts/chronos2_calendar_*` |
| [`08_compare.py`](scripts/08_compare.py) | 9 × 2 | WRMSSE | `docs/media/challengers.csv` |
| [`09_scoreboard.py`](scripts/09_scoreboard.py) | CSV → PNG | matplotlib | `docs/media/comparison*.png` |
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

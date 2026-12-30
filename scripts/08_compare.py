"""Run after both 07 scripts: python scripts/08_compare.py

Use the original M5 scorer and compare matched sales-only inputs. No test tuning.
"""

import numpy as np
import pandas as pd
from common import H, MEDIA, PERIODS, RAW, WRMSSE, load_forecast, load_sales

NEURAL = ["nbeats", "nhits", "patchtst"]
MODELS = ["lightgbm", "timesfm_rec", "chronos2_rec", "chronos2_calendar", "lgb_sales", *NEURAL]


def evaluate(ids, sales, calendar, period, start):
    # Only the preceding four weeks contribute to the M5 revenue weights.
    weeks = calendar.iloc[start - H - 1 : start - 1].wm_yr_wk
    prices = pd.concat(
        [
            chunk[chunk.wm_yr_wk.isin(weeks)]
            for chunk in pd.read_csv(RAW / "sell_prices.csv", chunksize=250000)
        ]
    )
    metric = WRMSSE(ids, sales, prices, calendar, start)
    assert metric.S.shape == (42840, 30490) and np.isclose(metric.w.sum(), 1)
    actual = sales[:, start - 1 : start - 1 + H]
    predictions = {m: load_forecast(m, period, ids) for m in MODELS}
    predictions["neural_mean"] = np.mean([predictions[m] for m in NEURAL], axis=0)
    results = {}
    for name, forecast in predictions.items():
        assert np.isfinite(forecast).all() and forecast.shape == actual.shape
        levels = metric(actual, forecast, per_level=True)
        score = metric(actual, forecast)
        assert np.isclose(score, np.mean(list(levels.values())))
        results[name] = {
            period: score,
            period + "_product_store": levels[12],
            period + "_total": levels[1],
        }
    return pd.DataFrame.from_dict(results, orient="index")


if __name__ == "__main__":
    ids, sales = load_sales()
    calendar = pd.read_csv(RAW / "calendar.csv")
    validation = evaluate(ids, sales, calendar, "val", PERIODS["val"])
    chosen = validation.loc[NEURAL, "val"].idxmin()
    print("Best individual neural challenger on validation:", chosen, flush=True)
    test = evaluate(ids, sales, calendar, "test", PERIODS["test"])
    table = validation.join(test)
    table["test_pct_vs_original"] = 100 * (table.test / table.loc["lightgbm", "test"] - 1)
    print(table.round(5).to_string())
    MEDIA.mkdir(parents=True, exist_ok=True)
    table.to_csv(MEDIA / "challengers.csv", index_label="model", float_format="%.7f")

"""python scripts/07b_calendar.py after 03_foundation.py.

Keep Chronos-2 product shares fixed; add known calendar inputs at department level only.
"""

import importlib
import time
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from common import FC, H, MODELS, PERIODS, RAW, ID_COLS, save_forecast

reconcile = importlib.import_module("03b_reconcile").reconcile
CONTEXT = 512


def inputs(series, state, calendar):
    angle = 2 * np.pi * calendar.wday.to_numpy() / 7
    features = {
        "weekly_sin": np.sin(angle),
        "weekly_cos": np.cos(angle),
        "snap": calendar["snap_" + state].to_numpy(),
        "event": calendar.event_name_1.notna().to_numpy(),
        "month_day": pd.to_datetime(calendar.date).dt.day.to_numpy(),
    }
    return {
        "target": series,
        "past_covariates": {k: v[:-H].astype("float32") for k, v in features.items()},
        "future_covariates": {k: v[-H:].astype("float32") for k, v in features.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(3)
    repo, rev = MODELS["chronos2"]
    sales = RAW / "sales_train_evaluation.csv"
    ids = pd.read_csv(sales, usecols=ID_COLS)
    cal = pd.read_csv(RAW / "calendar.csv")
    codes, groups = pd.factorize(ids.store_id + "|" + ids.dept_id)
    histories = {}
    for period, start in PERIODS.items():
        days = [f"d_{d}" for d in range(start - CONTEXT, start)]
        histories[period] = np.zeros((len(groups), CONTEXT), np.float32)
        for chunk in pd.read_csv(sales, usecols=days, chunksize=1000, dtype=np.float32):
            np.add.at(histories[period], codes[chunk.index], chunk.to_numpy())
    model = BaseChronosPipeline.from_pretrained(
        repo, revision=rev, device_map="cpu", dtype=torch.float32
    )
    for period, start in PERIODS.items():
        t = time.monotonic()
        cut = start - 1
        agg = histories[period]
        calendar = cal.iloc[cut - CONTEXT : cut + H]
        tasks = [inputs(row, g[:2], calendar) for row, g in zip(agg, groups)]
        q, _ = model.predict_quantiles(tasks, prediction_length=H, batch_size=24)
        top = torch.stack([x[0] for x in q]).clamp_min(0).mean(-1).numpy()
        bottom = np.load(FC / f"chronos2_{period}_quantiles.npy").astype("float32").mean(-1)
        forecast = reconcile(bottom, top, codes)
        totals = np.zeros_like(top)
        np.add.at(totals, codes, forecast)
        np.testing.assert_allclose(totals, top, rtol=1e-5)
        save_forecast("chronos2_calendar", period, ids, forecast)
        print(period, top.shape, round(time.monotonic() - t, 1), "seconds")

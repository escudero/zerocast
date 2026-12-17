"""Step 2: simple baselines, with no machine learning.

  python scripts/02_baselines.py

  last_week    repeat the last 7 days (seasonal naive)
  mean_28      the mean of the last 28 days, every day
  ets          exponential smoothing (AutoETS, weekly season) fitted per series by statsforecast
"""
import time

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS

from common import H, OUT, PERIODS, load_sales, read_json, save_forecast, write_json

# --- parameters -------------------------------------------------------------------------------
ETS_CONTEXT = 365      # days of history for ETS
N_JOBS = 8
# -----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    ids, y = load_sales()
    log_path = OUT / "baselines_log.json"
    log = read_json(log_path) if log_path.exists() else {}
    for period, start in PERIODS.items():
        hist = y[:, : start - 1]
        save_forecast("last_week", period, ids, np.tile(hist[:, -7:], 4))
        save_forecast("mean_28", period, ids, np.repeat(hist[:, -28:].mean(1, keepdims=True), H, 1))

        ctx = hist[:, -ETS_CONTEXT:]
        df = pd.DataFrame({
            "unique_id": np.repeat(ids["id"].to_numpy(), ETS_CONTEXT),
            "ds": np.tile(np.arange(ETS_CONTEXT), len(ids)),
            "y": ctx.ravel()})
        t0 = time.time()
        sf = StatsForecast(models=[AutoETS(season_length=7)], freq=1, n_jobs=N_JOBS)
        fc = sf.forecast(df=df, h=H)
        f = fc.pivot(index="unique_id", columns="ds", values="AutoETS").loc[ids["id"]].to_numpy()
        save_forecast("ets", period, ids, np.clip(f, 0, None))
        log[f"ets_{period}"] = {"seconds": round(time.time() - t0, 1)}
        write_json(log_path, log)
        print(period, "ETS", log[f"ets_{period}"])

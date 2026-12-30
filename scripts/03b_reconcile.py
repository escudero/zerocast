"""Step 3b: fix the sum of the zero-shot forecasts with the same model, still zero-shot.

  python scripts/03b_reconcile.py            # all models, both periods (~2 min on CPU)

The pretrained models forecast each product x store well, but the sum of 30,490 forecasts
comes out 13-16% low, and up to 30% low on weekend days. Here the same model also
forecasts the 70 store x department totals (it sees only their history). Then each product's
forecast is scaled, day by day, so that its store x department adds up to that total.
This is top-down proportional reconciliation (a hierarchical forecasting technique).

Writes <model>_rec for each model.
"""
import importlib

import numpy as np
import pandas as pd
import torch

from common import FC, MODELS, PERIODS, load_sales, save_forecast

foundation = importlib.import_module("03_foundation")

# --- parameters -------------------------------------------------------------------------------
GROUP = ["store_id", "dept_id"]
# -----------------------------------------------------------------------------------------------

def reconcile(bottom, top, codes):
    """Preserve each product's share of its department for each forecast day."""
    sums = np.zeros_like(top)
    np.add.at(sums, codes, bottom)
    # With no forecast demand there are no shares to redistribute. Leave zeros alone.
    factors = np.divide(top, np.maximum(sums, 1e-6), out=np.ones_like(top), where=sums > 0)
    return bottom * factors[codes]


if __name__ == "__main__":
    torch.set_num_threads(foundation.THREADS)
    ids, y = load_sales()
    codes, groups = pd.factorize(ids[GROUP].astype(str).agg("|".join, axis=1))
    agg = np.zeros((len(groups), y.shape[1]), np.float32)
    np.add.at(agg, codes, y)
    for key in MODELS:
        run = (foundation.timesfm_forecaster() if key == "timesfm"
               else foundation.chronos_forecaster(key))
        for period, start in PERIODS.items():
            ctx = agg[:, start - 1 - foundation.CONTEXT: start - 1]
            top = np.clip(run(ctx), 0, None).mean(-1)                 # groups x H
            q = np.load(FC / f"{key}_{period}_quantiles.npy").astype(np.float32)
            bottom = q.mean(-1)                                       # series x H
            adjusted = reconcile(bottom, top, codes)
            save_forecast(f"{key}_rec", period, ids, adjusted)
            print(key, period, "forecast units", float(adjusted.sum()))

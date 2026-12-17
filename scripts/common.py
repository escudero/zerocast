"""Shared paths, periods and the M5 accuracy measure (WRMSSE) for the zerocast scripts.

Periods (M5 day numbers, d_1 = 2011-01-29):
  validation: d_1886..d_1913 (2016-03-28 to 2016-04-24)
  test:       d_1914..d_1941 (2016-04-25 to 2016-05-22), the last 28 days in the data. This was
              the public leaderboard period of the M5 competition; the final (private) 28 days
              are not in the free copy.
A model forecasting validation only sees days up to d_1885; for test, days up to d_1913.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "output"
FC = OUT / "forecasts"            # one parquet per (model, period): series x 28 days
MEDIA = ROOT / "docs" / "media"

H = 28
PERIODS = {"val": 1886, "test": 1914}     # first forecast day of each period
LAST_DAY = 1941
SEED = 7

MODELS = {  # key: (Hugging Face repo, revision)
    "chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
    "chronos_bolt": ("amazon/chronos-bolt-small", "772f3d25d38aec6d914c8949dab4462e2d46f5d8"),
    "timesfm": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
}

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_plain))


def read_json(path):
    return json.loads(Path(path).read_text())


def _plain(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    raise TypeError(type(x))


def load_sales():
    """The 30,490 series (product x store): id columns and a float32 matrix of daily sales."""
    df = pd.read_csv(RAW / "sales_train_evaluation.csv")
    ids = df[ID_COLS].copy()
    y = df[[f"d_{i}" for i in range(1, LAST_DAY + 1)]].to_numpy(np.float32)
    return ids, y


def save_forecast(name, period, ids, f):
    FC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.asarray(f, np.float32), index=ids["id"],
                 columns=[f"F{i}" for i in range(1, H + 1)]).to_parquet(FC / f"{name}_{period}.parquet")


def load_forecast(name, period, ids):
    return pd.read_parquet(FC / f"{name}_{period}.parquet").loc[ids["id"]].to_numpy(np.float32)


class WRMSSE:
    """The official M5 accuracy measure, over its 12 levels of aggregation.

    For each of the 42,840 series (from total sales down to product x store), the RMSSE is
    the RMSE of the 28-day forecast divided by the RMSE of the naive one-day-ahead forecast on
    that series' history (from its first sale). Each series weighs by its dollar sales in the
    last 28 days before the forecast; each level weighs 1/12.
    """
    LEVELS = [[], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"], ["state_id", "cat_id"],
              ["state_id", "dept_id"], ["store_id", "cat_id"], ["store_id", "dept_id"],
              ["item_id"], ["item_id", "state_id"], ["item_id", "store_id"]]

    def __init__(self, ids, y, prices, calendar, start):
        n = len(ids)
        mats = []
        for keys in self.LEVELS:
            if keys:
                g = ids[keys].astype(str).agg("|".join, axis=1)
                codes, _ = pd.factorize(g)
            else:
                codes = np.zeros(n, int)
            mats.append(sparse.csr_matrix((np.ones(n), (codes, np.arange(n))),
                                          shape=(codes.max() + 1, n)))
        self.S = sparse.vstack(mats).tocsr()
        level = np.concatenate([np.full(m.shape[0], i) for i, m in enumerate(mats)])

        hist = y[:, : start - 1]
        agg = self.S @ hist
        scale = np.empty(agg.shape[0])
        for i, row in enumerate(agg):
            nz = np.flatnonzero(row)
            r = row[nz[0]:] if len(nz) else row
            scale[i] = np.mean(np.diff(r) ** 2) if len(r) > 1 else 1.0
        self.scale = np.where(scale > 0, scale, 1.0)

        # dollar sales of each product x store in the 28 days before the forecast
        days = calendar.set_index("d")["wm_yr_wk"]
        last = [f"d_{i}" for i in range(start - H, start)]
        wk = days.loc[last].to_numpy()
        p = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk",
                               values="sell_price")
        key = pd.MultiIndex.from_frame(ids[["store_id", "item_id"]])
        pr = p.reindex(key)[wk].to_numpy()
        dollars = np.nansum(y[:, start - 1 - H: start - 1] * np.nan_to_num(pr), axis=1)
        agg_d = self.S @ dollars
        w = np.zeros_like(agg_d)
        for i in range(len(mats)):
            m = level == i
            w[m] = agg_d[m] / agg_d[m].sum() / len(mats)
        self.w = w
        self.level = level

    def __call__(self, actual, forecast, per_level=False):
        err = self.S @ (actual - forecast)
        rmsse = np.sqrt(np.mean(err ** 2, axis=1) / self.scale)
        if per_level:
            return {i + 1: float((self.w * rmsse)[self.level == i].sum() * 12)
                    for i in range(12)}
        return float(np.sum(self.w * rmsse))

    def bottom_contrib(self, actual, forecast):
        """Weighted RMSSE of each product x store series (level 12)."""
        err = actual - forecast
        rmsse = np.sqrt(np.mean(err ** 2, axis=1) / self.scale[self.level == 11])
        return rmsse

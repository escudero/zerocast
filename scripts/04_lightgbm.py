"""Step 4: LightGBM trained on M5, with calendar, price and event features.

  python scripts/04_lightgbm.py

One global model for all 30,490 series, in the spirit of the M5 winners:
  - Tweedie loss (many zeros, a long tail of big sales)
  - only lags of 28 days or more, so the same model forecasts all 28 days at once with no
    recursion (a "non-recursive" or direct model)
  - features: product, department, category, store and state; lags and rolling means of sales;
    weekday, month, events and SNAP days (food stamps); price, price change and relative price

The number of boosting rounds is chosen with early stopping on the validation period. For the
test period the model is trained again, 28 days later, with that number of rounds.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import H, OUT, PERIODS, RAW, SEED, load_sales, save_forecast, write_json

# --- parameters -------------------------------------------------------------------------------
TRAIN_DAYS = 365          # days of training rows before each period (RAM: 12 GB machine)
LAGS = [28, 35, 42, 49, 56]
WINDOWS = [7, 14, 28, 56, 112]
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05,
              num_leaves=255, min_data_in_leaf=100, feature_fraction=0.7,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=0.1, verbose=-1, seed=SEED,
              num_threads=16)
MAX_ROUNDS = 3000
# -----------------------------------------------------------------------------------------------

CATS = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1", "event_type_1"]


def calendar_and_prices(ids):
    cal = pd.read_csv(RAW / "calendar.csv")
    cal["day"] = cal["d"].str[2:].astype(int)
    cal = cal.set_index("day")
    prices = pd.read_csv(RAW / "sell_prices.csv")
    p = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    p = p.reindex(pd.MultiIndex.from_frame(ids[["store_id", "item_id"]]))
    days = np.arange(1, len(cal) + 1)
    P = p[cal.loc[days, "wm_yr_wk"].to_numpy()].to_numpy(np.float32)     # series x day
    return cal, P


FEATURES = (["item_id", "dept_id", "cat_id", "store_id", "state_id"]
            + [f"lag_{k}" for k in LAGS] + [f"rmean_{w}" for w in WINDOWS]
            + ["age", "wday", "month", "mday", "event_name_1", "event_type_1", "snap", "price",
               "price_rel", "price_change"])


def features(ids, y, cal, P, days):
    """Feature matrix (float32) for every series and every day in `days` (1-based day numbers).

    Rows are day-major: row = k * n_series + series. Filled in place to keep the RAM low."""
    n = len(ids)
    X = np.empty((len(days) * n, len(FEATURES)), np.float32)
    col = {f: j for j, f in enumerate(FEATURES)}
    csum = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(y, axis=1)], axis=1)
    started = np.argmax(y > 0, axis=1) + 1                      # first day with a sale
    item_mean_price = np.nanmean(P, axis=1)
    codes = {c: pd.factorize(ids[c])[0] for c in ["item_id", "dept_id", "cat_id", "store_id",
                                                  "state_id"]}
    ev_name = pd.factorize(cal["event_name_1"])[0]
    ev_type = pd.factorize(cal["event_type_1"])[0]
    state = ids["state_id"].to_numpy()
    snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in ["CA", "TX", "WI"]])
    st = np.select([state == "CA", state == "TX"], [0, 1], 2)
    for k, d in enumerate(days):
        i = d - 1                                               # column of day d
        r = slice(k * n, (k + 1) * n)
        for c in codes:
            X[r, col[c]] = codes[c]
        for lag in LAGS:
            X[r, col[f"lag_{lag}"]] = y[:, i - lag]
        for w in WINDOWS:
            X[r, col[f"rmean_{w}"]] = (csum[:, i - 28 + 1] - csum[:, i - 28 + 1 - w]) / w
        X[r, col["age"]] = d - started
        X[r, col["wday"]] = cal.loc[d, "wday"]
        X[r, col["month"]] = cal.loc[d, "month"]
        X[r, col["mday"]] = int(cal.loc[d, "date"][-2:])
        X[r, col["event_name_1"]] = ev_name[i]
        X[r, col["event_type_1"]] = ev_type[i]
        X[r, col["snap"]] = snap[st, i]
        X[r, col["price"]] = P[:, i]
        X[r, col["price_rel"]] = P[:, i] / item_mean_price
        X[r, col["price_change"]] = P[:, i] / P[:, i - 7] - 1
    return X


def fit_predict(ids, y, cal, P, start, rounds=None):
    n = len(ids)
    train_days = np.arange(start - TRAIN_DAYS, start)
    X = features(ids, y, cal, P, train_days)
    target = y[:, train_days - 1].T.ravel()                     # day-major, like X
    keep = X[:, FEATURES.index("age")] >= 0                     # skip days before the launch
    ds = lgb.Dataset(X[keep], target[keep], feature_name=FEATURES, categorical_feature=CATS,
                     free_raw_data=True)
    ds.construct()
    del X, target, keep
    Xte = features(ids, y, cal, P, np.arange(start, start + H))
    if rounds is None:   # early stopping on the period itself: only allowed for validation
        yte = y[:, start - 1: start - 1 + H].T.ravel()
        dv = lgb.Dataset(Xte, yte, reference=ds)
        model = lgb.train(PARAMS, ds, MAX_ROUNDS, valid_sets=[dv],
                          callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
        rounds = model.best_iteration
    else:
        model = lgb.train(PARAMS, ds, rounds)
    pred = model.predict(Xte, num_iteration=rounds)
    f = pred.reshape(H, n).T.astype(np.float32)
    imp = dict(zip(model.feature_name(), model.feature_importance("gain").round(1)))
    return f, rounds, imp


if __name__ == "__main__":
    ids, y = load_sales()
    cal, P = calendar_and_prices(ids)
    log = {}
    t0 = time.time()
    f, rounds, imp = fit_predict(ids, y, cal, P, PERIODS["val"])
    save_forecast("lightgbm", "val", ids, f)
    log["val"] = {"rounds": rounds, "seconds": round(time.time() - t0, 1)}
    print(log)
    t0 = time.time()
    f, _, imp = fit_predict(ids, y, cal, P, PERIODS["test"], rounds)
    save_forecast("lightgbm", "test", ids, f)
    log["test"] = {"rounds": rounds, "seconds": round(time.time() - t0, 1)}
    log["importance_gain"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    write_json(OUT / "lightgbm_log.json", log)
    print(log)

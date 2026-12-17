"""Step 5: score every forecast with the official M5 measure (WRMSSE). Pick on validation.

  python scripts/05_evaluate.py

WRMSSE: lower is better. 1.0 is about as good as a naive "same as yesterday" forecast; the
winner of the M5 competition scored 0.520 on the same test period.

Also:
  - a 50/50 blend of the best zero-shot model and LightGBM (the blend is fixed in advance, not
    tuned, so validation only decides whether to use it)
  - WRMSSE by level (from total sales down to product x store)
  - error by group of series: how often the product sells nothing on a day
  - how many product x store series each model gets closer than LightGBM
  - error by day of the test period, to see events
"""
import numpy as np
import pandas as pd

from common import (H, OUT, PERIODS, RAW, SEED, WRMSSE, load_forecast, load_sales, read_json,
                    write_json)

# --- parameters -------------------------------------------------------------------------------
BASELINES = ["last_week", "mean_28", "ets"]
ZERO_SHOT = ["chronos_bolt", "chronos2", "timesfm",
             "chronos_bolt_median", "chronos2_median", "timesfm_median"]
TRAINED = ["lightgbm"]
ZERO_BINS = [0, 0.5, 0.8, 0.95, 1.01]     # share of zero-sale days in the last year
M5_WINNER = 0.520                         # private leaderboard, same test period
# -----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    ids, y = load_sales()
    cal = pd.read_csv(RAW / "calendar.csv")
    prices = pd.read_csv(RAW / "sell_prices.csv")
    names = BASELINES + ZERO_SHOT + TRAINED
    fc = {p: {m: load_forecast(m, p, ids) for m in names} for p in PERIODS}

    scorers = {p: WRMSSE(ids, y, prices, cal, s) for p, s in PERIODS.items()}
    actual = {p: y[:, s - 1: s - 1 + H] for p, s in PERIODS.items()}

    def wr(p, f):
        return scorers[p](actual[p], f)

    val = {m: wr("val", fc["val"][m]) for m in names}
    best_zs = min(ZERO_SHOT, key=val.get)
    blend = f"blend_{best_zs}_lightgbm"
    for p in PERIODS:
        fc[p][blend] = (fc[p][best_zs] + fc[p]["lightgbm"]) / 2
    names.append(blend)
    val[blend] = wr("val", fc["val"][blend])
    test = {m: wr("test", fc["test"][m]) for m in names}
    winner = min(names, key=val.get)

    table = pd.DataFrame({"val": val, "test": test}).loc[names]
    table["kind"] = (["baseline"] * len(BASELINES) + ["zero-shot"] * len(ZERO_SHOT)
                     + ["trained"] + ["blend"])
    levels = {m: scorers["test"](actual["test"], fc["test"][m], per_level=True)
              for m in names}

    # series groups by how intermittent they are (last 365 days before test)
    s = PERIODS["test"]
    zero_share = (y[:, s - 1 - 365: s - 1] == 0).mean(1)
    group = pd.cut(zero_share, ZERO_BINS, right=False,
                   labels=["<50% zero days", "50-80%", "80-95%", "95%+"])
    sc = scorers["test"]
    w12 = sc.w[sc.level == 11]
    by_group = {}
    for m in ["ets", best_zs, "lightgbm", blend]:
        r = sc.bottom_contrib(actual["test"], fc["test"][m])
        by_group[m] = {str(g): float(np.average(r[group == g], weights=w12[group == g]))
                       for g in group.categories}
    counts = {str(g): int((group == g).sum()) for g in group.categories}

    # head to head on product x store series: who has the lower RMSE
    e_l = np.sqrt(((actual["test"] - fc["test"]["lightgbm"]) ** 2).mean(1))
    head = {}
    for m in ZERO_SHOT + BASELINES:
        e_m = np.sqrt(((actual["test"] - fc["test"][m]) ** 2).mean(1))
        diff = e_m != e_l
        head[m] = {"wins": int((e_m < e_l).sum()), "ties": int((~diff).sum()),
                   "share_of_dollars_won": float(w12[e_m < e_l].sum() / w12.sum())}

    # total sales per day: actual and forecasts, with the events
    days = cal.iloc[s - 1: s - 1 + H]
    total = {"date": days["date"].tolist(), "event": days["event_name_1"].fillna("").tolist(),
             "actual": actual["test"].sum(0).tolist()}
    for m in names:
        total[m] = fc["test"][m].sum(0).tolist()
    daily_err = {m: (np.abs(np.array(total[m]) - np.array(total["actual"]))
                     / np.array(total["actual"])).tolist() for m in names}

    # a few example series for the video: one steady seller, one intermittent, one with a jump
    rng = np.random.default_rng(SEED)
    examples = {
        "steady": int(np.argmax(np.where(zero_share < 0.05, w12, 0))),
        "intermittent": int(rng.choice(np.flatnonzero((zero_share > 0.8) & (zero_share < 0.9)
                                                      & (actual["test"].sum(1) > 0)))),
    }

    out = {
        "winner_on_validation": winner, "best_zero_shot_on_validation": best_zs,
        "m5_winner_test": M5_WINNER,
        "table": table.round(4).reset_index(names="model").to_dict("records"),
        "levels_test": {m: {k: round(v, 4) for k, v in lv.items()} for m, lv in levels.items()},
        "by_zero_share_test": by_group, "series_per_group": counts,
        "head_to_head_vs_lightgbm": head,
        "daily_total_test": total, "daily_total_abs_pct_error": daily_err,
        "examples": {k: {"id": ids["id"][i], "row": i} for k, i in examples.items()},
        "logs": {k: read_json(OUT / f"{k}_log.json") for k in ["baselines", "foundation",
                                                              "lightgbm"]
                 if (OUT / f"{k}_log.json").exists()},
    }
    write_json(OUT / "results.json", out)
    print(table.round(4).to_string())
    print("winner on validation:", winner, "| best zero-shot:", best_zs)
    print(pd.DataFrame(by_group).round(3).to_string())
    print(head)

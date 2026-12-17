"""Step 6: figures for the README and data for the video.

  python scripts/06_figures.py

Writes docs/media/*.png and data/output/video/figures.json.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import H, MEDIA, OUT, PERIODS, RAW, load_forecast, load_sales, read_json, write_json

# --- parameters -------------------------------------------------------------------------------
DPI = 160
HISTORY_DAYS = 84        # days of history drawn before the forecast in the example plots
# -----------------------------------------------------------------------------------------------

LABEL = {"last_week": "Repeat last week", "mean_28": "Mean of 28 days", "ets": "ETS",
         "chronos_bolt": "Chronos-Bolt small", "chronos2": "Chronos-2", "timesfm": "TimesFM 2.5",
         "lightgbm": "LightGBM"}
LABEL.update({f"{k}_median": f"{v} (median)" for k, v in list(LABEL.items())})
LABEL.update({f"{k}_rec": f"{LABEL[k]} + top-down" for k in ("chronos_bolt", "chronos2", "timesfm")})
COLOR = {"baseline": "#a0aec0", "zero-shot": "#dd6b20", "trained": "#2b6cb0", "blend": "#6b46c1"}


def label(m):
    if m.startswith("blend_"):
        return f"{LABEL[m.split('_', 1)[1].rsplit('_lightgbm', 1)[0]]} + LightGBM"
    return LABEL[m]


def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, alpha=0.3)


def hero(r):
    t = pd.DataFrame(r["table"]).sort_values("test", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    y = np.arange(len(t))
    ax.barh(y, t["test"], color=[COLOR[k] for k in t["kind"]])
    for i, v in enumerate(t["test"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(y, [label(m) for m in t["model"]])
    ax.set_xlabel("WRMSSE on the last 28 days (lower is better)")
    ax.set_title("Walmart sales, 30,490 product × store series: who forecasts better?")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOR.values()]
    ax.legend(handles, ["simple baseline", "pretrained, never saw M5", "trained on M5",
                        "blend"], frameon=False, loc="upper center", ncol=4,
              bbox_to_anchor=(0.4, -0.12), fontsize=9)
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(MEDIA / "hero.png", dpi=DPI)
    plt.close(fig)


def examples(r, ids, y, cal):
    s = PERIODS["test"]
    zs = r["best_zero_shot_on_validation"]
    models = ["ets", zs, "lightgbm"]
    colors = {"ets": "#a0aec0", zs: "#dd6b20", "lightgbm": "#2b6cb0"}
    fig, axes = plt.subplots(len(r["examples"]), 1, figsize=(10, 3.2 * len(r["examples"])))
    dates = pd.to_datetime(cal["date"])
    for ax, (kind, ex) in zip(np.atleast_1d(axes), r["examples"].items()):
        i = ex["row"]
        hist = slice(s - 1 - HISTORY_DAYS, s - 1)
        fut = slice(s - 1, s - 1 + H)
        ax.plot(dates[hist], y[i, hist], color="black", lw=1)
        ax.plot(dates[fut], y[i, fut], color="black", lw=1, ls=":", label="actual")
        for m in models:
            f = load_forecast(m, "test", ids.iloc[[i]])[0]
            ax.plot(dates[fut], f, color=colors[m], lw=2, label=label(m))
        ax.axvline(dates[s - 1], color="grey", lw=0.8)
        ax.set_title(f"{ex['id'].replace('_evaluation', '')} ({kind})", fontsize=10)
        ax.set_ylabel("units / day")
        style(ax)
    np.atleast_1d(axes)[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(MEDIA / "examples.png", dpi=DPI)
    plt.close(fig)


def levels(r):
    zs = r["best_zero_shot_on_validation"]
    lv = r["levels_test"]
    names = ["Total", "State", "Store", "Category", "Department", "State × cat.",
             "State × dept.", "Store × cat.", "Store × dept.", "Product", "Product × state",
             "Product × store"]
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (m, c) in enumerate([("ets", "#a0aec0"), (zs, "#dd6b20"), ("lightgbm", "#2b6cb0")]):
        ax.bar(x + (k - 1) * 0.27, [lv[m][str(i + 1)] for i in range(12)], 0.27, color=c,
               label=label(m))
    ax.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("WRMSSE of the level")
    ax.set_title("Error at each of the 12 M5 levels (test)")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(MEDIA / "levels.png", dpi=DPI)
    plt.close(fig)


def zeros(r):
    g = pd.DataFrame(r["by_zero_share_test"])
    zs = r["best_zero_shot_on_validation"]
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (m, c) in enumerate([("ets", "#a0aec0"), (zs, "#dd6b20"), ("lightgbm", "#2b6cb0")]):
        ax.bar(x + (k - 1) * 0.27, g[m], 0.27, color=c, label=label(m))
    n = r["series_per_group"]
    ax.set_xticks(x, [f"{i}\n{n[i]:,} series" for i in g.index], fontsize=8)
    ax.set_xlabel("Days with no sale in the last year")
    ax.set_ylabel("RMSSE, weighted by dollar sales")
    ax.set_title("Product × store error by how often the product sells nothing")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(MEDIA / "zeros.png", dpi=DPI)
    plt.close(fig)


def daily(r):
    d = r["daily_total_test"]
    zs = r["best_zero_shot_on_validation"]
    dates = pd.to_datetime(d["date"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, np.array(d["actual"]) / 1000, color="black", lw=2, label="actual")
    for m, c in [("ets", "#a0aec0"), (zs, "#dd6b20"), ("lightgbm", "#2b6cb0")]:
        ax.plot(dates, np.array(d[m]) / 1000, color=c, lw=1.5, label=label(m))
    for dt, ev in zip(dates, d["event"]):
        if ev:
            ax.axvline(dt, color="grey", lw=0.6, ls=":")
            ax.text(dt, ax.get_ylim()[1], ev, rotation=90, fontsize=7, va="top", ha="right")
    ax.set_ylabel("Units sold per day, all stores (thousands)")
    ax.set_title("Total sales in the test period")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    style(ax)
    fig.tight_layout()
    fig.savefig(MEDIA / "daily_total.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    r = read_json(OUT / "results.json")
    ids, y = load_sales()
    cal = pd.read_csv(RAW / "calendar.csv")
    hero(r)
    examples(r, ids, y, cal)
    levels(r)
    zeros(r)
    daily(r)

    s = PERIODS["test"]
    video = {"table": r["table"],
             "best_zero_shot": r["best_zero_shot_on_validation"], "series": {}}
    for kind, ex in r["examples"].items():
        i = ex["row"]
        video["series"][kind] = {
            "id": ex["id"], "dates": cal["date"].iloc[s - 1 - HISTORY_DAYS: s - 1 + H].tolist(),
            "actual": y[i, s - 1 - HISTORY_DAYS: s - 1 + H].tolist(),
            "forecasts": {m: load_forecast(m, "test", ids.iloc[[i]])[0].tolist()
                          for m in ["ets", r["best_zero_shot_on_validation"], "lightgbm"]}}
    write_json(OUT / "video" / "figures.json", video)
    print("figures in", MEDIA)

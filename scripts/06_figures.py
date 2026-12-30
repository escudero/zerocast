"""Step 6: figures for the README and data for the video.

  python scripts/06_figures.py

Writes docs/media/*.png, docs/media/*.csv and data/output/video/figures.json.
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
HISTORY_DAYS = 84  # days of history drawn before the forecast in the example plots
# -----------------------------------------------------------------------------------------------

LABEL = {
    "last_week": "Repeat last week",
    "mean_28": "Mean of 28 days",
    "ets": "ETS",
    "chronos_bolt": "Chronos-Bolt small",
    "chronos2": "Chronos-2",
    "timesfm": "TimesFM 2.5",
    "lightgbm": "LightGBM",
}
LABEL.update({f"{k}_median": f"{v} (median)" for k, v in list(LABEL.items())})
LABEL.update(
    {f"{k}_rec": f"{LABEL[k]} + top-down" for k in ("chronos_bolt", "chronos2", "timesfm")}
)
COLOR = {"baseline": "#a0aec0", "zero-shot": "#dd6b20", "trained": "#2b6cb0", "blend": "#6b46c1"}


def label(m):
    if m.startswith("blend_"):
        return f"{LABEL[m.split('_', 1)[1].rsplit('_lightgbm', 1)[0]]} + LightGBM"
    return LABEL[m]


def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, alpha=0.3)


def scales(r):
    """Compare direct LightGBM predictions with three reconciled forecasts."""
    scores = pd.DataFrame(r["table"]).set_index("model")["test"]
    for pt in [False, True]:
        dark, white = "#101833", "#f5f4ed"
        fig = plt.figure(figsize=(10, 5.2), facecolor=dark)
        fig.text(
            0.045,
            0.86,
            "Qual modelo errou menos no Walmart?"
            if pt
            else "Which model forecast Walmart sales best?",
            color=white,
            fontsize=22,
            weight="bold",
        )
        cols = (
            ["Mediana", "Média dos quantis", "Erro final"]
            if pt
            else ["Median", "Quantile average", "Final error"]
        )
        for x, title in zip([0.41, 0.64, 0.87], cols):
            fig.text(x, 0.71, title, color=white, fontsize=13, ha="center")
        for i, m in enumerate(["timesfm", "chronos2", "chronos_bolt"]):
            y = 0.47 - i * 0.14
            fig.text(0.045, y, LABEL[m], fontsize=14, color=white, weight="bold")
            for j, (x, suffix) in enumerate(zip([0.41, 0.64, 0.87], ["_median", "", "_rec"])):
                val = f"{scores[m + suffix]:.4f}"
                fig.text(
                    x,
                    y,
                    val.replace(".", "," if pt else "."),
                    ha="center",
                    color=["#ffb647", white, "#69d9f5"][j],
                    fontsize=18,
                    family="monospace",
                    weight="bold",
                )
                if j < 2:
                    fig.text(x + 0.115, y, "→", color="#99a9bf", fontsize=17, ha="center")
        fig.text(0.045, 0.60, "LightGBM", fontsize=14, color=white, weight="bold")
        fig.text(
            0.525,
            0.60,
            "Previsão direta" if pt else "Direct forecast",
            ha="center",
            color=white,
            fontsize=14,
        )
        fig.text(
            0.87,
            0.60,
            f"{scores['lightgbm']:.4f}".replace(".", "," if pt else "."),
            ha="center",
            color="#69d9f5",
            fontsize=18,
            family="monospace",
            weight="bold",
        )
        fig.text(
            0.045,
            0.055,
            "WRMSSE no teste M5 · menor é melhor · top-down nos três modelos pré-treinados"
            if pt
            else "M5 test WRMSSE · lower is better · top-down for the three pretrained models",
            color=white,
            fontsize=12,
        )
        fig.savefig(MEDIA / ("scales-pt.png" if pt else "scales.png"), dpi=DPI)
        plt.close(fig)


def hero(r):
    """Compare two Sundays across the forecasts and the observed series."""
    d = pd.DataFrame(r["daily_total_test"])
    zs = r["best_zero_shot_on_validation"]
    d.to_csv(MEDIA / "daily.csv", index=False, float_format="%.2f")
    pd.DataFrame(r["table"]).to_csv(MEDIA / "scores.csv", index=False)
    sunday = d.index[d.event == "Mother's day"][0]
    dark, white, amber, sky = "#101833", "#f5f4ed", "#ffb647", "#69d9f5"
    for pt in [False, True]:
        fig = plt.figure(figsize=(10, 5.3), facecolor=dark)
        ax = fig.add_axes([0.085, 0.16, 0.87, 0.61], facecolor=dark)
        fig.text(
            0.055,
            0.875,
            "Dois domingos de maio" if pt else "Two Sundays in May",
            color=white,
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.055,
            0.804,
            "Unidades vendidas   /   10 lojas   /   2016"
            if pt
            else "Units sold   /   10 stores   /   2016",
            color=white,
            fontsize=13,
        )
        ax.set(
            xlim=(-0.4, 27.4),
            ylim=(31500, 65000),
            yticks=[35000, 45000, 55000],
            yticklabels=["35k", "45k", "55k"],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=white, length=0, pad=7, labelsize=11)
        ax.grid(axis="y", alpha=0.19, color=white)
        days = [0, 6, sunday, sunday + 7, 27]
        ax.set_xticks(
            days, pd.to_datetime(d.date.iloc[days]).dt.strftime("%d/%m" if pt else "%b %d")
        )
        for day in days[2:4]:
            ax.axvline(day, color=white, ls=":", alpha=0.55)
        for j, (key, name, c) in enumerate(
            [
                ("actual", "Real" if pt else "Actual", white),
                (zs, label(zs), amber),
                ("lightgbm", "LightGBM", sky),
            ]
        ):
            ax.plot(d.index, d[key], lw=2.8, color=c, zorder=4 - j)
            ax.scatter(days[2:4], d[key].iloc[days[2:4]], s=75, color=c, edgecolor=dark, zorder=5)
            fig.text(0.65, 0.92 - 0.056 * j, name, color=c, fontsize=12, weight="bold")
        for day in days[2:4]:
            num = f"{d.actual[day]:,.0f}"
            ax.text(
                day,
                max(d.loc[day, ["actual", zs, "lightgbm"]]) + 3000,
                num.replace(",", "." if pt else ","),
                ha="center",
                color=white,
                fontsize=14,
                weight="bold",
            )
        ax.text(
            sunday,
            61000,
            "Dia das Mães" if pt else "Mother’s Day",
            color=white,
            ha="center",
            fontsize=12,
            bbox=dict(facecolor=dark, edgecolor="none"),
        )
        fig.savefig(MEDIA / ("hero-pt.png" if pt else "hero.png"), dpi=DPI)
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
    names = [
        "Total",
        "State",
        "Store",
        "Category",
        "Department",
        "State × cat.",
        "State × dept.",
        "Store × cat.",
        "Store × dept.",
        "Product",
        "Product × state",
        "Product × store",
    ]
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (m, c) in enumerate([("ets", "#a0aec0"), (zs, "#dd6b20"), ("lightgbm", "#2b6cb0")]):
        ax.bar(
            x + (k - 1) * 0.27,
            [lv[m][str(i + 1)] for i in range(12)],
            0.27,
            color=c,
            label=label(m),
        )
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
    scales(r)
    hero(r)
    examples(r, ids, y, cal)
    levels(r)
    zeros(r)
    daily(r)

    s = PERIODS["test"]
    video = {
        "table": r["table"],
        "daily": r["daily_total_test"],
        "best_zero_shot": r["best_zero_shot_on_validation"],
        "series": {},
    }
    for kind, ex in r["examples"].items():
        i = ex["row"]
        video["series"][kind] = {
            "id": ex["id"],
            "dates": cal["date"].iloc[s - 1 - HISTORY_DAYS : s - 1 + H].tolist(),
            "actual": y[i, s - 1 - HISTORY_DAYS : s - 1 + H].tolist(),
            "forecasts": {
                m: load_forecast(m, "test", ids.iloc[[i]])[0].tolist()
                for m in ["ets", r["best_zero_shot_on_validation"], "lightgbm"]
            },
        }
    write_json(OUT / "video" / "figures.json", video)
    print("figures in", MEDIA)

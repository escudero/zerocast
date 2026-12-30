"""python scripts/09_scoreboard.py: plot the two comparisons after 08_compare.py."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import MEDIA

DARK, WHITE, CYAN, GOLD = "#101833", "#f5f4ed", "#69d9f5", "#ffb647"


def draw(table, pt):
    fig = plt.figure(figsize=(10, 6.2), facecolor=DARK)
    fig.text(
        0.05,
        0.91,
        "Quem prevê melhor as vendas?" if pt else "Who forecasts sales best?",
        fontsize=22,
        color=WHITE,
        weight="bold",
    )
    fig.text(
        0.05,
        0.85,
        "Walmart M5   /   WRMSSE no teste   /   menor é melhor"
        if pt
        else "Walmart M5   /   Test WRMSSE   /   lower is better",
        fontsize=13,
        color=WHITE,
    )
    groups = [
        (
            "Modelos com entradas diferentes" if pt else "Different inputs per model",
            [
                ("lightgbm", "LightGBM original" if pt else "Original LightGBM"),
                ("chronos2_calendar", "Chronos-2 + calendário" if pt else "Chronos-2 + calendar"),
                ("timesfm_rec", "TimesFM 2.5"),
                ("chronos2_rec", "Chronos-2"),
            ],
        ),
        (
            "Só vendas   /   112 dias de histórico"
            if pt
            else "Sales only   /   112 days of history",
            [
                ("nbeats", "N-BEATS"),
                ("nhits", "N-HiTS"),
                ("patchtst", "PatchTST"),
                ("lgb_sales", "LightGBM"),
            ],
        ),
    ]
    for i, (heading, models) in enumerate(groups):
        y = 0.765 - i * 0.395
        fig.text(0.05, y, heading, color=GOLD, weight="bold", fontsize=14)
        ax = fig.add_axes(
            [0.385, y - 0.335, 0.47, 0.30], facecolor=DARK, xlim=(0, 1), ylim=(3.5, -0.5)
        )
        ax.axis("off")
        for j, (key, name) in enumerate(models):
            v = table.at[key, "test"]
            ax.barh(j, v, height=0.36, color=CYAN if j == 0 else "#899cc4")
            ax.text(-0.71, j, name, color=WHITE, va="center", fontsize=14)
            ax.text(
                1.02,
                j,
                f"{v:.4f}".replace(".", "," if pt else "."),
                va="center",
                color=CYAN if j == 0 else WHITE,
                fontsize=15,
                family="monospace",
            )
    fig.savefig(MEDIA / ("comparison-pt.png" if pt else "comparison.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    table = pd.read_csv(MEDIA / "challengers.csv", index_col="model")
    for pt in [False, True]:
        draw(table, pt)

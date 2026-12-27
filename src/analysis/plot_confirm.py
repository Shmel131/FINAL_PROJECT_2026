"""Optional figure. Run after analyze_confirm.py with Matplotlib installed."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "confirmation"
with (ROOT / "matched.csv").open(encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))
names = [
    ("hard", "Без дистилляции"),
    ("mix", "Три учителя, прежние T и α"),
    ("kd42_t1_a75", "Один учитель, те же T и α"),
]
ink, muted, teal, amber = "#142F48", "#486174", "#00756E", "#B65826"
fig, axes = plt.subplots(1, 3, figsize=(13, 6.7))
fig.subplots_adjust(left=0.091, right=0.959, top=0.692, bottom=0.229, wspace=0.17)


def text(x, y, s, size=12, color=ink, weight="normal", **kwargs):
    fig.text(x, y, s, va="center", fontsize=size, color=color, weight=weight, **kwargs)


text(
    0.045,
    0.925,
    "BioNNE-R    /    RuBERT-tiny2    •    DEV    /    50 ДОКУМЕНТОВ",
    12,
    teal,
    "bold",
)
text(0.045, 0.843, "Что дала дистилляция от трёх учителей", 24, ink, "bold")
text(
    0.045,
    0.772,
    "Из результата модели с T = 1 и α = 0,75 вычитаем Macro-F1 каждого варианта ниже. Справа от нуля — выигрыш.",
    12,
    muted,
)
for j, ((name, title), ax) in enumerate(zip(names, axes)):
    d = 100 * np.array([float(r["mix_t1_a75"]) - float(r[name]) for r in data])
    ax.set(xlim=(-1.16, 3.06), ylim=(8.55, -0.55))
    ax.set_yticks(range(9), [r["seed"] if j == 0 else "" for r in data])
    ax.set_xticks([-1, 0, 1, 2, 3], ["−1", "0", "+1", "+2", "+3"])
    ax.tick_params(length=0, labelsize=11, pad=7, labelcolor=muted)
    ax.set_title(title, pad=9, fontsize=13, fontweight="bold", color=ink)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(9):
        ax.axhline(i, color="#eaf0f5", lw=1, zorder=0)
    ax.axvline(0, color=ink, lw=1.2, zorder=1)
    for y, v in enumerate(d):
        col = teal if v > 0 else amber
        ax.plot([0, v], [y, y], lw=3, c=col, solid_capstyle="round", zorder=2)
        ax.scatter(v, y, s=58, c=col, zorder=3, edgecolor="white", linewidth=0.6)
    middle = (ax.get_position().x0 + ax.get_position().x1) / 2
    text(
        middle,
        0.126,
        f"{d.mean():+.2f} п. п.   ·   рост в {(d > 0).sum()} из 9".replace(".", ",", 1),
        13,
        ink,
        "bold",
        ha="center",
    )
text(0.049, 0.712, "Seed", 11, muted, "bold", ha="center")
text(
    0.045,
    0.049,
    "Разность Macro-F1 в процентных пунктах. Прежние параметры — T = 2 и α = 0,5. Все модели используют три слоя R-GCN.",
    11,
    muted,
)
fig.savefig(ROOT / "replication.png", dpi=164)

"""Optional figure for the project defense. Requires matplotlib and the Night CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "night_144"
with (ROOT / "comparison.csv").open(encoding="utf-8-sig") as f:
    scores = {
        (r["family"], int(r["seed"])): float(r["dev_macro_f1"])
        for r in csv.DictReader(f)
    }
with (ROOT / "paired.csv").open(encoding="utf-8-sig") as f:
    pairs = {(r["model"], r["reference"]): r for r in csv.DictReader(f)}
seeds = sorted(s for name, s in scores if name == "mix")
assert len(seeds) == 12
ink = "#142F48"
sub = "#496478"
teal = "#00756E"
blue = "#3164A1"
fig = plt.figure(figsize=(13, 6.9), facecolor="white")


def label(x, y, value, size=13, color=ink, weight="normal", **kwargs):
    fig.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        va="center",
        **kwargs,
    )


label(
    0.038,
    0.931,
    "BioNNE-R   /   RuBERT-tiny2     •     DEV     /     50 ДОКУМЕНТОВ",
    12,
    teal,
    "bold",
)
label(0.038, 0.85, "Как граф и дистилляция влияют на Macro-F1", 24, ink, "bold")
label(
    0.038,
    0.776,
    "Каждая точка показывает разницу для одного и того же seed ученика. Положительное значение означает прирост.",
    12,
    sub,
)
ax = fig.add_axes([0.346, 0.234, 0.465, 0.468])
ax.set(xlim=(-1.06, 3.3), ylim=(-0.5, 2.5), yticks=[])
ax.set_xticks([-1, 0, 1, 2, 3], ["−1", "0", "+1", "+2", "+3"])
ax.tick_params(length=0, pad=8, labelcolor=sub, labelsize=12)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(axis="x", color="#D9E3E8", lw=1)
ax.axvline(0, color=ink, lw=1.4)
for y in [-0.5, 0.5, 1.5, 2.5]:
    ax.axhline(y, xmin=-0.66, xmax=1.31, color="#D9E3E8", lw=1, clip_on=False)
label(0.965, 0.737, "СРЕДНЕЕ", 10, sub, "bold", ha="right")
for y, k, title, note, color in [
    (2, "mix_d0", "Три слоя графа", "против нуля, три учителя", teal),
    (1, "hard", "Дистилляция", "три учителя против обучения без них", teal),
    (0, "kd42", "Три учителя", "против одного учителя joint_42", blue),
]:
    r = pairs["mix", k]
    d = np.array([100 * (scores["mix", s] - scores[k, s]) for s in seeds])
    value = float(r["delta_pp"])
    lo, hi = [float(r["seed_bootstrap_" + side + "_pp"]) for side in ["low", "high"]]
    fy = 0.234 + 0.468 * (y + 0.5) / 3
    label(0.038, fy + 0.016, title, 15, ink, "bold")
    label(0.038, fy - 0.026, note, 11, sub)
    label(
        0.965,
        fy + 0.016,
        f"{value:+.2f} п. п.".replace(".", ",", 1),
        16,
        color,
        "bold",
        ha="right",
    )
    label(0.965, fy - 0.026, f"рост в {r['wins']} из 12", 11, sub, ha="right")
    lanes = [-1.5, -0.5, 0.5, 1.5]
    locs = [0.0] * len(seeds)
    for j, i in enumerate(np.argsort(d)):
        locs[i] = y + 0.115 + 0.073 * lanes[j % 4]
    ax.scatter(
        d, locs, s=49, c=color, alpha=0.72, edgecolors="white", linewidths=0.7, zorder=3
    )
    ax.plot([lo, hi], [y - 0.20] * 2, c=color, lw=3.5, solid_capstyle="round")
    ax.scatter(
        value,
        y - 0.20,
        marker="D",
        s=83,
        color=color,
        edgecolors="white",
        linewidths=1,
        zorder=4,
    )
label(0.578, 0.133, "Разница Macro-F1, процентные пункты", 12, ink, "bold", ha="center")
label(
    0.038,
    0.055,
    "Ромб показывает среднее, отрезок — 95%-й бутстрэп-интервал по 12 парам seed. Для дистилляции T = 2 и α = 0,5.",
    11,
    sub,
)
fig.savefig(ROOT / "paired.png", dpi=172)

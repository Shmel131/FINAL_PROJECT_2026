"""Rebuild the presentation figure from the verified tables with NumPy and Matplotlib."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[2] / "results" / "cv_435"
INK, MUTED, ACCENT = "#112d40", "#435F70", "#00685f"
CMAP = LinearSegmentedColormap.from_list("gain", ["#eaf6f5", "#86d8c9", "#249383", "#075969", "#113349"])


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(x):
    return format(float(x), ".2f").replace(".", ",")


def main():
    data = read("by_fold")
    pairs = read("paired")
    values = {(r["family"], int(r["fold"]), int(r["seed"])): float(r["heldout_macro"]) for r in data}
    seeds = sorted({s for family, f, s in values if family == "kd42"})
    folds = list(range(1, 6))
    fig = plt.figure(figsize=(16, 9), facecolor="white")

    def text(x, y, label, size=14, color=INK, weight="normal", **kw):
        fig.text(x, y, label, fontsize=size, color=color, weight=weight, va="center", **kw)

    text(.05, .935, "BioNNE-R    /    ruBERT-tiny2    /    715 документов", 14, ACCENT, "bold")
    text(.05, .855, "Граф и дистилляция улучшили Macro-F1 во всех 35 парах", 27, INK, "bold")
    text(.05, .788, "В каждой ячейке — прирост в процентных пунктах при одинаковом разбиении и seed ученика.", 16, MUTED)
    for left, ref, title, description in [
        (.05, "hard", "Дистилляция", "Один учитель против обучения по разметке. Везде 3 слоя."),
        (.525, "kd42_d0", "Графовые слои", "Три слоя против нуля. В обоих случаях один учитель."),
    ]:
        r = next(r for r in pairs if r["family"] == "kd42" and r["reference"] == ref)
        delta = np.array([[100 * (values["kd42", f, s] - values[ref, f, s]) for s in seeds] for f in folds])
        if delta.shape != (5, 7) or delta.min() <= 0 or delta.max() > 5:
            raise ValueError("Check the captions and colour limits against the data.")
        text(left, .686, title, 20, INK, "bold")
        text(left + .425, .686, "+" + fmt(r["delta_pp"]) + " п. п.", 20, ACCENT, "bold", ha="right")
        text(left, .633, description, 12.5, MUTED)
        ax = fig.add_axes([left + .053, .252, .372, .29])
        im = ax.imshow(delta, vmin=0, vmax=5, cmap=CMAP, aspect="auto")
        ax.set_xticks(range(7), labels=seeds)
        ax.set_yticks(range(5), labels=[f"Часть {i}" for i in folds])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, colors=MUTED, labelsize=12, pad=8)
        text(left + .04, .568, "seed", 12, MUTED, "bold", ha="right")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(1, 7):
            ax.axvline(i - .5, color="white", lw=2)
        for i in range(1, 5):
            ax.axhline(i - .5, color="white", lw=2)
        for (i, j), v in np.ndenumerate(delta):
            ax.text(j, i, fmt(v), va="center", ha="center", weight="bold", fontsize=13,
                    color="white" if v >= 2.45 else INK)
        text(left + .053, .207, "95%-й интервал по документам", 13, MUTED)
        text(left + .425, .207, f'от +{fmt(r["doc_low"])} до +{fmt(r["doc_high"])} п. п.',
             13, ACCENT, "bold", ha="right")
    cax = fig.add_axes([.05, .1, .177, .015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=range(6))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=MUTED, labelsize=11)
    text(.05, .145, "Прирост Macro-F1, п. п.", 12, MUTED)
    text(.27, .126, "Вверху — средний прирост по 7 seed после объединения счётчиков пяти частей.", 13, MUTED)
    text(.27, .08, "Обучающие выборки пересекаются. 35 пар в каждой таблице зависимы.", 13, MUTED)
    fig.savefig(OUT / "effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

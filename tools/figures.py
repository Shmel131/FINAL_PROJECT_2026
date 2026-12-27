"""Rebuild the vector figures with the Python standard library."""
from html import escape

from verify_results import ROOT, read

OUT = ROOT / "docs" / "figures"
INK, GREY, GRID = "#142E48", "#486178", "#D4E1EA"
TEAL, BLUE, ORANGE = "#00766F", "#2855B6", "#BD5020"
BG, MINT = "#F6F9FC", "#DDF4EF"
NAMES = {"joint": "RuBERT", "hard": "Tiny", "mix": "Mix", "gap_mix": "Gap Mix",
         "heads_mix": "Heads Mix", "attention_mix": "Attention Mix", "adaptive_mix": "Adaptive Mix"}


def fmt(n, digits=4, sign=False):
    return format(float(n), ("+" if sign else "") + f".{digits}f").replace(".", ",").replace("-", "−")


class Chart:
    def __init__(self, h, title):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{h}" viewBox="0 0 1000 {h}" '
            'role="img" font-family="Arial, sans-serif">',
            f"<title>{escape(title)}</title>",
        ]
        self.box(0, 0, 1000, h, BG, 16)

    def box(self, x, y, w, h, color, r=0):
        self.lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def line(self, x, y, a, b, color=GRID, w=1):
        self.lines.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{w}"/>')

    def dot(self, x, y, r, color):
        self.lines.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def text(self, x, y, t, size=18, color=INK, bold=False, anchor="start"):
        self.lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
                          f'fill="{color}" text-anchor="{anchor}">{escape(str(t))}</text>')

    def save(self, name):
        (OUT / (name + ".svg")).write_text("\n".join([*self.lines, "</svg>", ""]), encoding="utf-8")


def results():
    c = Chart(370, "Качество на test и задержка на dev для пяти моделей на V100")
    quality = {r["family"]: float(r["macro_f1"]) for r in read("final/test.csv")}
    c.text(28, 42, "Модель", 22, bold=True)
    c.text(195, 42, "Macro-F1 на test", 22, bold=True)
    c.text(564, 42, "Задержка на dev, мс", 22, bold=True)
    c.dot(844, 35, 7, TEAL)
    c.text(858, 41, "p50", 18, bold=True)
    c.box(918, 28, 14, 14, ORANGE, 2)
    c.text(940, 41, "p95", 18, bold=True)
    c.box(12, 275, 976, 48, MINT, 9)
    for j in range(4):
        x = 196 + j * 80
        c.text(x, 81, fmt(.53 + j / 100, 2), 17, GREY, anchor="middle")
        c.line(x, 94, x, 320)
    for j in range(5):
        x = 570 + 97 * j
        c.text(x, 81, 10 * j, 17, GREY, anchor="middle")
        c.line(x, 94, x, 320)
    for i, row in enumerate(read("final/solo_timing.csv")):
        f, y = row["family"], 115 + i * 46
        c.text(28, y+6, NAMES[f], 20, INK, f == "heads_mix")
        x = 196 + (quality[f] - .53) * 8000
        c.line(196, y, x, y, "#AAC1E9", 5)
        c.dot(x, y, 7.5, BLUE)
        c.text(527, y+6, fmt(quality[f]), 19, BLUE, True, "end")
        lo, hi = [570 + float(row[k]) * 9.7 for k in ("p50_ms", "p95_ms")]
        c.line(lo, y, hi, y, "#8298AC", 3)
        c.dot(lo, y, 7, TEAL)
        c.box(hi-7, y-7, 14, 14, ORANGE, 2)
    c.text(28, 351, "Выбор по CV выделен цветом. Время указано для одного подготовленного документа.", 18, GREY)
    c.save("comparison")


def folds():
    c = Chart(344, "Пять разбиений train и две отдельные выборки dev и test")
    c.text(27, 39, "Train  ·  715 документов", 22, bold=True)
    c.text(27, 70, "Каждая часть один раз служит для проверки", 18, GREY)
    for i in range(5):
        y = 89 + i*39
        c.text(27, y+23, f"Фолд {i+1}", 18, GREY, True)
        for j in range(5):
            x = 120+j*89
            c.box(x, y, 83, 32, TEAL if i == j else "#DDE7F8", 5)
            c.text(x+41.5, y+22, "143", 17, "#FFFFFF" if i == j else BLUE, i == j, "middle")
    for x, col, text in [(28, BLUE, "572 на обучение"), (268, TEAL, "143 для OOF")]:
        c.box(x, 303, 14, 14, col, 3)
        c.text(x+23, 316, text, 18, col, True)
    c.line(600, 26, 600, 320)
    for y, title, a, b, color in [
        (48, "Val / dev  ·  50", "Выбор эпохи и порога", "в каждом запуске. Замер времени.", TEAL),
        (211, "Test  ·  154", "Оценка после выбора модели", "и обучения на всех 715 документах.", BLUE)
    ]:
        c.text(632, y, title, 23, color, True)
        c.text(632, y+40, a, 18)
        c.text(632, y+68, b, 18)
    c.line(632, 156, 958, 156)
    c.save("folds")


def effects():
    c = Chart(360, "Парные изменения Macro-F1 на test и 95% интервалы по документам")
    pairs = {(r["family"], r["reference"]): r for r in read("final/paired.csv") if r["metric"] == "macro"}
    c.text(28, 40, "Разница Macro-F1 на test, п. п.", 23, bold=True)
    c.text(968, 40, "Парный бутстрэп по документам  ·  95%", 18, GREY, anchor="end")

    def pos(x):
        return 420 + 133 * float(x)

    for i in (-.5, 0, 1, 2, 3):
        x = pos(i)
        c.line(x, 86, x, 305, GREY if i == 0 else GRID, 2 if i == 0 else 1)
        c.text(x, 75, fmt(i, 1 if i == -.5 else 0), 17, GREY, anchor="middle")
    for i, (a, b) in enumerate([("mix", "hard"), ("gap_mix", "mix"), ("heads_mix", "hard"),
                                ("heads_mix", "gap_mix"), ("heads_mix", "joint")]):
        row = pairs[a, b]
        y = 107 + i * 44
        c.text(28, y+6, NAMES[a]+" − "+NAMES[b], 19, INK, i == 2)
        lo, x, hi = [pos(row[k]) for k in ("doc_low", "delta_pp", "doc_high")]
        color = GREY if lo <= pos(0) <= hi else TEAL
        c.line(lo, y, hi, y, color, 3)
        for v in (lo, hi):
            c.line(v, y-7, v, y+7, color, 2)
        c.dot(x, y, 7, color)
        c.text(968, y+6, fmt(row["delta_pp"], 3, True), 19, color, True, "end")
    c.text(28, 338, "Серые интервалы включают ноль. Каждая пара сравнивается на общих инициализациях.", 18, GREY)
    c.save("effects")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    results()
    folds()
    effects()

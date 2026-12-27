"""Generate a short Russian report. Test values never change the selected family."""

import csv

from night.plan import read


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt(x, n=4):
    return f"{float(x):.{n}f}".replace(".", ",")


def brief(root):
    folder = root / "final"
    choice = read(root / "selection.json")
    if choice["smoke"]:
        return
    test = read(folder / "evaluation.json")
    cv = {r["family"]: r for r in rows(root / "oof.csv")}
    models = {r["family"]: r for r in test["models"]}
    lat = {r["family"]: r for r in rows(folder / "solo_timing.csv")}
    winner = choice["selected"]
    vs = rows(folder / "paired.csv")
    report = [
        "# BioNNE-R. Итоги финального эксперимента",
        "",
        f"По средней OOF Macro-F1 выбрана **{winner}**. На 715 документах при пяти разбиениях "
        f"и {len(choice['complete_seeds'])} повторах модель получила **{fmt(cv[winner]['oof_macro'])}**. "
        f"После обучения на 715 документах средняя Macro-F1 на test составила **{fmt(models[winner]['macro_f1'])}**.",
        "",
        "## Сравнение на опубликованном test",
        "",
        "| Модель | Повторы | Macro-F1 | Ст. откл. | Micro-F1 | Параметры, млн | p50, мс | p95, мс |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in models.items():
        report.append(
            f"| {name} | {row['seeds']} | {fmt(row['macro_f1'])} | {fmt(row['sd'])} | "
            f"{fmt(row['micro_f1'])} | {fmt(row['params'] / 1e6, 2)} | {fmt(lat[name]['p50_ms'], 2)} | {fmt(lat[name]['p95_ms'], 2)} |"
        )
    ratio = models["joint"]["params"] / models[winner]["params"]
    speed = float(lat["joint"]["p50_ms"]) / float(lat[winner]["p50_ms"])
    report += [
        "",
        f"Отношение числа параметров RuBERT к выбранной модели составляет {fmt(ratio, 2)}. "
        f"Отношение медианных задержек в том же порядке составляет {fmt(speed, 2)}. "
        "Время измерено на dev для seed 42 по одному документу без параллельного обучения. "
        "В замер входят энкодер и классификатор. Токенизация и подготовка графа выполнены заранее.",
        "",
        "## Разница на совпадающих seed",
        "",
        "| Сравнение | Δ Macro-F1, п.п. | 95% интервал по документам, п.п. | Победы |",
        "|---|---:|---:|---:|",
    ]
    for row in vs:
        if row["metric"] != "macro":
            continue
        report.append(
            f"| {row['family']} минус {row['reference']} | {fmt(row['delta_pp'], 3)} | "
            f"[{fmt(row['doc_low'], 3)}, {fmt(row['doc_high'], 3)}] | {row['wins']}/{row['seeds']} |"
        )
    report += [
        "",
        "Для сравнений с RuBERT используются только три общих seed. "
        "Верхняя таблица использует все повторы каждой модели. 95% интервалы получены парным бутстрэпом "
        "по документам с фиксированными моделями. Если интервал включает ноль, направление различия остаётся неопределённым.",
        "",
        "## Как читать результаты",
        "",
        f"В test {test['documents']} документа и {test['unique_gold']} уникальных направленных отношений. "
        "Границы и типы сущностей заданы. F1 считается по 14 положительным классам. "
        "Показано среднее качество отдельных моделей с разными инициализациями, без ансамбля на инференсе.",
        "",
        "На dev из 50 документов выбирались эпоха и порог. Конфигурация зафиксирована по OOF до оценки на test. "
        "Опубликованный test ранее использовался для оценки других серий проекта. "
        "Разница OOF и test включает смену документов и размера обучающей выборки. "
        "Для оценки вклада метода следует сравнивать модели внутри одной выборки.",
        "",
    ]
    tmp = folder / "summary.writing"
    tmp.write_text("\n".join(report), encoding="utf-8")
    tmp.replace(folder / "summary_ru.md")

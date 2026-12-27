# Код экспериментов

[Главная](../README.md) · [Запуск с нуля](../docs/REPRODUCE.md) · [Результаты](../results)

Для финального эксперимента начните с [finish](finish). Все команды ниже выполняются из `src`. В этом каталоге создаются локальное окружение `.venv` и рабочий каталог `work`.

## Где искать реализацию

| Задача | Код |
|---|---|
| Чтение разметки, граф упоминаний, отбор пар, порог и F1 | [core.py](core.py) |
| Загрузка энкодеров, базовая функция потерь и замер времени | [train.py](train.py) |
| Усреднение распределений учителей и дистилляция | [night/worker.py](night/worker.py) |
| Поиск дублей, разбиение по документам и подготовка фолда | [crossval/design.py](crossval/design.py), [crossval/engine.py](crossval/engine.py) |
| Усреднение токенов между упоминаниями | [bridge/model.py](bridge/model.py) |
| Внимание и контекстные варианты, включая Heads Mix | [finish/model.py](finish/model.py) |
| Конфигурации, обучение и запуск процессов | [design.py](finish/design.py), [engine.py](finish/engine.py), [main.py](finish/main.py) |
| Выбор конфигурации по OOF и план повторного обучения | [finish/selection.py](finish/selection.py) |
| Фиксация предсказаний и оценка на test | [finish/heldout.py](finish/heldout.py) |
| Парный бутстрэп, задержка и итоговая сводка | [report.py](finish/report.py), [worker.py](finish/worker.py), [brief.py](finish/brief.py) |

## Как развивался проект

| Этап | Точка входа | Назначение |
|---|---|---|
| Базовые эксперименты | `bash start.sh 5` | 20 обучений по [пяти планам](experiments), в том числе три учителя для Night |
| Night | `bash night/start.sh start` | Подбор глубины графа, числа учителей, температуры и веса дистилляции |
| Confirmation | `bash night/start.sh confirm` | Повтор выбранных вариантов на девяти дополнительных seed |
| Final Eval | `bash night/final.sh start` | Оценка 33 ранее сохранённых моделей по [манифесту](night/final_manifest.json) |
| Crossval | `bash crossval/start.sh start` | Первая проверка на пяти фолдах, 435 обучений |
| Bridge | `bash bridge/start.sh start` | Проверка среднего контекста и ранжирования пар, план на 305 обучений |
| Parallel | `bash parallel/start.sh start` | Сравнение способов учёта контекста и параллельных запусков, план на 400 обучений |
| **Finish** | `bash finish/start.sh start` | Отбор по CV и обучение финалистов с нуля, затем test и замер времени |

Базовые эксперименты перенесены из исследовательского ноутбука в отдельные скрипты. Добавлены повторяемые планы, контрольные суммы данных и сохранение результатов каждого запуска.

Базовую серию можно подготовить отдельной командой `bash setup.sh` в чистом каталоге. Сначала завершите базовый запуск, затем Night и Confirmation по очереди. Final Eval сверяет хеши исходных контрольных точек. Для новой серии скопируйте архивы `work/night/results.zip` и `work/confirm/results.zip` соответственно в `../results/night_144/BioNNE_Night.zip` и `../results/confirmation/BioNNE_Confirm.zip`. Затем выполните `.venv/bin/python -m analysis.analyze_confirm` в отдельной рабочей копии. Команда обновляет манифест и таблицы Confirmation. Оригинальные обученные веса не распространяются.

Crossval, Bridge, Parallel и Finish используют одинаковые входные данные и предобученные энкодеры. Подготовьте их один раз через `bash finish/install.sh`. Для повторного использования уже готовых файлов можно явно указать каталог с `.venv`, `work/data` и `work/models` через переменную окружения `BIONNE_BASE` в Bridge, Parallel и Finish.

Скрипты [analysis](analysis) обрабатывают архивы ранних экспериментов. Для их запуска используйте форму `python -m analysis.analyze_cv` из `src`. Исторические ZIP не входят в поставку. Для графиков ранних серий достаточно опубликованных CSV и дополнительно установленного Matplotlib, например `python -m analysis.plot_cv`. Для проверки финальных таблиц без архивов перейдите в корень и выполните `python3 tools/verify_results.py`.

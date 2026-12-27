# Как повторить эксперимент

[Главная](../README.md) · [Отчёт](REPORT.md) · [Описание результатов](../results/README.md)

Для проверки чисел достаточно обычного Python. Для повторного обучения используется одна Tesla V100. Финальная серия запускается самостоятельно, все предыдущие этапы можно пропустить.

## 1. Проверка без GPU

```bash
git clone https://github.com/Shmel131/FINAL_PROJECT_2026.git
cd FINAL_PROJECT_2026
python3 tools/verify_results.py
python3 tools/figures.py
```

Первая команда Python сверяет контрольные суммы базового кода, пересчитывает средние и стандартные отклонения по seed, Macro-F1 по классам и парные разницы. Ожидаемый результат — 515 обучений CV, выбор `heads_mix` с 0,52974 и 31 финальный запуск. Вторая команда пересобирает SVG из CSV. Обе используют стандартную библиотеку.

CSV достаточно для проверки агрегатов. Для пересчёта исходных предсказаний, интервалов по документам и времени нужен новый прогон.

## 2. Сервер и окружение

Эксперименты проводились на сервере с Ubuntu 24.04, Intel Xeon E5-2680 v4, 128 ГБ ОЗУ и одной **NVIDIA Tesla V100 PCIe 32 ГБ**. Исходное окружение — [Python 3.12.3, PyTorch 2.7.1+cu118 и CUDA 11.8](../results/v100/environment.json). Версии библиотек заданы в [requirements.txt](../src/requirements.txt).

| Что проверить | Условие запуска |
|---|---|
| ОС и Python | Linux, Python 3.11 или 3.12, `venv`, `tmux`, рабочий драйвер NVIDIA |
| GPU | Видеокарта 0 — V100 с поддержкой `sm_70`, свободно от 24 ГиБ видеопамяти |
| Питание и температура | Лимит до 200 Вт, температура ниже 78 °C. Очередь контролирует эти значения |
| Диск | От 20 ГиБ свободного места для установки с нуля, от 5 ГиБ перед стартом |
| Сеть | При установке загружаются зависимости, данные GitHub и две базовые модели Hugging Face |

После клонирования перейдите из корня репозитория в `src`. Все дальнейшие команды выполняются **из src**. Запуск на другой видеокарте потребует адаптации [проверок GPU](../src/finish/worker.py).

```bash
cd src
sudo apt-get update
sudo apt-get install -y python3-venv tmux
df -h .
nvidia-smi -i 0 --query-gpu=name,power.limit,temperature.gpu,memory.free --format=csv
```

На выделенном сервере для повторения условий эксперимента установите лимит, если он выше 200 Вт. Команда меняет настройку GPU 0 для всех процессов. Проверьте её после перезагрузки.

```bash
sudo nvidia-smi -i 0 -pl 200
bash finish/install.sh
```

Установка создаст `.venv`, `work/data` и `work/models`, проверит хеши и подготовит план. Отдельно активировать окружение не требуется. Для проверки пересечений и контрольных сумм test скачивается заранее в `work/evaluation`, если отсутствует в `work/data`. Эталонные связи разбираются для оценки после фиксации предсказаний.

<details>
<summary>Версии данных и предобученных моделей</summary>

- [Train и dev](https://github.com/nerel-ds/NEREL-BIO/tree/e48e79467e706aca696304523ce3f636d4aa8e40/BioNNE-R/data/ru) и [test](https://github.com/nerel-ds/NEREL-BIO/tree/6f3296544cd7b4665bd61c5098d1431a271e6bc2/BioNNE-R/data/ru/test) закреплены в [core.py](../src/core.py).
- [DeepPavlov/rubert-base-cased](https://huggingface.co/DeepPavlov/rubert-base-cased/tree/4036cab694767a299f2b9e6492909664d9414229) и [cointegrated/rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae) загружаются по конкретным ревизиям.
- Контрольные суммы [весов](../src/weights.json), [входных файлов](../src/crossval/inputs.json), [текстов](../src/crossval/texts.json) и [test](../src/finish/heldout.py) проверяет код.

</details>

## 3. Проверка и запуск

```bash
bash finish/start.sh plan
bash finish/start.sh selftest
bash finish/start.sh check
bash finish/start.sh smoke && bash finish/start.sh start
```

`smoke` проверяет цепочку действий на маленькой выборке за одну эпоху. Вместо test используются два документа dev. Для такой проверки на CPU после установки есть `bash finish/start.sh cpu`. Результаты пробных запусков хранятся отдельно от основного.

`start` создаёт сессию `tmux` с именем `bionne-finish`. После сообщения о запуске SSH можно закрыть. Основная очередь обучает до трёх моделей одновременно. На исходном сервере полный прогон занял **30 ч 04 мин 49 с**.

| Команда | Действие |
|---|---|
| `bash finish/start.sh status` | Показать этап, число завершённых заданий и последние строки журнала |
| `bash finish/start.sh log` | Следить за журналом. Ctrl+C завершает просмотр |
| `bash finish/start.sh stop` | Запросить паузу и дождаться состояния `paused` |
| `bash finish/start.sh start` | Продолжить в том же каталоге после остановки |
| `bash finish/start.sh pack` | Собрать локальный архив результатов |

При продолжении не запускайте установку повторно. Сохраните код, `.venv`, план и `work/`. Незавершённый учитель стартует заново. Ученик продолжит с последней сохранённой контрольной точки.

## 4. Как понять, что запуск сопоставим

1. **CV.** В [плане](../src/finish/design.py) 5 фолдов. Три учителя на фолд и 10 вариантов ученика с 10 инициализациями дают 515 обучений. Seed учеников — 42, 101, 202, 303, 404, 505, 606, 707, 808, 909. У учителей используются первые три.
2. **Отбор.** Сводки строятся после 65, 165, 365 и 515 обучений. Лимит CV — 48 часов с первого старта, включая паузы. Если время истекло или вызван `finalize`, используется последний полный блок. Для сравнения с опубликованной серией проверьте `cv_jobs_used = 515` и 10 seed в `work/finish/selection.json`.
3. **Повторное обучение.** Учеников обучают на первых семи seed, учителя — на трёх. Если выбор совпал с Mix или Gap Mix, будет 24 запуска. При выборе Heads Mix получилось 31. Числа могут немного расходиться из-за вычислений на GPU.
4. **Оценка.** После завершения всех предсказаний считается качество на test. Затем один процесс измеряет задержку моделей с seed 42 на dev. [Подробный протокол](REPORT.md#что-входит-в-задержку).

```bash
cat work/finish/selection.json
cat work/finish/final/summary_ru.md
cat work/finish/final/solo_timing.csv
```

Состояние `complete` означает завершение всей серии. Сравните свои `work/finish/oof.csv` и `work/finish/final/test.csv` с [OOF](../results/finish_546/oof.csv) и [test](../results/finish_546/final/test.csv). Локальные веса seed 42 лежат в `work/finish/final/jobs/f1_*_s42/best.pt`. Рабочий каталог исключён из Git.

## 5. Дополнительные проверки

После установки можно проверить модули всех серий на CPU без повторного обучения.

```bash
.venv/bin/python -m unittest -v test_pipeline test_crossval night.test_night \
  night.test_confirm night.test_final bridge.test_bridge parallel.tests finish.tests
```

Команды ранних серий и зависимости между ними собраны в [описании кода](../src/README.md).

# hw7_bd: Spark ALS на MovieLens 20M

Рекомендательная система на явных рейтингах MovieLens 20M: временное разбиение 70/15/15 по пользователям, подбор ALS, первые 10 рекомендаций без просмотренных, метрики P@10 / R@10 / MAP@10 / RMSE / покрытия, популярность и резервная стратегия холодного старта. Корень репозитория соответствует каталогу `homework_07/` из задания.

Отчёт: [results/report.md](results/report.md). Сведения о наборе и лицензия: [docs/DATASET.md](docs/DATASET.md), [docs/ml-20m-README.txt](docs/ml-20m-README.txt).

## Структура
    configs/   base.json (пути, Spark, разбиение), plan.json (план подбора и решения, зафиксированы до обучения)
    src/       prepare.py, train_als.py, recommend.py, evaluate.py (+ final_eval.py, diagnostics.py, make_report.py)
    tests/     17 тестов (разбиение и инварианты, метрики, рекомендации и холодный старт)
    results/   raw_measurements.csv, metrics.json, coverage.json, top10.parquet, report.md, raw/ (журналы и конфиги)

## Окружение
WSL2 Ubuntu 24.04, Java 17, Python 3.12, PySpark 4.3.0; Spark `local[8]`, куча драйвера 7 ГБ, для WSL выделено 10 ГБ (`.wslconfig`: `memory=10GB`).

## Последовательность команд: от загрузки данных до итоговой таблицы

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # 1. данные: скачать ml-20m.zip (https://grouplens.org/datasets/movielens/20m/) в корень репозитория
    mkdir -p data && unzip -q ml-20m.zip -d data/
    # 2. тесты
    pytest -q
    # 3. временное разбиение, проверки и профиль (results/split_profile.json)
    python -u -m src.prepare
    # 4. подбор ALS: 8 запусков, каждый в отдельном процессе; цикл останавливается на сбое
    #    или после записи results/selected_config.json (около 1.5-2 часов)
    for i in $(seq 1 12); do python -u -m src.train_als --one >> results/raw/als_tuning.log 2>&1; rc=$?; [ $rc -ne 0 ] && break; done
    # 5. финальная оценка на test (только после фиксации results/selected_config.json)
    python -u -m src.final_eval
    # 6. диагностика и примеры
    python -u -m src.diagnostics
    # 7. итоговые таблицы в приложение к отчёту
    python -m src.make_report

Модели ALS сохраняются в `work/models/` (не в репозитории). Быстрая проверка конвейера на 2% пользователей: `python -u -m src.train_als --smoke` и `python -u -m src.final_eval --smoke`.
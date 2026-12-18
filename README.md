# Предиктивное обслуживание двигателей (NASA C-MAPSS), вариант Б

Итоговая аттестация курса «Инженер-архитектор в сфере искусственного интеллекта».
Задача: предсказать отказ двигателя в ближайшие 7 циклов (полётов) по данным датчиков.

Источник данных и допущений: Saxena A., Goebel K., Simon D., Eklund N. *Damage Propagation Modeling for Aircraft Engine Prognostics*. PHM'08, 2008.
Цикл в данных — один снимок за полёт, поэтому горизонт «7 дней» принят как 7 циклов. Метка target = 1, если до отказа осталось не более 7 циклов.

## Результаты (финальная модель HistGradientBoosting)

| Метрика | Отложенные двигатели | Официальный тест (последний цикл) |
|---|---|---|
| Recall | 0.842 | 0.588 (10 из 17) |
| FPR | 0.009 | 0.026 |
| Precision | 0.771 | 0.357 |
| PR-AUC | 0.887 | 0.398 |

Инференс модели: 0.69 мс на строку (требование < 50 мс выполнено).
Требование Recall >= 0.85 выполнено частично: на отложенных двигателях 0.842, на официальном тесте 0.588 (всего 17 положительных примеров).

## Структура проекта

```
predictive_maintenance_project/
  README.md, requirements.txt, .gitignore, .env.example
  app                  features.py, main.py
  data/raw/            файлы NASA (train_/test_/RUL_FD00X.txt)
  data/processed/      features.pkl - промежуточные признаки
  data/sample/         файлы из браузера для scrapper.py в случае недоступности веб-страниц
  sql/                 schema.sql, layers.sql, queries.sql
  src/                 etl_pipeline.py, train_experiments.py, load_model.py
  models/              final_model.joblib, preproc.joblib
  notebooks/           01_data_preparation.ipynb, 02_baseline_model.ipynb, 03_model_experiments.ipynb, 04_final_model.ipynb
  results/             results.json, eda.pkl, логи запусков
  docs/                report_DI.pdf, presentation.pdf,data_dictionary.csv
  feature_store/       config.py, db.py, etl.py, features.py, materialize.py, online-store.py, scrape.py                      
  deployment/ml-container/   Docker-проект (Dockerfile, train.py, data/, out/)
  monitoring/          alerts.yml, prometheus.ynml, drift.py 
  streaming/           admin.py, config.py, consumer.py, producer.py
  tests/                uni-test files
  results/             отчёт, презентация, выходы моделей и эксперимента с undersampling и повышением порога
```

## Запуск конвейера

1. Установить зависимости: `pip install -r requirements.txt`
2. Создать папки `data/raw` и `data/processed` и положить в `data/raw` файлы `train_FD001..4.txt`, `test_FD001..4.txt`, `RUL_FD001..4.txt`.
3. Построить слои данных и признаки: `python src/etl_pipeline.py data/raw .`
   Создаёт `pm.db` (SQLite), таблицы raw_*, cleaned_*, enriched_train, features_train и файлы признаков.
4. Обучить и оценить модели: `python src/train_experiments.py .`
   Сохраняет метрики в `results/results.json`, графики в `docs/figures/`, модель в `models/final_model.joblib`.
5. Проверить загрузку модели: `python src/load_model.py models/final_model.joblib`
6. (Доп опция) Эксперимент с undersampling: `python src/undersampling_experiment.py .` — результаты в `results/undersampling.json` и `docs/undersampling.md`.

## Слои данных (SQL)

- Raw: исходные таблицы без изменений.
- Cleaned: имена датчиков по таблице 2 статьи, удалены дубликаты.
- Enriched: максимальный цикл двигателя, RUL, метка target.
- Features: нормализация по режиму работы, скользящие среднее и СКО за 5 циклов, разность с t-5 (67 признаков).

Слои строятся конвейером src/etl_pipeline.py в SQLite (pm.db) и переносятся в PostgreSQL (схема layers: raw_train, raw_test, raw_rul, cleaned_train, cleaned_test, enriched_train, features_train) скриптом python src/sqlite_to_postgres.py --sqlite pm.db.
Параметры подключения задаются переменными PG_HOST, PG_PORT, PG_DB, PG_USER, PG_PASSWORD.
Модели обучаются на данных из SQLite.

## Перенос слоёв в PostgreSQL

Слои из pm.db копируются в PostgreSQL (база rul, схема layers) скриптом src/sqlite_to_postgres.py.
1.	Поднять PostgreSQL:
docker compose -f docker-compose.full.yml up -d postgres

2.	Задать параметры подключения (PowerShell).
$env:PG_HOST="127.0.0.1"; $env:PG_PORT="5432"
$env:PG_DB="rul"; $env:PG_USER="postgres"; $env:PG_PASSWORD="postgres"

3.	Перенести таблицы (по умолчанию все; --tables raw_train для одной):
python src/sqlite_to_postgres.py --sqlite pm.db

Скрипт выводит по строке на таблицу: имя: N -> N [OK] (число строк в SQLite и в PostgreSQL), при расхождении MISMATCH.
4.	Проверить результат:
docker compose -f docker-compose.full.yml exec postgres psql -U postgres -d rul -c "\dt layers.*"

Переносятся таблицы raw_train, raw_test, raw_rul, cleaned_train, cleaned_test, enriched_train, features_train. Модели обучены на данных из SQLite; копия в PostgreSQL используется Feature Store и потоковым блоком.


## Docker (deployment/ml-container)

Обучение логистической регрессии на FD001 внутри контейнера. Из папки `ml-container` (PowerShell):

```
docker build -t ml-trainer .
docker run --rm -v "${PWD}\data:/app/data:ro" -v "${PWD}\out:/app/out" ml-trainer
```

В консоль выводятся accuracy, precision, recall, f1, FPR, матрица ошибок и classification report; в `out/` сохраняются `model.joblib` и `metrics.json`.
В cmd вместо `${PWD}` используйте `%cd%`.

## Ограничения

- Основной конвейер и обучение работают на SQLite (pm.db); слои продублированы в PostgreSQL (схема layers), offline Feature Store и поток Kafka используют PostgreSQL.
- Метка «отказ в ближайшие 7 циклов» и допущение «1 цикл = 1 сутки» — определения проекта.
- Данные синтетические; метка «отказ в ближайшие 7 циклов» — определение проекта, в статье её нет.
- Kafka-поток проверен на FD001; мониторинг и пороги дрейфа не калибровались на реальном парке.
- Web scraping ограничен двумя страницами Wikipedia.

## EDA и очистка

Отчёт о структуре, статистике, корреляциях, выбросах и балансе классов: `docs/eda/eda_report.md`
(генерируется `python src/eda_cleaning.py --sqlite pm.db`).

Решения по очистке:
- Пропуски: нет (0 в raw_train), заполнение не требовалось.
- Дубликаты: проверены по ключу (ds, unit, cycle), не найдены.
- Выбросы: оставлены. Рост показаний датчиков перед отказом — полезный сигнал для изучения.
- Категориальные значения: номер поднабора ds и режим работы.
- Вычисляемые столбцы: RUL и target (enriched_train), скользящие среднее и СКО, разности (features_train).

## API, мониторинг и дрейф

Каталоги `app/` (FastAPI, расчёт признаков), `monitoring/` (дрейф, Prometheus), `tests/`; файлы `requirements-api.txt`, `Dockerfile.api`, `docker-compose.monitoring.yml`.
Подробности и команды для Anaconda: `docs/api_monitoring.md`. Запуск: `pip install -r requirements-api.txt`, затем `uvicorn app.main:app --reload`.

## Feature Store, Kafka и тесты (дополнительные блоки 4-6)
Подробности и команды: README_data_blocks.md.
- sql/schema.sql - таблицы offline-хранилища (PostgreSQL) и SQL-функции backfill_rolling_features, backfill_rul.
- feature_store/ - features.py, etl.py (ETL raw -> признаки -> PostgreSQL), online_store.py + materialize.py (Redis), scrape.py (обогащение через web scraping).
- streaming/ - producer.py, consumer.py, admin.py (Kafka).
- docker-compose.full.yml, docker/Dockerfile.stream - запуск всего стека.
- tests/, pytest.ini - unit и интеграционные тесты, отчёт о покрытии.


## Потоковая обработка (Kafka)
Producer читает циклы двигателей из PostgreSQL и отправляет их в топик engine.cycles (маршрутизация по двигателю, повторы, асинхронная отправка).
Группа consumer'ов вызывает POST /predict_raw и записывает событие (вероятность, флаг тревоги) в таблицу stream_events;
смещение фиксируется только после успешной записи в БД. Датчики s1...s21 переименовываются в 16 имён признаков модели
(SENSOR_MAP в streaming/consumer.py: T24, T30, T50, P15, P30, Nf, Nc, epr, Ps30, phi, NRf, NRc, BPR, htBleed, W31, W32).

docker compose -f docker-compose.full.yml up -d --build --scale consumer=3
python -m streaming.producer --ds FD001 --units 1 2 3
docker compose -f docker-compose.full.yml exec postgres psql -U postgres -d rul -c "SELECT count(*), count(probability), count(*) FILTER (WHERE alert) FROM stream_events;"
pytest

Результат прогона FD001: 20 631 событие в stream_events; пробный запуск producer - 658 сообщений, 0 ошибок.
Если переменная API_URL не задана, consumer только записывает события, а probability остаётся пустой.

## Ноутбуки

Ноутбуки в папке `notebooks/` повторяют основные шаги проекта и используют те же данные и то же разбиение по двигателям, что скрипты из `src/`.

| `01_data_preparation.ipynb` | Загрузка данных, EDA, слои Raw, Cleaned, Enriched, Features |
| `02_baseline_model.ipynb` | Baseline: LogReg (`class_weight='balanced'`), порог 0,5 |
| `03_model_experiments.ipynb` | Пять моделей, подбор гиперпараметров (`RandomizedSearchCV` + `GroupKFold`), undersampling |
| `04_final_model.ipynb` | Финальная модель HistGB, порог 0,94, отложенные двигатели и официальный тест |

Ноутбуки запускают из корня проекта или из папки `notebooks/`: путь к `src/` и `data/processed/features.pkl` определяется автоматически.

Значения могут отличаться от отчёта в третьем знаке из-за версий библиотек и случайности при подборе гиперпараметров; итоговые числа проекта лежат в `results/results.json`.



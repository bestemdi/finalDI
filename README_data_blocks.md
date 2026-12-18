# Дополнительные блоки: Feature Store, Kafka, тесты

## Структура
- `sql/schema.sql` - таблицы offline-хранилища и SQL-функции (`backfill_rolling_features`, `backfill_rul`)
- `feature_store/` - `features.py` (признаки), `etl.py` (ETL), `online_store.py` + `materialize.py` (Redis), `scrape.py` (web scraping)
- `streaming/` - `producer.py`, `consumer.py`, `admin.py` (Kafka)
- `docker-compose.full.yml`, `docker/Dockerfile.stream` - запуск всего проекта
- `tests/` - unit и интеграционные тесты, `pytest.ini` - порог покрытия и отчёт
- `data/raw/` - исходные файлы NASA C-MAPSS (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` и др.)

## База данных
Используется PostgreSQL: база `rul`, пользователь `postgres`
(значения задаются в `docker-compose.full.yml`; порт 5432 проброшен на localhost).

## Запуск
Все команды выполняются из корня проекта.

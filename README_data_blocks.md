# Дополнительные блоки: Feature Store, Kafka, тесты

## Структура
- `sql/schema.sql` - таблицы offline-хранилища и SQL-функции (`backfill_rolling_features`, `backfill_rul`)
- `feature_store/` - `features.py` (признаки), `etl.py` (ETL), `online_store.py` + `materialize.py` (Redis), `scrape.py` (web scraping)
- `streaming/` - `producer.py`, `consumer.py`, `admin.py` (Kafka)
- `docker-compose.full.yml`, `docker/Dockerfile.stream` - запуск всего проекта
- `tests/` - unit и интеграционные тесты, `pytest.ini` - порог покрытия и отчёт

## Запуск
```
pip install -r requirements-data.txt
docker compose -f docker-compose.full.yml up -d --build
python -m feature_store.etl --ds FD001
python -m feature_store.scrape
python -m feature_store.materialize --ds FD001
python -m streaming.producer --ds FD001 --units 1 2 3
```
Масштабирование consumer-группы: `docker compose -f docker-compose.full.yml up -d --scale consumer=3`.

## Проверка
```
docker compose -f docker-compose.full.yml exec postgres psql -U pm -d features -c "SELECT count(*) FROM engine_features;"
docker compose -f docker-compose.full.yml exec postgres psql -U pm -d features -c "SELECT * FROM stream_events LIMIT 5;"
docker compose -f docker-compose.full.yml exec redis redis-cli HGETALL features:FD001:1
pytest
```

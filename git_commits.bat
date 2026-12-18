@echo off
git add sql feature_store && git commit -m "feat: offline feature store (PostgreSQL schema, ETL, SQL backfill functions)"
git add feature_store/online_store.py feature_store/materialize.py && git commit -m "feat: online feature store on Redis with materialization"
git add feature_store/scrape.py && git commit -m "feat: web scraping enrichment (sensor dictionary, Wikipedia text)"
git add streaming && git commit -m "feat: Kafka producer and consumer with manual offset commit"
git add docker docker-compose.full.yml requirements-data.txt && git commit -m "build: full docker compose (postgres, redis, kafka, consumer)"
git add tests pytest.ini && git commit -m "test: unit and integration tests, coverage config"
git add .gitignore README_data_blocks.md && git commit -m "docs: README for data blocks, gitignore"

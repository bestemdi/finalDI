# ml-container: предиктивное обслуживание (NASA C-MAPSS FD001)

Логистическая регрессия предсказывает, откажет ли двигатель в ближайшие 7 циклов (полётов).
Источник данных и допущения: `docs/SOURCES.md`; расшифровка колонок: `docs/data_dictionary.csv`.

```
ml-container/
  Dockerfile, requirements.txt, train.py
  data/turbofan_fd001.csv   # признаки + target
  out/                      # model.joblib, metrics.json
  docs/                     # SOURCES.md, data_dictionary.csv
```

## Запуск (PowerShell, из папки проекта)
```
docker build -t ml-trainer .
docker run --rm -v "${PWD}\data:/app/data:ro" -v "${PWD}\out:/app/out" ml-trainer
```

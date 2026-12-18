# API, мониторинг и контроль дрейфа

## Окружение (Anaconda)
```
conda create -n pm python=3.11
conda activate pm
pip install -r requirements-api.txt
python -m ipykernel install --user --name pm --display-name "Python (pm)"
```
Если `models/final_model.joblib` выдаёт предупреждение о версии scikit-learn, переобучите модель в этом окружении: `python src/train_experiments.py .`

## Запуск сервиса
```
uvicorn app.main:app --reload
```
Документация: http://127.0.0.1:8000/docs, метрики Prometheus: http://127.0.0.1:8000/metrics/

Эндпоинты: `GET /health`, `POST /predict_raw` (снимок датчиков одного цикла; признаки считаются внутри сервиса по истории двигателя),
`POST /predict` (готовые 67 признаков), `POST /reset/{ds}/{unit}` (сбросить историю), `GET /drift`.
Порог (0.94), горизонт (7 циклов) и список признаков берутся из `models/final_model.joblib`.

Пример `POST /predict_raw`:
```json
{"ds": 1, "unit": 1, "cycle": 1, "op_settings": [-0.0007, -0.0004, 100.0],
 "sensors": {"T24": 641.82, "T30": 1589.7, "...": "все датчики из SENS, 16 штук"}}
```
Имена датчиков см. `docs/data_dictionary.csv`; постоянные T2, P2, farB, Nf_dmd, PCNfR_dmd не передаются.
Первые 5 циклов двигателя признаки скользящего окна считаются по короткой истории (как и в ETL).

## Проверка расчёта признаков
`app/features.py` повторяет `src/etl_pipeline.py`. Сверка на 12 двигателях (по 3 из каждого поднабора, 480 циклов):
максимальное расхождение с признаками ETL 1.8e-14.
Время «расчёт признаков + predict_proba» без HTTP (моя среда): медиана 1.4 мс (FD001), 2.3 мс (FD002, есть KMeans), p95 не выше 2.4 мс.
Время с HTTP-слоем измеряется гистограммой `predict_latency_seconds` (без сетевой части).

## Мониторинг
Метрики: `predict_requests_total`, `predict_alerts_total`, `predict_errors_total`, `predict_latency_seconds`, `predict_probability`, `feature_drift_share`.
Каждый ответ пишется в `logs/predictions.csv` (время, ds, unit, цикл, вероятность, тревога). Recall/FPR на боевых данных считаются
отдельно, когда становятся известны фактические отказы (метки приходят с задержкой).

Prometheus + Grafana: `docker compose -f docker-compose.monitoring.yml up --build`, Prometheus на :9090, Grafana на :3000.
Правила оповещений в `monitoring/alerts.yml`: p95 инференса > 50 мс, доля дрейфующих признаков >= 0.5.

## Дрейф
`monitoring/drift.py`: KS-тест и PSI по каждому из 67 признаков относительно эталона (5000 строк обучающей выборки, `models/reference.joblib`).
Признак дрейфует, если KS >= 0.2 при p < 0.01 или PSI >= 0.2; набор данных дрейфует, если таковы >= 50% признаков.
```
python monitoring/drift.py make-reference data/processed/features.pkl
python monitoring/drift.py check logs/features_log.csv
```
`GET /drift` считает то же по последним 1000 запросам (минимум 200).
Демонстрация (`results/drift_demo.json`): случайные 1000 строк официального теста: дрейфуют 12% признаков (датчики на ранних циклах жизни двигателя);
те же строки с искусственным сдвигом +1.5 у 12 признаков: 24%. Порог 50% в этих примерах не достигнут; пороги стоит калибровать на реальном потоке.

## Что не проверено
FastAPI-сервис (`app/main.py`) и Docker-файлы синтаксически проверены, но не запускались: в моей среде нет fastapi/uvicorn и Docker.
Протестированы расчёт признаков, drift.py и тесты `tests/test_drift.py`. `tests/test_api.py` запустится у вас: `pytest tests`.

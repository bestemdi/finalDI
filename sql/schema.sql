-- Offline feature store (PostgreSQL). Выполняется автоматически при первом старте контейнера postgres.
CREATE TABLE IF NOT EXISTS raw_cycles (
    ds      TEXT    NOT NULL,
    unit    INTEGER NOT NULL,
    cycle   INTEGER NOT NULL,
    op1 DOUBLE PRECISION, op2 DOUBLE PRECISION, op3 DOUBLE PRECISION,
    s1 DOUBLE PRECISION,
    s2 DOUBLE PRECISION,
    s3 DOUBLE PRECISION,
    s4 DOUBLE PRECISION,
    s5 DOUBLE PRECISION,
    s6 DOUBLE PRECISION,
    s7 DOUBLE PRECISION,
    s8 DOUBLE PRECISION,
    s9 DOUBLE PRECISION,
    s10 DOUBLE PRECISION,
    s11 DOUBLE PRECISION,
    s12 DOUBLE PRECISION,
    s13 DOUBLE PRECISION,
    s14 DOUBLE PRECISION,
    s15 DOUBLE PRECISION,
    s16 DOUBLE PRECISION,
    s17 DOUBLE PRECISION,
    s18 DOUBLE PRECISION,
    s19 DOUBLE PRECISION,
    s20 DOUBLE PRECISION,
    s21 DOUBLE PRECISION,
    PRIMARY KEY (ds, unit, cycle)
);

CREATE TABLE IF NOT EXISTS engine_features (
    ds    TEXT    NOT NULL,
    unit  INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    s2_roll5  DOUBLE PRECISION,
    s4_roll5  DOUBLE PRECISION,
    s7_roll5  DOUBLE PRECISION,
    s11_roll5 DOUBLE PRECISION,
    s12_roll5 DOUBLE PRECISION,
    s15_roll5 DOUBLE PRECISION,
    s21_roll5 DOUBLE PRECISION,
    s11_delta DOUBLE PRECISION,
    rul       INTEGER,
    updated_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (ds, unit, cycle)
);

CREATE TABLE IF NOT EXISTS sensor_dictionary (
    sensor      TEXT PRIMARY KEY,
    symbol      TEXT,
    description TEXT,
    unit        TEXT
);

CREATE TABLE IF NOT EXISTS web_enrichment (
    id          SERIAL PRIMARY KEY,
    source_url  TEXT NOT NULL,
    title       TEXT,
    text        TEXT,
    scraped_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS stream_events (
    ds    TEXT    NOT NULL,
    unit  INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    probability DOUBLE PRECISION,
    alert BOOLEAN,
    kafka_partition INTEGER,
    kafka_offset BIGINT,
    processed_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (ds, unit, cycle)
);

-- Заполнение исторических данных: скользящие средние по окну в 5 циклов (оконные функции SQL).
CREATE OR REPLACE FUNCTION backfill_rolling_features(p_ds TEXT)
RETURNS INTEGER AS $$
DECLARE n INTEGER;
BEGIN
    INSERT INTO engine_features AS f (ds, unit, cycle, s2_roll5, s4_roll5, s7_roll5, s11_roll5,
                                      s12_roll5, s15_roll5, s21_roll5, s11_delta, updated_at)
    SELECT ds, unit, cycle,
           avg(s2)  OVER w, avg(s4)  OVER w, avg(s7)  OVER w, avg(s11) OVER w,
           avg(s12) OVER w, avg(s15) OVER w, avg(s21) OVER w,
           s11 - first_value(s11) OVER (PARTITION BY ds, unit ORDER BY cycle),
           now()
    FROM raw_cycles
    WHERE ds = p_ds
    WINDOW w AS (PARTITION BY ds, unit ORDER BY cycle ROWS BETWEEN 4 PRECEDING AND CURRENT ROW)
    ON CONFLICT (ds, unit, cycle) DO UPDATE SET
        s2_roll5 = EXCLUDED.s2_roll5,   s4_roll5 = EXCLUDED.s4_roll5,
        s7_roll5 = EXCLUDED.s7_roll5,   s11_roll5 = EXCLUDED.s11_roll5,
        s12_roll5 = EXCLUDED.s12_roll5, s15_roll5 = EXCLUDED.s15_roll5,
        s21_roll5 = EXCLUDED.s21_roll5, s11_delta = EXCLUDED.s11_delta,
        updated_at = now();
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$ LANGUAGE plpgsql;

-- Остаточный ресурс для обучающих выборок: максимум цикла двигателя минус текущий цикл.
CREATE OR REPLACE FUNCTION backfill_rul(p_ds TEXT, p_cap INTEGER DEFAULT 125)
RETURNS INTEGER AS $$
DECLARE n INTEGER;
BEGIN
    UPDATE engine_features f
    SET rul = LEAST(m.max_cycle - f.cycle, p_cap)
    FROM (SELECT unit, max(cycle) AS max_cycle FROM raw_cycles WHERE ds = p_ds GROUP BY unit) m
    WHERE f.ds = p_ds AND f.unit = m.unit;
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$ LANGUAGE plpgsql;

-- Баланс классов по поднаборам
SELECT ds, COUNT(*) AS n, AVG(target) AS share_failure_7 FROM enriched_train GROUP BY ds;
-- Длина жизни двигателей
SELECT ds, MIN(max_cycle), AVG(max_cycle), MAX(max_cycle) FROM (SELECT DISTINCT ds, unit, max_cycle FROM enriched_train) t GROUP BY ds;
-- Проверка дубликатов в raw
SELECT COUNT(*) - COUNT(DISTINCT ds||'-'||unit||'-'||cycle) AS dups FROM raw_train;

-- Cleaned layer: имена датчиков по таблице 2 статьи Saxena et al. (PHM'08), удалены дубликаты,
-- добавлены вычисляемые столбцы: максимальный цикл двигателя, RUL, метка target (RUL <= 7 циклов/полётов)
DROP TABLE IF EXISTS cleaned_train;
CREATE TABLE cleaned_train AS
SELECT DISTINCT ds, unit, cycle, op_setting_1, op_setting_2, op_setting_3,
  s1 AS T2, s2 AS T24, s3 AS T30, s4 AS T50, s5 AS P2, s6 AS P15, s7 AS P30, s8 AS Nf, s9 AS Nc,
  s10 AS epr, s11 AS Ps30, s12 AS phi, s13 AS NRf, s14 AS NRc, s15 AS BPR, s16 AS farB,
  s17 AS htBleed, s18 AS Nf_dmd, s19 AS PCNfR_dmd, s20 AS W31, s21 AS W32
FROM raw_train;

DROP TABLE IF EXISTS cleaned_test;
CREATE TABLE cleaned_test AS
SELECT DISTINCT ds, unit, cycle, op_setting_1, op_setting_2, op_setting_3,
  s1 AS T2, s2 AS T24, s3 AS T30, s4 AS T50, s5 AS P2, s6 AS P15, s7 AS P30, s8 AS Nf, s9 AS Nc,
  s10 AS epr, s11 AS Ps30, s12 AS phi, s13 AS NRf, s14 AS NRc, s15 AS BPR, s16 AS farB,
  s17 AS htBleed, s18 AS Nf_dmd, s19 AS PCNfR_dmd, s20 AS W31, s21 AS W32
FROM raw_test;

-- Enriched layer: RUL и целевая переменная
DROP TABLE IF EXISTS enriched_train;
CREATE TABLE enriched_train AS
SELECT c.*, m.max_cycle, (m.max_cycle - c.cycle) AS rul,
       CASE WHEN m.max_cycle - c.cycle <= 7 THEN 1 ELSE 0 END AS target
FROM cleaned_train c
JOIN (SELECT ds, unit, MAX(cycle) AS max_cycle FROM cleaned_train GROUP BY ds, unit) m
  ON c.ds = m.ds AND c.unit = m.unit;

-- Features layer (таблица features_train) создаётся скриптом src/etl_pipeline.py:
-- нормализация по режиму работы, скользящие среднее/СКО за 5 циклов, разность с t-5.

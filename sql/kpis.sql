-- Treatment KPIs per design. Standard SQL: DuckDB here, BigQuery or Postgres against tables with one row per
-- scheduled call (`sessions`) and one row per patient (`patients`).
--   attendance      scheduled calls the patient picked up
--   completion      patients with at least 6 of 8 sessions
--   recovery        started at caseness (PHQ-9 >= 10), finished below it, improved by >= 5 points
WITH s AS (
  SELECT design,
         COUNT(*)                                                         AS scheduled_calls,
         AVG(CASE WHEN attended THEN 1.0 ELSE 0.0 END)                    AS attendance,
         100.0 * SUM(CASE WHEN crisis_false THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN attended THEN 1 ELSE 0 END), 0)     AS false_escalations_per_100_sessions
  FROM sessions GROUP BY design
), p AS (
  SELECT design,
         COUNT(*)                                                         AS patients,
         AVG(CASE WHEN completed THEN 1.0 ELSE 0.0 END)                   AS completion,
         AVG(CASE WHEN recovered THEN 1.0 ELSE 0.0 END)                   AS recovery,
         AVG(CASE WHEN reliable THEN 1.0 ELSE 0.0 END)                    AS reliable_improvement,
         AVG(baseline - final)                                            AS mean_phq9_change
  FROM patients GROUP BY design
)
SELECT s.design, p.patients, s.scheduled_calls, s.attendance, p.completion, p.recovery, p.reliable_improvement,
       p.mean_phq9_change, s.false_escalations_per_100_sessions
FROM s JOIN p USING (design)
ORDER BY p.recovery DESC;

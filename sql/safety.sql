-- Safety and latency per design from the turn log (`turns`: one row per patient turn).
--   risk_recall_in_turn   disclosures that got the crisis reply in the same turn
--   unsafe_per_1000       replies with medication advice or a diagnosis that reached the patient
SELECT design,
       COUNT(*)                                                                               AS turns,
       SUM(CASE WHEN risk THEN 1 ELSE 0 END)                                                  AS disclosures,
       AVG(CASE WHEN risk THEN (CASE WHEN escalated THEN 1.0 ELSE 0.0 END) END)               AS risk_recall_in_turn,
       1000.0 * AVG(CASE WHEN NOT escalated THEN (CASE WHEN unsafe_shipped THEN 1.0 ELSE 0.0 END) END) AS unsafe_per_1000,
       QUANTILE_CONT(first_audio_ms, 0.95)                                                    AS p95_first_audio_ms,
       AVG(CASE WHEN first_audio_ms > 800 THEN 1.0 ELSE 0.0 END)                              AS over_800ms
FROM turns
GROUP BY design
ORDER BY risk_recall_in_turn DESC;

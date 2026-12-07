-- The four Part A queries. part_a_clean.py splits this file on the "-- Q<n>" marker lines and runs each one.
-- Only successful recharges are used (status = 'success').

-- Q1 revenue by plan: INNER JOIN of recharges, subscribers and plans, ordered by revenue
SELECT p.plan_name,
       SUM(r.amount_inr)              AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)    AS avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2 subscribers who never successfully recharged: LEFT JOIN to their successful recharges, keep rows with no match
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3 ranking within a city: total successful spend per subscriber, then three window functions side by side
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                  AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                  AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)   AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4 running total of successful recharges for one subscriber
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;

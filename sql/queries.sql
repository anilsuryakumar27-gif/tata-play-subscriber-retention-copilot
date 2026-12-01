-- Q1: revenue by plan, average successful recharge, and distinct subscriber count.
SELECT p.plan_name, SUM(r.amount_inr) AS total_revenue_inr,
       ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r JOIN subscribers s USING (subscriber_id) JOIN plans p USING (plan_id)
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name ORDER BY total_revenue_inr DESC;

-- Q2: subscribers with no successful recharge.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s LEFT JOIN recharges r
  ON r.subscriber_id=s.subscriber_id AND LOWER(r.status)='success'
WHERE r.recharge_id IS NULL ORDER BY s.subscriber_id;

-- Q3: revenue ranks within city; break row-number ties by subscriber ID.
WITH totals AS (
  SELECT s.city,s.subscriber_id,COALESCE(SUM(r.amount_inr),0) AS total
  FROM subscribers s LEFT JOIN recharges r
    ON r.subscriber_id=s.subscriber_id AND LOWER(r.status)='success'
  GROUP BY s.city,s.subscriber_id)
SELECT city,subscriber_id,total,
 RANK() OVER(PARTITION BY city ORDER BY total DESC) AS rank_value,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) AS dense_rank_value,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) AS row_number_value
FROM totals ORDER BY city,total DESC,subscriber_id;

-- Q4: running total for TP00010 ordered by recharge date and recharge ID.
SELECT recharge_id,subscriber_id,recharge_date,amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) AS running_total_inr
FROM recharges WHERE subscriber_id='TP00010' AND LOWER(status)='success'
ORDER BY recharge_date,recharge_id;

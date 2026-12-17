# Question failures

Live API run with claude-haiku-4-5-20251001 on 2026-12-17, replayed from saved responses

## What were total food sales in units on the latest Sunday?

Result differs from the pandas reference.

Expected [[10683.0]]. Returned [['2016-05-22', 10683.0]].

```sql
SELECT day, SUM(units) AS value FROM sales WHERE age = 0 AND category = 'FOODS' GROUP BY day ORDER BY day
```

## Which store had the largest percentage growth last week versus the prior week?

Outside the supported measures

Expected [['TX_1', -0.9178611881420147]]. Returned None.

## How many days in the past four weeks did Texas outsell Wisconsin?

Outside the supported measures

Expected [[1.0]]. Returned None.
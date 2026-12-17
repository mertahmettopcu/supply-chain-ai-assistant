# Supply Chain AI Analytics Assistant

**[Live demo](https://supply-chain-ai-assistant.streamlit.app/)** · Demand Desk, a weekly demand planning assistant built on Walmart M5 data

![Demand Desk overview](docs/overview.png)

## The problem I wanted to solve

A replenishment manager starts every week with the same question. Which store and category should I check first? Repeating last week's sales is the usual shortcut, but it misses changes in demand. I wanted to see whether a forecast could cut planning errors, whether a manager could check the numbers by asking plain questions instead of writing SQL, and whether the forecast actually helps at the level where orders are decided.

## Why I built this

At Odeon I built daily sales forecasts with XGBoost that supported planning decisions. In this project I wanted to come back to forecasting from the planner's side. How does someone responsible for orders understand a forecast, question how far to trust it, and check the data behind it without waiting for an analyst?

## What I built

You ask a question in English. An LLM turns it into a small query plan by choosing a measure, a time window and filters from fixed lists. Python validates that plan and builds the SQL for DuckDB, so the model never writes or runs SQL itself. Next to this, an XGBoost model forecasts next week's sales, and Python writes a [weekly briefing](reports/weekly.md) from the actual and forecast numbers.

```mermaid
flowchart TD
    A[M5 sales] --> B[Compare forecasts]
    B --> C[Next week projection]
    C --> D[DuckDB]
    A --> D
    Q[Question] --> L[LLM query plan]
    L --> S[Validated SQL]
    S --> D
    D --> E[Answer]
    C --> R[Weekly briefing]
    A --> R
```

## Results

**XGBoost projects 82,193 units for 2016-05-23 to 2016-05-29. That is 4.3% below the latest week.** This is a historical simulation on Walmart data.

### Forecast accuracy

I ran a rolling backtest over 20 weeks. Every Sunday the model was retrained on all data up to that day and forecast the next seven days. Within the backtest, the first 8 weeks (2016-01-04 to 2016-02-28) were used only to choose a method, by weekly error, because orders are placed weekly, and the following 12 weeks (2016-02-29 to 2016-05-22) were used to score it. To be transparent about the history: an earlier version scored only four weeks at the daily level. After a review I extended the backtest, added the weekly view and the four-week average, so the last eight holdout weeks had already been looked at during that earlier analysis. The holdout is separate from model selection, but it is not a test set that was never seen during development.

| Method | Daily WAPE | Weekly WAPE | Bias |
|---|---:|---:|---:|
| Repeat last week | 11.00% | 5.17% | -0.9% |
| Four-week weekday average | 8.43% | 4.06% | -1.8% |
| **XGBoost (chosen)** | **8.24%** | 4.56% | -1.5% |

WAPE is total absolute error divided by total units sold, so lower is better. Weekly WAPE sums each forecast over the week before comparing it with sales. Bias shows whether a method forecasts too low (negative) or too high overall.

![Weekly forecast error by week](reports/error.png)

**What I take from this.** XGBoost has the lowest daily error, 25% below repeating last week, and it was the clear winner in the selection weeks. At the weekly level, where orders are actually decided, the simple four-week average did just as well and slightly better on the holdout. XGBoost beat it in only 49 of 108 store, category and week combinations. Much of the daily advantage disappears once the days of a week are added up. I kept XGBoost because that was the choice from the selection weeks, but for a real team I would start with the simpler, easier to explain method for weekly orders and use XGBoost where daily accuracy matters, such as staffing or daily deliveries. This is the kind of result you only see if you score a model at the level of the decision it supports.

**The check first signal.** Each week the app points to the store and category with the largest projected rise. Over the 12-week holdout XGBoost picked the actual largest rise 3 times and one of the top three 8 times. The four-week average did 4 and 9. Both are a useful place to start a review, not a reliable ranking. The two methods can point to different pairs, so the demo lets a planner switch between them and flags when they disagree.

**Forecast range.** The shaded range in the demo comes from forecast errors in the selection weeks only (the 10th and 90th percentile of actual divided by forecast, 0.82 to 1.18). On the holdout it contained 86% of daily sales, close to the intended 80%. Coverage is lower for Hobbies (75%) than for Foods (91%) and Household (91%), because one range is shared by all categories.

### Question answering

**Live API run with claude-haiku-4-5-20251001 on 2026-12-17, replayed from saved responses**

The assistant returned the exact expected result for **27 of 30 questions (90.0%)**. I checked every answer against an independent pandas calculation, and a result only counts if every row, key and number matches. The live run cost about USD 0.0249.

There were 3 misses, and I kept all of them in the score. Two are question types I left out of scope on purpose, percentage growth and counting days when one store outsold another. In both cases the model declined instead of inventing an answer, which is the behaviour I wanted. The third returned the right number with an extra date column. I could have loosened the check after seeing this, but I kept it strict so the score means what it says.

[Questions, SQL and expected answers](reports/queries.json) · [Misses](reports/failures.md) · [Daily backtest](reports/backtest.csv)

## What a manager would do with it

Largest projected increase: hobbies at CA_1, +304 units against last week. Review stock on hand and inbound shipments before adjusting replenishment.

## Decisions I made

I chose the model on earlier weeks and scored it only on later ones, so the holdout result is not tuned. I chose by weekly error and compared against two simple baselines, because a model has to beat simple rules at the level of the real decision to be worth its complexity. I kept all arithmetic and report text in Python, so every figure can be traced. The LLM only picks from allowed options, which keeps user text and model output away from the database. The [methods](METHODS.md) page explains the split and the scoring.

## Limitations and next steps

The [M5 sample](METHODS.md) covers 3 stores and 3 categories, with 6,552 rows across 728 days from 2014-05-26 to 2016-05-22. Sales data cannot show demand that was lost to stockouts. A real trial would need promotions, inventory levels and supplier lead times. The out of scope test has only two questions, and the prompt names both kinds of request, so it shows the refusal works for known cases, not for new kinds of request. A larger set of unseen out of scope questions is the next test I would add.

## The demo

The Streamlit app, Demand Desk, opens on an overview and has a weekly plan, the tested questions with an assistant panel, and an accuracy page. It replays the saved live run, so it makes no API calls. Live questions can be switched on later by setting `LIVE_DEMO=1` and an API key as Streamlit secrets. Each session is limited to five questions.

![Weekly plan](docs/weekly-plan.png)

![Tested questions and the assistant](docs/questions.png)

![Accuracy page](docs/accuracy.png)

## How to run

Use Python 3.11 or 3.12 in a clean environment. The default run uses the bundled data and replays the saved responses from my live run, so it needs no API key and costs nothing. It overwrites the reports and this README.

```bash
python -m pip install -r requirements.txt
python run.py
python -m streamlit run app.py
```

### Run it live

Put `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in a local `.env` file. Set `LLM_PROVIDER` if both are present.

```bash
python run.py --live
```

This sends the 30 questions to the selected provider, saves the new responses, rewrites the evaluation and prints the estimated cost. The sales data stays on your machine.

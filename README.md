# Supply Chain AI Analytics Assistant

**[Live demo](https://supply-chain-ai-assistant.streamlit.app/)** · Demand Desk, a weekly demand planning assistant built on Walmart M5 data

![Demand Desk overview](docs/overview.png)

## The problem I wanted to solve

A replenishment manager starts every week with the same question. Which store and category should I check first? Repeating last week's sales is the usual shortcut, but it misses changes in demand. I wanted to see whether a forecast could cut planning errors, and whether a manager could check the numbers by asking plain questions instead of writing SQL.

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

| Forecast | MAE in units | WAPE |
|---|---:|---:|
| Same weekday last week | 142.45 | 10.44% |
| XGBoost | 108.38 | 7.94% |

I tested both methods on a holdout from 2016-04-25 to 2016-05-22, which the model never saw while I was choosing it. MAE is the average daily error per store and category. WAPE is total absolute error divided by total units sold. Lower is better on both.

![Weekly holdout errors](reports/error.png)

### Question answering

**Live API run with claude-haiku-4-5-20251001 on 2026-12-17, replayed from saved responses**

The assistant returned the exact expected result for **27 of 30 questions (90.0%)**. I checked every answer against an independent pandas calculation, and a result only counts if every row, key and number matches. The live run cost about USD 0.0249.

There were 3 misses, and I kept all of them in the score. Two are question types I left out of scope on purpose, percentage growth and counting days when one store outsold another. In both cases the model declined instead of inventing an answer, which is the behaviour I wanted. The third returned the right number with an extra date column. I could have loosened the check after seeing this, but I kept it strict so the score means what it says.

[Questions, SQL and expected answers](reports/queries.json) · [Misses](reports/failures.md) · [Daily backtest](reports/backtest.csv)

## What a manager would do with it

Check hobbies at CA_1 first. The largest projected increase is +304 units against last week. Compare available stock and inbound shipments before changing orders.

## Decisions I made

I chose the model on earlier weeks and scored it only on later ones, so the holdout result is not tuned. I kept all arithmetic and report text in Python, so every figure can be traced. The LLM only picks from allowed options, which keeps user text and model output away from the database. The [methods](METHODS.md) page explains the split and the scoring.

## Limitations and next steps

The [M5 sample](METHODS.md) covers 3 stores and 3 categories, with 6,552 rows across 728 days from 2014-05-26 to 2016-05-22. Sales data cannot show demand that was lost to stockouts. A real trial would need promotions, inventory levels and supplier lead times.

## The demo

The Streamlit app, Demand Desk, opens on an overview and has a weekly plan, the tested questions with an assistant panel, and an accuracy page. It replays the saved live run, so it makes no API calls. Live questions can be switched on later by setting `LIVE_DEMO=1` and an API key as Streamlit secrets. Each session is limited to five questions.

![Weekly plan](docs/weekly-plan.png)

![Tested questions and the assistant](docs/questions.png)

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

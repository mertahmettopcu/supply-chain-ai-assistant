# Supply Chain AI Analytics Assistant

**[Open the showcase](https://mertahmettopcu.github.io/supply-chain-ai-assistant/)** (opens instantly) · **[Live app](https://supply-chain-ai-assistant.streamlit.app/)** (may take a minute to wake) · Demand Desk, a weekly demand planning assistant built on Walmart M5 data

![Demand Desk overview](docs/overview.png)

## The problem I wanted to solve

A replenishment manager starts every week with the same question. Which store and category should I check first? Repeating last week's sales is the usual shortcut, but it misses changes in demand. I wanted to see whether a forecast could cut planning errors, whether a manager could check the numbers by asking plain questions instead of writing SQL, and whether the forecast actually helps at the level where orders are decided.

## Why I built this

At Odeon I built daily sales forecasts with XGBoost that supported planning decisions. In this project I wanted to come back to forecasting from the planner's side. How does someone responsible for orders understand a forecast, question how far to trust it, and check the data behind it without waiting for an analyst?

## How to use it

[![Watch Maya plan one order](docs/howto.png)](docs/howto.mp4)

One order from start to finish: a planner (invented for the story) sees where to look, checks two forecasts against past sales and works out how much to order. 2 minutes, narrated in English, with captions.

## What I built

You ask a question in English. An LLM turns it into a small query plan by choosing a measure, a time window and filters from fixed lists. It can also ask for calendar dates, which Python parses and checks, or name a holiday, whose date comes from [a table](data/holidays.csv) and not from the model. Python validates that plan and builds the SQL for DuckDB. When the form cannot express a question (percentage growth, counting days that meet a condition, shares, why something changed), a stronger model, Claude Sonnet 5.6, writes one SELECT instead. It runs on an in-memory copy with files, network, Python variables and settings switched off, with a time limit and a row limit, and the answer is marked as written by the model and not tested in advance. Next to this, an XGBoost model forecasts next week's sales, and Python writes a [weekly briefing](reports/weekly.md) from the actual and forecast numbers.

```mermaid
flowchart TD
    A[M5 sales] --> B[Compare forecasts]
    B --> C[Next week projection]
    C --> D[DuckDB]
    A --> D
    Q[Question] --> L[LLM query plan]
    L --> S[Validated SQL]
    L -->|form cannot say it| W[Model-written SELECT, locked down]
    W --> D
    S --> D
    D --> E[Answer]
    C --> R[Weekly briefing]
    A --> R
```

## Results

**XGBoost projects 81,527 units for 2016-05-23 to 2016-05-29. That is 5.1% below the latest week.** This is a historical simulation on Walmart data.

### Forecast accuracy

Every Sunday the model is refitted on everything known that day and forecasts the next seven days.

**One-year test** (2014-08-18 to 2015-08-16, 52 weeks). The model's settings were chosen on the year before. The rule was written before this year was scored: XGBoost becomes the main forecast only if its weekly error is at least 10% below the four-week average's and it is closer in most store, category and week cases. The rule was applied once, with 4.03% against 5.21% and XGBoost closer in 275 of 468 cases. A review then found one calendar event whose date depends on game results (the end of the NBA finals). It was removed and the year recalculated: the table below, closer in 274 of 468.

| Method | Daily WAPE | Weekly WAPE | Bias |
|---|---:|---:|---:|
| Repeat last week | 12.32% | 6.06% | -0.0% |
| Four-week weekday average | 9.86% | 5.21% | -0.2% |
| **XGBoost (used)** | **8.09%** | **4.03%** | -0.1% |

**The latest 12 weeks** (2016-02-29 to 2016-05-22), where the two were about level on weekly totals. These and the rest of the latest 40 weeks had been looked at while the project was being built.

| Method | Daily WAPE | Weekly WAPE | Bias |
|---|---:|---:|---:|
| Repeat last week | 11.00% | 5.17% | -0.9% |
| Four-week weekday average | 8.43% | 4.06% | -1.8% |
| XGBoost | 7.43% | 4.14% | -1.2% |

Over all 40 latest weeks, weekly WAPE was 4.05% for XGBoost and 4.84% for the average.

WAPE is total absolute error divided by total units sold, so lower is better. Weekly WAPE sums each forecast over the week before comparing it with sales. Bias shows whether a method forecasts too low (negative) or too high overall.

![Weekly forecast error in the latest 20 weeks](reports/error.png)

*The latest 20 weeks.*

**How the model got here.** The first version used two years of sales and default-like settings, and in the latest 12 weeks missed by 4.56% against the average's 4.06%. The current one learns how far next week will be from the four-week average, uses all sales since January 2011, and knows the food-benefit (SNAP) days and holidays, which are published ahead. Stores are closed on 25 December, so every method, the average included, forecasts zero that day and leaves it out of the past.

**The check first signal.** Each week the app points to the store and category with the largest projected rise (the smallest fall, if all are projected to fall). Over the one-year test XGBoost picked the actual largest rise 18 of 52 times and one of the top three 38 times. The four-week average did 17 and 36. Both are a useful place to start a review, not a reliable ranking.

**Forecast range.** The shaded range in the demo comes from forecast errors in 8 weeks (2016-01-04 to 2016-02-28), separately for each category (the 10th and 90th percentile of actual divided by forecast). In the latest 12 weeks it contained 84% of daily sales against a nominal 80%: Foods 84%, Household 90%, Hobbies 79%. It is a range for single days, not for the weekly total.

### Question answering

**Live API run with claude-haiku-5-5 on 2026-12-23, replayed from saved responses**

On the 30 original questions the assistant returned the exact expected result for **30 (100.0%)**. I checked every answer against an independent pandas calculation, and a form answer only counts if every row, key and number matches. Model-written SQL may choose its own columns, so there every expected value has to appear in a short result. These questions are asked the way a visitor asks them: the form answers what it can and the model writes SQL for the rest. They shaped the project, so this is a regression check and not a measure of accuracy.

The original questions were easy to fit: they shaped the project. So I added 24 more in different wording, written by a second AI model that read the prompt and field list, and fixed them with their expected plans before the model saw them. The model answered **17 of 17** supported questions correctly and declined **6 of 7** unsupported ones. Every answer shows its time window, but a user still has to read it. Adding dates and holidays changed the prompt, so I re-ran every question; the one about March 2015 now expects a dated answer instead of a refusal. Later runs got "the week before last", a 14-day forecast, a Florida store and then month questions that name a store wrong. Each time I changed the prompt and ran again, four runs with date support, then more after months, comparisons and weekdays were added, so none of these question sets is a blind test of the final prompt. The model also sometimes invents a year, so code now refuses calendar dates when the question has none. The live run over all four question sets cost about USD 0.2104.

**Dates, holidays, months and comparisons.** 34 further questions, written by the assistant that built the features, were checked against pandas sums over hand-written days. The result was right for **34 of 34**, counting a refusal as right where no answer is possible, such as a month without a year or 2015 against 2016 totals when 2016 stops in May. Three of them expected a refusal until month ranking, comparisons and weekdays were added. Days of the week are compared on average units per day; an earlier version answered such a question with a single date. The holiday table covers US federal days, California, Texas and Wisconsin state days and common shopping and religious days inside the data. The live run over all four question sets cost about USD 0.2104.

**Questions nobody tuned for.** A second AI model, which saw neither the code nor the prompts, wrote question sets with pandas checks, run through the same path as a visitor's question before anyone read them. Each set was run once, and the fixes that followed it were measured on the next one.

| Set | Right, of 20 answerable | Wrong answer shown | Refused though answerable | Unanswerable refused |
|---|---:|---:|---:|---:|
| [First](reports/queries_free_first.json) (two checks rescored after a scorer bug) | 14 | 3 | 3 | 7 of 8 |
| [Second](reports/queries_free_second.json) | 19 | 0 | 1 | 7 of 8 |
| [Third](reports/queries_free_third.json), Haiku writing SQL | 19, then 17 on a rerun | 0, then 2 | 1 | 7, then 8 of 8 |
| Third again, Claude Sonnet 5.6 writing SQL, two trial runs (not saved in this repository) | 18, then 19 | 1, then 0 | 1 | 7 of 8 |
| [Fourth](reports/queries_free.json), Claude Sonnet 5.6 writing SQL, the current code (four checks rescored: they used another column name) | 20 | 0 | 0 | 6 of 8 |

In the fourth set, both unanswerable questions that were not refused asked for a cause. The app showed what changed and said that the data holds no reason.

All sets come from one model writing clear questions, so real visitors will do worse, and a shown answer can still be wrong; that is why the SQL is printed with it.

[Original questions](reports/queries.json) · [New questions](reports/queries_new.json) · [Date questions](reports/queries_dates.json) · [Misses](reports/failures.md) · [Daily backtest](reports/backtest.csv)

## What a manager would do with it

Largest projected increase: hobbies at CA_1, +205 units against last week. Review stock on hand and inbound shipments before adjusting replenishment.

## Decisions I made

I chose the model's settings on one year and judged it on the next, by a rule written beforehand. I used weekly error and compared against two simple baselines, because a model has to beat simple rules at the level of the real decision to be worth its complexity. I kept all arithmetic and report text in Python, so every figure can be traced. For common questions the LLM only picks from allowed options. Questions outside them get model-written SQL, which can only read three in-memory tables; it can still be wrong, so it is shown and labelled. The [methods](METHODS.md) page explains the split and the scoring.

## Limitations and next steps

The [M5 sample](METHODS.md) covers 3 stores and 3 categories, with 6,552 rows across 728 days from 2014-05-26 to 2016-05-22. The forecast also learns from earlier sales, back to January 2011. Sales data cannot show demand that was lost to stockouts. A real trial would need promotions, inventory levels and supplier lead times. All three question sets are small and written by AI or by me, not by planners, so questions from real users are the next test I would add.

## The demo

The Streamlit app, Demand Desk, has three pages, an overview, a page to plan next week and an accuracy page, with an assistant panel beside them. Every tested question, the test details and how it works are folded into the accuracy page. The tested questions replay the saved live run and make no API calls. Typed questions are switched on by setting `LIVE_DEMO=1` and an API key as Streamlit secrets. Each session is limited to five questions and the app to 200 a day. The daily counter restarts with the app, so also set a spend limit with the provider. The [showcase page](docs/index.html) is a static copy, rebuilt by `python run.py`, without typed questions.

![Plan next week](docs/weekly-plan.png)

![The assistant beside the plan page](docs/questions.png)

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

This sends all four question sets to the selected provider, saves the new responses, rewrites the evaluation and prints the estimated cost. The sales data stays on your machine.

# Data and evaluation

## Source and scope

The [M5 Forecasting Accuracy competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) provides the Walmart series. The input was downloaded from the [Nixtla archive](https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip). Only an aggregated extract is included. Consult the competition terms for reuse.

The bundled CSV contains unit sales from `sales_train_evaluation.csv` for CA_1, TX_1 and WI_1. These are the first numbered stores in each state. The script sums every SKU within its store and category for d_1214 through d_1941. It maps day numbers to rows in `calendar.csv`. The sample spans 104 complete Monday to Sunday weeks. No test file, price data or future outcome enters the forecast.

To rebuild, download the linked archive and run `python run.py --rebuild m5.zip`. The extraction checks the ZIP against the SHA-256 digest in `src/sample.py`. The regular pipeline needs no download.

## Forecast protocol

At each Sunday cutoff, train a pooled model on all available history and predict the following seven days. Advance by a week and refit. The first four forecast origins select the model with lower pooled WAPE. Lock that choice before comparing both methods on four subsequent weeks. Previous weeks become available only after they finish. Refit through the last observed Sunday for the weekly briefing.

The seasonal forecast repeats each store and category's sales from seven days earlier. XGBoost uses store, category, weekday, month, day of month, lags of 7, 14, 21, 28 and 364 days, the average of four corresponding weekdays and a trailing 28-day mean ending seven days before the target. No feature needs a sale from inside the forecast week. Early annual lags are missing. XGBoost handles them natively.

Each holdout point is one day, store and category. MAE is the average absolute error. WAPE is the sum of absolute errors divided by total observed units. The chart recomputes that ratio within each week. The metrics use unrounded predictions. Planning totals sum rounded daily projections. The report prioritizes the largest absolute unit increase. This is a review rule, not a stockout prediction.

## Question benchmark

The local demo shows saved plans and re-executes their SQL. Offline mode recognizes only the exact questions in `data/questions.txt`. The plans in `data/llm_cache/` come from a live run with Claude Haiku 4.5 on 2026-12-17, and `meta.json` records the model, date and cost. A new live run replaces them. The questions were written before that run, so the score shows how the model handled them, but it cannot show performance on very different wording.

The planner selects fields from fixed lists. Python compiles validated choices into SELECT statements. Neither user text nor raw model SQL is executed. DuckDB external access is disabled. The live model sees the question and the plan schema. It receives no expected answers. The optional free-text demo makes a billable request and is intended for local use.

The reference module computes results from pandas independently of the plans. Projection questions check retrieval from the selected forecast. Forecast accuracy is assessed separately. Expected rows and generated SQL are recorded in `reports/queries.json`. Every row, grouping key and sort position must match. Numeric tolerance is one millionth of a unit. Ranked ties use the earliest date or alphabetically first key. Weeks are anchored to the final sample date. Change means recent minus prior units.

Two tasks need extensions. Percentage growth requires a denominator and a zero policy. Counting days one store outsold another needs a daily comparison before aggregation. The reference calculates both. The planner should decline these requests. Both count as misses.

## Provider and verification notes

Estimated cost uses reported input and output tokens at standard USD rates per million. The configured rates are 0.75 and 4.50 for [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and 1 and 5 for [Claude Haiku 4.5](https://platform.claude.com/docs/en/models/haiku-4-5/overview). Check current pricing before use. Discounts, taxes and unreported usage are excluded.

Use `python -m unittest` after the pipeline. Tests exercise both API shapes with simulated responses. No API credentials are needed. Run the pipeline after each weekly refresh to regenerate the Markdown briefing. The supplied historical snapshot is fixed. Extending the sample requires updating its date and size checks.

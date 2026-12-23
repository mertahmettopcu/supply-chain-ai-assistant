# Data and evaluation

## Source and scope

The [M5 Forecasting Accuracy competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) provides the Walmart series. The input was downloaded from the [Nixtla archive](https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip). Only an aggregated extract is included. Consult the competition terms for reuse.

The bundled CSV contains unit sales from `sales_train_evaluation.csv` for CA_1, TX_1 and WI_1. These are the first numbered stores in each state. The script sums every SKU within its store and category for d_1214 through d_1941. It maps day numbers to rows in `calendar.csv`. The sample spans 104 complete Monday to Sunday weeks. No test file, price data or future outcome enters the forecast.

To rebuild, download the linked archive and run `python run.py --rebuild m5.zip`. The extraction checks the ZIP against the SHA-256 digest in `src/sample.py`. The regular pipeline needs no download.

## Forecast protocol

At each of 20 Sunday cutoffs, train a pooled model on all available history and predict the following seven days. Advance by a week and refit. The first eight origins choose the method with the lowest pooled weekly WAPE, because replenishment decisions are weekly. The remaining twelve origins score that choice. An earlier version of this project evaluated four origins at the daily level only. The design was extended after that exploratory analysis, so the last eight holdout weeks had been seen before. The holdout is separate from model selection but not untouched by development. Previous weeks become available only after they finish. Refit through the last observed Sunday for the weekly briefing.

Three methods are compared. Repeat last week uses each store and category's sales from seven days earlier. The four-week weekday average takes the mean of the same weekday over the previous four weeks. XGBoost uses store, category, weekday, month, day of month, lags of 7, 14, 21, 28 and 364 days, the four-week weekday average and a trailing 28-day mean ending seven days before the target. No feature needs a sale from inside the forecast week. Early annual lags are missing. XGBoost handles them natively.

Each holdout point is one day, store and category. Daily WAPE is the sum of absolute errors divided by total observed units. Weekly WAPE first sums each forecast and each actual over the seven days of an origin, per store and category. Bias is total forecast minus total actual, divided by total actual. MAE is reported in metrics.json. The metrics use unrounded predictions. Planning totals sum rounded daily projections.

The nominal 80% forecast range uses only the selection origins. For each category it takes the 10th and 90th percentiles of actual divided by forecast and applies them to each daily forecast. Coverage on the holdout is reported by category and overall. The same is computed for the four-week average, which the demo offers as an alternative planning method. An earlier version shared one range across categories and covered Hobbies less well. That was seen on the holdout before this change.

After the holdout showed the four-week average doing as well at the weekly level, the 20 origins just before the backtest were scored once, as a check on a second period. No version of the project had scored them, although later models trained on those days. XGBoost was clearly better there, so it remains the default. Before scoring these weeks the plan had been to make the four-week average the default; the result changed that decision.

The check first signal is the store and category with the largest projected rise in units over last week. For each holdout origin the report records the rank of that pick among actual rises and whether its sales rose. This is a review rule, not a stockout prediction.

## Question benchmark

The local demo shows saved plans and re-executes their SQL. Offline mode recognizes only the exact questions in `data/questions.txt` and `data/questions_new.json`. The plans in `data/llm_cache/` come from a live run with Claude Haiku 5.5 on 2026-12-23, and `meta.json` records the model, date and cost. A new live run replaces them. The 30 questions in `data/questions.txt` were written before the first live run. The 24 in `data/questions_new.json` were added later and fixed, with their expected plans, before Haiku 5.5 saw them. A new question passes if the model's plan returns the same rows as the expected plan, or declines when a decline is expected.

The planner selects fields from fixed lists. Python compiles validated choices into SELECT statements. Neither user text nor raw model SQL is executed. DuckDB external access is disabled. The live model sees the question and the plan schema. It receives no expected answers. The optional free-text demo makes a billable request per question, limited per session and per day.

The reference module computes results from pandas independently of the plans. Projection questions check retrieval from the selected forecast. Forecast accuracy is assessed separately. Expected rows and generated SQL are recorded in `reports/queries.json`. Every row, grouping key and sort position must match. Numeric tolerance is one millionth of a unit. Ranked ties use the earliest date or alphabetically first key. Weeks are anchored to the final sample date. Change means recent minus prior units.

Two tasks need extensions. Percentage growth requires a denominator and a zero policy. Counting days one store outsold another needs a daily comparison before aggregation. The reference calculates both. The planner should decline these requests. Both count as misses on the original set.

## Provider and verification notes

Estimated cost uses reported input and output tokens at standard USD rates per million. The configured rates are 0.75 and 4.50 for [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and 0.10 and 0.50 for [Claude Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview). Only the Claude path has been run with its current model. Check current pricing before use. Discounts, taxes and unreported usage are excluded.

Use `python -m unittest` after the pipeline. Tests exercise both API shapes with simulated responses. No API credentials are needed. Run the pipeline after each weekly refresh to regenerate the Markdown briefing. The supplied historical snapshot is fixed. Extending the sample requires updating its date and size checks.

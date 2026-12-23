import numpy as np
import pandas as pd
from xgboost import XGBRegressor

KEYS = ["store", "category"]
MODELS = ["Seasonal", "WeekdayAvg", "XGBoost"]
LABELS = {"Seasonal": "Repeat last week", "WeekdayAvg": "Four-week weekday average",
          "XGBoost": "XGBoost"}
ORIGINS = 20     # weekly forecast origins in the backtest
SELECTION = 8    # the first origins choose the model, the rest are the holdout
# Forecast used for planning and for "next week" answers. It is the simple method:
# it matched XGBoost at the weekly level on the holdout. That choice was made after
# seeing the holdout, so the backtest's own pick ("chosen") is reported separately.
PLANNING = "WeekdayAvg"


def predict(history):
    """Fit through Sunday. All target features use data at least a week old."""
    end = history.day.max()
    future = pd.MultiIndex.from_product(
        [pd.date_range(end + pd.Timedelta(days=1), periods=7),
         sorted(history.store.unique()), sorted(history.category.unique())],
        names=["day", *KEYS]).to_frame(index=False)
    df = pd.concat([history, future], ignore_index=True)
    x = pd.get_dummies(df[KEYS], dtype=int)
    x["weekday"] = df.day.dt.day_of_week
    x["month"] = df.day.dt.month
    x["month_day"] = df.day.dt.day
    group = df.groupby(KEYS).units
    for lag in [7, 14, 21, 28, 364]:
        x[f"lag{lag}"] = group.shift(lag)
    x["weekday_mean"] = x[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    x["mean28"] = group.transform(lambda s: s.shift(7).rolling(28).mean())
    train = (df.day <= end) & x.mean28.notna()
    model = XGBRegressor(n_estimators=120, learning_rate=.055, max_depth=4,
                         random_state=42, n_jobs=1, tree_method="hist")
    model.fit(x.loc[train], df.units[train])
    ahead = df.day > end
    future["Seasonal"] = x.loc[ahead, "lag7"].to_numpy()
    future["WeekdayAvg"] = x.loc[ahead, "weekday_mean"].to_numpy()
    future["XGBoost"] = model.predict(x.loc[ahead]).clip(min=0).astype(float)
    return future


def weekly(frame):
    return frame.groupby(["origin", *KEYS])[["units", *MODELS]].sum()


def score(frame):
    """Daily and weekly error, and bias, for each method."""
    week = weekly(frame)
    result = {}
    for name in MODELS:
        errors = (frame[name] - frame.units).abs()
        werrors = (week[name] - week.units).abs()
        result[name] = {"MAE": float(errors.mean()),
                        "WAPE": float(errors.sum() / frame.units.sum()),
                        "weekly_MAE": float(werrors.mean()),
                        "weekly_WAPE": float(werrors.sum() / week.units.sum()),
                        "bias": float((frame[name] - frame.units).sum() / frame.units.sum())}
    return result


def check_first(audit, df, chosen):
    """How often the largest projected rise matched what actually happened."""
    rows = []
    for origin, group in audit.groupby("origin"):
        last = df[(df.day > origin - pd.Timedelta(days=7)) & (df.day <= origin)]
        last = last.groupby(KEYS).units.sum()
        week = group.groupby(KEYS)[[chosen, "units"]].sum()
        projected, actual = week[chosen] - last, week.units - last
        pick = projected.idxmax()
        rows.append(dict(start=str((origin + pd.Timedelta(days=1)).date()),
                         pick="|".join(pick), best="|".join(actual.idxmax()),
                         rank=int(actual.rank(ascending=False, method="min")[pick]),
                         rose=bool(actual[pick] > 0)))
    return dict(weeks=len(rows), hits=sum(r["rank"] == 1 for r in rows),
                top3=sum(r["rank"] <= 3 for r in rows), rose=sum(r["rose"] for r in rows),
                rows=rows)


def backtest(df, offsets):
    """Forecast the week after each cutoff; offsets count weeks back from the last day."""
    folds = []
    for offset in offsets:
        end = df.day.max() - pd.Timedelta(weeks=offset)
        pred = predict(df[df.day <= end])
        pred["origin"] = end
        folds.append(pred.merge(df, on=["day", *KEYS], validate="one_to_one"))
    return pd.concat(folds, ignore_index=True)


def earlier_weeks(df):
    """The 20 weeks just before the backtest, which no version of this project had scored."""
    audit = backtest(df, range(2 * ORIGINS, ORIGINS, -1))
    week = weekly(audit)
    error = {m: (week.units - week[m]).abs() for m in MODELS}
    return dict(weeks=ORIGINS, first=str(audit.day.min().date()), last=str(audit.day.max().date()),
                scores=score(audit), series_weeks=len(week),
                xgb_wins=int((error["XGBoost"] < error["WeekdayAvg"]).sum()))


def run(df):
    audit = backtest(df, range(ORIGINS, 0, -1))
    assert len(audit) == ORIGINS * 7 * 9
    # Choose on weekly error over the first origins, because orders are weekly.
    # The choice is locked before the remaining origins are scored.
    split = sorted(audit.origin.unique())[SELECTION]
    selection = audit[audit.origin < split]
    holdout = audit[audit.origin >= split]
    validation = score(selection)
    chosen = min(MODELS, key=lambda name: validation[name]["weekly_WAPE"])
    metrics = score(holdout)

    # A nominal 80% range for daily forecasts, per category, from selection errors only.
    def interval(name):
        by_category, inside = {}, []
        for category, part in selection.groupby("category"):
            ratio = part.units / part[name].clip(lower=1)
            low, high = (float(q) for q in np.quantile(ratio, [.1, .9]))
            test = holdout[holdout.category == category]
            hit = test.units.between(test[name] * low, test[name] * high)
            by_category[category] = dict(low=low, high=high, coverage=float(hit.mean()))
            inside.append(hit)
        return dict(coverage=float(pd.concat(inside).mean()), by_category=by_category)
    planners = [PLANNING, "XGBoost"]

    week = weekly(holdout)
    wins = {name: int(((week[chosen] - week.units).abs() < (week[name] - week.units).abs()).sum())
            for name in MODELS if name != chosen}
    series = []
    for (store, cat), group in holdout.groupby(KEYS):
        s = score(group)
        series.append(dict(store=store, category=cat,
                           **{name: {"daily": s[name]["WAPE"], "weekly": s[name]["weekly_WAPE"]}
                              for name in MODELS}))

    future = predict(df)
    future["units"] = future[PLANNING].round().astype(int)
    return audit, future, dict(
        validation=validation, holdout=metrics, chosen=chosen, planning=PLANNING, labels=LABELS,
        earlier=earlier_weeks(df),
        origins=ORIGINS, selection_weeks=SELECTION, holdout_weeks=ORIGINS - SELECTION,
        selection_first=str(selection.day.min().date()), selection_last=str(selection.day.max().date()),
        first=str(holdout.day.min().date()), last=str(holdout.day.max().date()),
        planners=planners, intervals={m: interval(m) for m in planners},
        interval=interval(PLANNING), weekly_wins=wins, series_weeks=len(week), series=series,
        check_first=check_first(holdout, df, PLANNING),
        check_first_by={m: check_first(holdout, df, m) for m in planners})

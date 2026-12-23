import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .sample import ROOT

KEYS = ["store", "category"]
MODELS = ["Seasonal", "WeekdayAvg", "XGBoost"]
LABELS = {"Seasonal": "Repeat last week", "WeekdayAvg": "Four-week weekday average",
          "XGBoost": "XGBoost"}
ORIGINS = 20     # weekly forecast origins in the backtest
SELECTION = 8    # the first origins set the forecast range, the rest score it
YEAR = 52        # the year before the latest 40 weeks: scored once, after the settings were fixed
SNAP = {"CA_1": "snap_CA", "TX_1": "snap_TX", "WI_1": "snap_WI"}
CALENDAR = pd.read_csv(ROOT / "data/calendar.csv", parse_dates=["date"]).set_index("date")
# the day the NBA finals end depends on the games, so a forecast could not have known it
EVENTS = CALENDAR.event_name_1.fillna("none").replace("NBAFinalsEnd", "none")


def predict(history):
    """Fit through Sunday. Sales features are at least a week old; the calendar (food-benefit days and
    holidays) is published ahead. Stores are closed on 25 December, so that day is left out of the past
    and forecast as zero by every method."""
    history = history.sort_values(["day", *KEYS])
    end = history.day.max()
    future = pd.MultiIndex.from_product(
        [pd.date_range(end + pd.Timedelta(days=1), periods=7),
         sorted(history.store.unique()), sorted(history.category.unique())],
        names=["day", *KEYS]).to_frame(index=False)
    df = pd.concat([history, future], ignore_index=True)
    day = df.day
    closed = (day.dt.month == 12) & (day.dt.day == 25)
    x = pd.get_dummies(df[KEYS], dtype=int)
    x["weekday"], x["month"], x["month_day"] = day.dt.day_of_week, day.dt.month, day.dt.day
    group = df.units.where(~closed).groupby([df.store, df.category])
    for lag in [7, 14, 21, 28, 364]:
        x[f"lag{lag}"] = group.shift(lag)
    x["weekday_mean"] = x[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    x["mean28"] = group.transform(lambda s: s.shift(7).rolling(28, min_periods=23).mean())
    days = CALENDAR.reindex(day)
    stores = [df.store == store for store in SNAP]
    x["snap"] = np.select(stores, [days[column].to_numpy() for column in SNAP.values()])
    snap = x.snap.groupby([df.store, df.category])
    x["snap_recent"] = pd.concat([snap.shift(k) for k in (7, 14, 21, 28)], axis=1).mean(axis=1)
    x["event"] = pd.Categorical(EVENTS.reindex(day), categories=sorted(EVENTS.unique())).codes
    holidays = EVENTS[EVENTS != "none"].index
    for ahead_by in (1, 2, 3):
        x[f"event_in{ahead_by}"] = (day + pd.Timedelta(days=ahead_by)).isin(holidays).astype(int)
    x["event_yesterday"] = (day - pd.Timedelta(days=1)).isin(holidays).astype(int)
    x["xmas"] = closed.astype(int)
    x["year_day"] = day.dt.dayofyear

    # The model learns the ratio to the four-week average, so sales features are divided by it too.
    base = x.weekday_mean.clip(lower=1)
    features = x.copy()
    for column in [c for c in x.columns if c.startswith(("lag", "weekday_mean", "mean"))]:
        features[column] = x[column] / base
    train = (day <= end) & x.mean28.notna() & ~closed
    model = XGBRegressor(n_estimators=300, learning_rate=.03, max_depth=3, objective="reg:absoluteerror",
                         random_state=42, n_jobs=1, tree_method="hist")
    model.fit(features[train], (df.units / base)[train], sample_weight=base[train])
    ahead = day > end
    shut = closed[ahead].to_numpy()
    future["Seasonal"] = np.where(shut, 0, x.lag7.fillna(x.lag14)[ahead])
    future["WeekdayAvg"] = np.where(shut, 0, x.weekday_mean[ahead])
    future["XGBoost"] = np.where(shut, 0, (model.predict(features[ahead]) * base[ahead]).clip(lower=0))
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


def per_series(audit):
    rows = []
    for (store, cat), group in audit.groupby(KEYS):
        s = score(group)
        rows.append(dict(store=store, category=cat,
                         **{name: {"daily": s[name]["WAPE"], "weekly": s[name]["weekly_WAPE"]} for name in MODELS}))
    return rows


def period(audit):
    week = weekly(audit)
    error = {m: (week.units - week[m]).abs() for m in MODELS}
    return dict(weeks=audit.origin.nunique(), first=str(audit.day.min().date()), last=str(audit.day.max().date()),
                scores=score(audit), series_weeks=len(week),
                xgb_wins=int((error["XGBoost"] < error["WeekdayAvg"]).sum()))


def week_by_week(audit, name):
    rows = []
    for origin, group in audit.groupby("origin"):
        week = group.groupby(KEYS)[["units", *MODELS]].sum()
        row = dict(start=str((origin + pd.Timedelta(days=1)).date()), period=name)
        for m in MODELS:
            row[m] = float((week.units - week[m]).abs().sum() / week.units.sum())
        rows.append(row)
    return rows


def run(history):
    year = backtest(history, range(2 * ORIGINS + YEAR, 2 * ORIGINS, -1))
    earlier = backtest(history, range(2 * ORIGINS, ORIGINS, -1))
    audit = backtest(history, range(ORIGINS, 0, -1))
    assert len(audit) == ORIGINS * 7 * 9
    split = sorted(audit.origin.unique())[SELECTION]
    selection = audit[audit.origin < split]
    holdout = audit[audit.origin >= split]
    validation = score(selection)
    metrics = score(holdout)
    # Rule written before the year was scored: XGBoost is the main forecast only if its weekly error
    # there is at least 10% below the four-week average's and it is closer in most store-category weeks.
    long = period(year)
    wins = long["xgb_wins"] > long["series_weeks"] / 2
    better = long["scores"]["XGBoost"]["weekly_WAPE"] <= .9 * long["scores"]["WeekdayAvg"]["weekly_WAPE"]
    chosen = "XGBoost" if wins and better else "WeekdayAvg"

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
    planners = [chosen] + [m for m in ("XGBoost", "WeekdayAvg") if m != chosen]

    week = weekly(holdout)
    wins = {name: int(((week[chosen] - week.units).abs() < (week[name] - week.units).abs()).sum())
            for name in MODELS if name != chosen}

    future = predict(history)
    future["units"] = future[chosen].round().astype(int)
    return audit, year, future, dict(
        validation=validation, holdout=metrics, chosen=chosen, labels=LABELS,
        year=long, earlier=period(earlier), recent=period(pd.concat([earlier, audit])),
        weekly_error=week_by_week(year, "year") + week_by_week(pd.concat([earlier, audit]), "recent"),
        origins=ORIGINS, selection_weeks=SELECTION, holdout_weeks=ORIGINS - SELECTION,
        selection_first=str(selection.day.min().date()), selection_last=str(selection.day.max().date()),
        first=str(holdout.day.min().date()), last=str(holdout.day.max().date()),
        planners=planners, intervals={m: interval(m) for m in planners},
        interval=interval(chosen), weekly_wins=wins, series_weeks=len(week), series=per_series(year),
        check_first=check_first(year, history, chosen),
        check_first_by={m: check_first(year, history, m) for m in planners})

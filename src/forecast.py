import pandas as pd
from xgboost import XGBRegressor

KEYS = ["store", "category"]
MODELS = ["Seasonal", "XGBoost"]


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
    future["Seasonal"] = x.loc[df.day > end, "lag7"].to_numpy()
    future["XGBoost"] = model.predict(x.loc[df.day > end]).clip(min=0).astype(float)
    return future


def score(frame):
    result = {}
    for name in MODELS:
        errors = (frame[name] - frame.units).abs()
        result[name] = {"MAE": float(errors.mean()), "WAPE": float(errors.sum()/frame.units.sum())}
    return result


def run(df):
    folds = []
    for offset in range(8, 0, -1):
        end = df.day.max() - pd.Timedelta(weeks=offset)
        pred = predict(df[df.day <= end])
        pred["origin"] = end
        folds.append(pred.merge(df, on=["day", *KEYS], validate="one_to_one"))
    audit = pd.concat(folds, ignore_index=True)
    assert len(audit) == 8 * 7 * 9
    # Lock the winner on the first four origins. Reserve the last four for reporting.
    split = audit.origin.unique()[4]
    validation = score(audit[audit.origin < split])
    chosen = min(MODELS, key=lambda name: validation[name]["WAPE"])
    holdout = audit[audit.origin >= split]
    metrics = score(holdout)
    future = predict(df)
    future["units"] = future[chosen].round().astype(int)
    return audit, future, dict(validation=validation, holdout=metrics, chosen=chosen,
                               first=str(holdout.day.min().date()), last=str(holdout.day.max().date()))

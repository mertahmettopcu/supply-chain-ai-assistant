"""Independent pandas answers. No query plan or DuckDB dependencies."""
import pandas as pd


def answers(df, forecast):
    def total(x, by):
        return x.groupby(by).units.sum()

    def pick(x, store=None, cat=None):
        if store:
            x = x[x.store == store + "_1"]
        if cat:
            x = x[x.category == cat]
        return x

    def rows(s):
        return [[*(k if isinstance(k, tuple) else (k,)), float(v)] for k, v in s.items()]

    def rank(s, n=1, low=False):
        return rows(s.sort_index().sort_values(ascending=low, kind="stable").head(n))

    def one(v):
        return [[float(v)]]

    final = df.day.max()
    week = df[df.day > final - pd.Timedelta(days=7)]
    prior = df[df.day.between(final - pd.Timedelta(days=13), final - pd.Timedelta(days=7))]
    month = df[df.day > final - pd.Timedelta(days=28)]
    pivot = month.groupby(["day", "store"]).units.sum().unstack()
    delta = total(week, "store") - total(prior, "store")
    result = [
        one(week.units.sum()), rows(total(week, "store")), rows(total(week, "category")),
        rank(total(pick(week, cat="FOODS"), "store")),
        rank(total(pick(month, cat="HOBBIES"), "store"), low=True),
        one(pick(week, "TX", "HOUSEHOLD").units.sum()),
        rows(total(pick(prior, "CA"), "category")), one(pick(month, "WI").units.sum()),
        one(pick(df[df.day == final], cat="FOODS").units.sum()),
        rows(total(pick(week, cat="HOUSEHOLD"), "day")), rank(total(week, "day")),
        rank(total(pick(month, "CA", "FOODS"), "day"), low=True),
        rank(total(pick(month, cat="HOBBIES"), "day"), 3),
        one(df.units.sum()), rows(total(df, ["store", "category"])),
        one(total(week, "day").mean()),
        rows(pick(month, cat="FOODS").groupby("store").units.mean()),
        one(prior.units.sum()), one(week.units.sum() - prior.units.sum()), rows(delta),
        rank(total(week, "category") - total(prior, "category")),
        one(pick(week, "TX", "FOODS").units.sum() - pick(prior, "TX", "FOODS").units.sum()),
        rank(total(forecast, "store")), rows(total(forecast, "category")),
        one(pick(forecast, "WI", "HOUSEHOLD").units.sum()), one(forecast.units.sum()),
        one(df[df.day == df.day.min()].units.sum()),
        rank(df.groupby(["store", "day"]).units.sum().groupby("store").mean()),
        rank(delta / total(prior, "store") * 100),
        one((pivot.TX_1 > pivot.WI_1).sum())
    ]
    return [[[v.date().isoformat() if isinstance(v, pd.Timestamp) else v for v in row]
             for row in table] for table in result]

"""Data for the Streamlit demo and the optional live question hook.

The interface lives in ui/index.html. This module prepares everything it shows
from the saved reports, and runs a live question only when live mode is on.
"""
import json
import os
import math

import pandas as pd

from .forecast import KEYS, MODELS
from .query import FIELDS, compile_sql, connect
from .sample import ROOT, load

REPORTS = ROOT / "reports"

# Live questions stay off in the public demo. To switch them on later, set
# LIVE_DEMO=1 and an API key in the environment or in Streamlit secrets.
MAX_LIVE_PER_SESSION = 5


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return value


def _rows(frame):
    return [[_clean(v) for v in row] for row in frame.itertuples(index=False)]


def _secret(name):
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def live_enabled():
    flag = str(_secret("LIVE_DEMO") or "").lower() in ("1", "true", "yes")
    has_key = bool(_secret("ANTHROPIC_API_KEY") or _secret("OPENAI_API_KEY"))
    return flag and has_key


def payload():
    df = load()
    future = pd.read_csv(REPORTS / "forecast.csv", parse_dates=["day"])
    audit = pd.read_csv(REPORTS / "backtest.csv", parse_dates=["day", "origin"])
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf8"))
    records = json.loads((REPORTS / "queries.json").read_text(encoding="utf8"))
    meta_path = ROOT / "data/llm_cache/meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None

    questions = []
    with connect(df, future) as db:
        for r in records:
            item = dict(question=r["question"], plan=r["plan"], sql=r["sql"],
                        expected=r["expected"], correct=r["correct"], error=r["error"],
                        columns=[], rows=[])
            if r["sql"]:
                result = db.execute(r["sql"]).df()
                item.update(columns=list(result.columns), rows=_rows(result))
            questions.append(item)

    last = df.day.max()
    recent = df[df.day > last - pd.Timedelta(days=7)]
    prior = df[df.day.between(last - pd.Timedelta(days=13), last - pd.Timedelta(days=7))]

    series = []
    weeks = df.assign(week=df.day + pd.to_timedelta(6 - df.day.dt.weekday, unit="D"))
    window = df[df.day > last - pd.Timedelta(days=56)]
    for (store, cat), group in df.groupby(KEYS):
        weekly = weeks[(weeks.store == store) & (weeks.category == cat)].groupby("week").units.sum()
        daily = window[(window.store == store) & (window.category == cat)].sort_values("day")
        fut = future[(future.store == store) & (future.category == cat)].sort_values("day")
        series.append(dict(
            store=store, category=cat,
            weekly=[int(v) for v in weekly.values],
            daily=[[d.date().isoformat(), int(u)] for d, u in zip(daily.day, daily.units)],
            forecast=[[d.date().isoformat(), int(u), round(float(s)), round(float(a))]
                      for d, u, s, a in zip(fut.day, fut.units, fut.Seasonal, fut.WeekdayAvg)],
            last=int(recent[(recent.store == store) & (recent.category == cat)].units.sum()),
            prior=int(prior[(prior.store == store) & (prior.category == cat)].units.sum()),
            next=int(fut.units.sum()), next_avg=int(round(fut.WeekdayAvg.sum()))))

    weekly_err = []
    for origin, group in audit.groupby("origin"):
        week = group.groupby(KEYS)[["units", *MODELS]].sum()
        row = dict(start=(origin + pd.Timedelta(days=1)).date().isoformat(), units=int(group.units.sum()))
        for name in MODELS:
            row[name] = float((week.units - week[name]).abs().sum() / week.units.sum())
        weekly_err.append(row)

    week_ends = sorted(weeks.week.unique())
    return dict(
        metrics=metrics, meta=meta, questions=questions, series=series,
        weekly_error=weekly_err, fields=FIELDS,
        week_ends=[pd.Timestamp(w).date().isoformat() for w in week_ends],
        scope=dict(rows=len(df), days=int(df.day.nunique()), start=df.day.min().date().isoformat(),
                   end=last.date().isoformat(), stores=sorted(df.store.unique()),
                   categories=sorted(df.category.unique()),
                   next_start=future.day.min().date().isoformat(),
                   next_end=future.day.max().date().isoformat()),
        totals=dict(last=int(recent.units.sum()), prior=int(prior.units.sum()),
                    next=int(future.units.sum()), next_avg=int(round(future.WeekdayAvg.sum()))))


def answer_live(question, planner_factory=None):
    """Plan, compile and run one free-text question. Returns a JSON-safe dict."""
    if not live_enabled() and planner_factory is None:
        return dict(question=question, error="Live questions are switched off in this demo.")
    question = (question or "").strip()[:400]
    if not question:
        return dict(question=question, error="Type a question first.")
    from .agent import Planner
    try:
        planner = (planner_factory or (lambda: Planner(True)))()
        plan = planner.plan(question)
        sql = compile_sql(plan)
        df = load()
        future = pd.read_csv(REPORTS / "forecast.csv", parse_dates=["day"])
        with connect(df, future) as db:
            result = db.execute(sql).df()
        return dict(question=question, plan=plan, sql=sql, columns=list(result.columns),
                    rows=_rows(result), usd=planner.usd, model=getattr(planner, "model", None))
    except ValueError as exc:
        return dict(question=question, error=str(exc), plan=locals().get("plan"))
    except Exception as exc:  # network or provider errors
        return dict(question=question, error=f"The model could not be reached: {type(exc).__name__}")

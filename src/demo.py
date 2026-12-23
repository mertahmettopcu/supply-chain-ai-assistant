"""Data for the Streamlit demo and the optional live question hook.

The interface lives in ui/index.html. This module prepares everything it shows
from the saved reports, and runs a live question only when live mode is on.
"""
import json
import os
import math
import re
import threading
from datetime import date

import pandas as pd

from .dates import HOLIDAYS, note
from .forecast import KEYS, MODELS
from .query import FIELDS, connect
from .resolve import resolve
from .sample import ROOT, load

REPORTS = ROOT / "reports"
REPO_URL = "https://github.com/mertahmettopcu/supply-chain-ai-assistant"
APP_URL = "https://supply-chain-ai-assistant.streamlit.app/"

# Live questions stay off in the public demo. To switch them on later, set
# LIVE_DEMO=1 and an API key in the environment or in Streamlit secrets.
MAX_LIVE_PER_SESSION = 5
# Shared by all visitors. The counter lives in memory and restarts with the app,
# so also set a monthly spend limit in the provider console.
MAX_LIVE_PER_DAY = 200
MAX_QUESTION_CHARS = 400

# If a question names a date and the model's plan ignores it, the answer would silently be
# for another period. This pattern is the check on the model's plan.
# "may" is also a verb: it counts only next to a preposition, a day number, "sales" or "units".
DATE_WORDS = re.compile(
    r"\b(?:19|20)\d\d\b(?!\s+(?:units|items))|\b\d{1,2}/\d{1,2}\b|\b\d{1,2}[-.]\d{1,2}[-.]\d{2,4}\b"
    r"|\b(?:january|february|march|april|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b"
    r"|\b(?:in|for|of|during|since|on|from|until)\s+may\b|\bmay\s+(?:\d|sales\b|units\b)|\d(?:st|nd|rd|th)?\s+may\b", re.IGNORECASE)
DATE_MISSED = ("I couldn't match the date in your question, so I won't answer for a different "
               "period. Try it like this: units sold in March 2015.")


def clean_question(question):
    """The exact text that is checked, counted and sent to the model."""
    return str(question or "").strip()[:MAX_QUESTION_CHARS]


def names_a_date(question):
    text = (question or "").lower()
    return bool(DATE_WORDS.search(text)) or any(re.search(rf"\b{re.escape(name.lower())}\b", text) for name in HOLIDAYS)


class DailyCap:
    def __init__(self, limit):
        self.limit, self.day, self.used = limit, None, 0
        self.lock = threading.Lock()

    def take(self):
        """Reserve one live call for today. Failed calls count too."""
        with self.lock:
            if self.day != date.today():
                self.day, self.used = date.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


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
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf8"))
    records = json.loads((REPORTS / "queries.json").read_text(encoding="utf8"))
    meta_path = ROOT / "data/llm_cache/meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None

    questions = []
    with connect(df, future) as db:
        for r in records:
            item = dict(question=r["question"], plan=r["plan"], sql=r["sql"], mode=r.get("mode", "form"), note=r.get("note", ""),
                        expected=r["expected"], correct=r["correct"], error=r["error"],
                        columns=[], rows=[])
            if r["sql"]:
                result = db.execute(r["sql"]).df()
                item.update(columns=list(result.columns), rows=_rows(result))
            questions.append(item)

    dated = json.loads((REPORTS / "queries_dates.json").read_text(encoding="utf8"))
    with connect(df, future) as db:
        for item in dated:
            item.update(columns=[], rows=[])
            item.pop("written", None)
            if item["sql"]:
                result = db.execute(item["sql"]).df()
                item.update(columns=list(result.columns), rows=_rows(result))
                if item.get("mode") != "sql":  # the writer states its own reading
                    item["note"] = note(item["plan"], _rows(result))

    suggested = json.loads((REPORTS / "queries_plan.json").read_text(encoding="utf8"))
    with connect(df, future) as db:
        for item in suggested:
            item.update(columns=[], rows=[])
            item.pop("written", None)
            item.pop("left_out", None)
            if item["sql"]:
                result = db.execute(item["sql"]).df()
                item.update(columns=list(result.columns), rows=_rows(result))
                if item.get("mode") != "sql":
                    item["note"] = note(item["plan"], _rows(result))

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
            forecast=[[d.date().isoformat(), round(float(x)), round(float(s)), round(float(a))]
                      for d, x, s, a in zip(fut.day, fut.XGBoost, fut.Seasonal, fut.WeekdayAvg)],
            last=int(recent[(recent.store == store) & (recent.category == cat)].units.sum()),
            prior=int(prior[(prior.store == store) & (prior.category == cat)].units.sum()),
            next=int(fut.XGBoost.round().sum()), next_avg=int(fut.WeekdayAvg.round().sum())))

    week_ends = sorted(weeks.week.unique())
    new = json.loads((REPORTS / "queries_new.json").read_text(encoding="utf8"))
    return dict(
        metrics=metrics, meta=meta, questions=questions, date_questions=dated, plan_questions=suggested, series=series, new_questions=new,
        weekly_error=metrics["weekly_error"], fields=FIELDS,
        week_ends=[pd.Timestamp(w).date().isoformat() for w in week_ends],
        scope=dict(rows=len(df), days=int(df.day.nunique()), start=df.day.min().date().isoformat(),
                   end=last.date().isoformat(), stores=sorted(df.store.unique()),
                   categories=sorted(df.category.unique()),
                   next_start=future.day.min().date().isoformat(),
                   next_end=future.day.max().date().isoformat()),
        totals=dict(last=int(recent.units.sum()), prior=int(prior.units.sum()),
                    next=int(future.XGBoost.round().sum()), next_avg=int(future.WeekdayAvg.round().sum())))


def answer_live(question, planner_factory=None):
    """Answer one free-text question (see resolve.py). Returns a JSON-safe dict."""
    if not live_enabled() and planner_factory is None:
        return dict(question=question, error="Live questions are switched off in this demo.")
    question = clean_question(question)
    if not question:
        return dict(question=question, error="Type a question first.")
    from .agent import Planner

    def visitor_planner():
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
            if _secret(name):
                os.environ.setdefault(name, str(_secret(name)))
        # A visitor is waiting, so give up sooner than the batch evaluation does.
        return Planner(True, attempts=1, timeout=20)  # one reserved slot is at most three billed requests
    try:
        planner = (planner_factory or visitor_planner)()
        df = load()
        future = pd.read_csv(REPORTS / "forecast.csv", parse_dates=["day"])
        with connect(df, future) as db:
            result = resolve(question, planner, db)
    except Exception as exc:  # show only the type: provider errors can quote request headers
        return dict(question=question, error=f"The model could not be reached: {type(exc).__name__}")
    result.pop("written", None)
    result.pop("left_out", None)
    return dict(result, usd=planner.usd, model=getattr(planner, "writer" if result["mode"] == "sql" else "model", None))

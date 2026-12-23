"""Answer one question: the fixed form first, model-written SQL for what the form cannot say."""
import math
import re
import threading
from datetime import timedelta

import duckdb

from .dates import COVERS, HOLIDAYS, LAST, Refuse, check_question, note
from .query import compile_sql

MAX_ROWS = 100
MAX_CELL = 200
# The data does not have these, so the visitor is told in our words, never the model's.
MISSING = {
    "product": "The data only has totals for each store and category, not single products.",
    "price": "The data has units sold only, with no prices, costs or money.",
    "stock": "The data has units sold only. It does not know the stock on hand or deliveries.",
    "outside_dates": f"{COVERS}, plus a forecast for the following seven days.",
    "unclear": "I couldn't tell what to calculate. Try naming the store, the category and the dates.",
    "cause": "The data shows what was sold, not why.",
}
NO_REASON = "The data holds no reason for a change; these are only the numbers behind it."
NO_MATCH = "No matching data for that question."
FAILED = "I couldn't work that one out. Try rewording it."
NEEDS_YEAR = "Which dates? Please include the year, for example March 2015."
# The form only totals, averages and ranks. Asked for anything else, the planner tends to fill
# it in anyway and answer a narrower question, so these never reach the form.
BEYOND_FORM = re.compile(
    r"%|\b(?:percent\w*|pct|share|proportion|fraction|ratio|median|excluding|except|rank)\b"
    r"|\bfrom (?:highest|most|largest|biggest|best) to\b"
    r"|\bhow many (?:days|weeks|weekends|times|months)\b"
    r"|\b(?:more|less|fewer|greater|higher|lower) than [\d,]+"
    r"|\b(?:above|below|at least|at most|exceed\w*) (?!20\d\d\b)[\d,]{3,}"
    r"|\b(?:two|three|four|five|six|\d+) (?:days|weeks) (?:before|after)\b", re.IGNORECASE)
WHY = re.compile(r"^\s*why\b|\bwhy (?:did|do|does|is|are|was|were|has|have)\b"
                 r"|\bwhat caused\b|\b(?:cause|reason)s? (?:of|for|behind)\b", re.IGNORECASE)


def run_sql(db, sql, seconds=5):
    """Run exactly one SELECT on a connection from query.connect. Returns (columns, rows, cut)."""
    statements = db.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only one SELECT is allowed")
    timer = threading.Timer(seconds, db.interrupt)
    timer.start()
    try:
        cursor = db.execute(statements[0])
        columns = [d[0] for d in cursor.description]
        if len(columns) > 40:  # 100 rows of thousands of columns would be a million cells
            raise ValueError("Too many columns to show")
        # DuckDB's memory limit does not cover the copy into Python: no lists or blobs, and
        # rows are taken one at a time so a huge text stops the query at the first one
        if any(re.search(r"\[|STRUCT|MAP|UNION|BLOB", str(d[1]), re.IGNORECASE) for d in cursor.description):
            raise ValueError("Only plain values can be shown")
        rows = []
        while len(rows) <= MAX_ROWS and (row := cursor.fetchone()) is not None:
            if any(isinstance(v, str) and len(v) > 10_000 for v in row):
                raise ValueError("A value is too long to show")
            rows.append(row)
    finally:
        timer.cancel()
    return columns, [[_cell(v) for v in row] for row in rows[:MAX_ROWS]], len(rows) > MAX_ROWS


def _cell(value):
    if value is None or isinstance(value, (bool, int)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)[:MAX_CELL]
    return number if math.isfinite(number) else None


def _named(holiday, question):
    """The planner sometimes picks the nearest holiday on the list for one that is not on it."""
    text = question.lower().replace("'", "")
    words = [w for w in re.findall(r"[a-z]+", holiday.lower().replace("'", "")) if len(w) > 2 and w != "day"]
    return any(re.search(rf"\b{w}", text) for w in words) or (
        holiday == "Independence Day" and bool(re.search(r"july (?:4|4th|fourth)\b|\b(?:4th|fourth) of july\b", text)))


def _forecast_week(plan):
    """Dates after the last day of data are the forecast, not days we have nothing for."""
    return plan.get("period") == "dates" and any(
        str(LAST) < plan.get(k, "") <= str(LAST + timedelta(days=7)) for k in ("start", "end", "start2", "end2"))


def resolve(question, planner, db):
    """A JSON-safe answer. mode is "form" (checked templates) or "sql" (written by the model)."""
    from .demo import DATE_MISSED, names_a_date  # demo imports this module
    plan = dict(planner.plan(question))
    extra = str(plan.pop("left_out", "")).strip()
    left_out = extra.lower() not in ("", "none", "nothing")
    out = dict(question=question, plan=plan, left_out=extra)
    years = set(re.findall(r"(?<!than )(?<!above )(?<!below )\b(?:19|20)\d\d\b(?!\s+(?:units|items))", question, re.IGNORECASE))
    holiday = any(name.lower() in question.lower() for name in HOLIDAYS)
    # Free SQL must not slip past the two promises the form makes: no guessed year, no
    # answer for days the data does not have.
    if names_a_date(question) and not years and not holiday and plan.get("period") != "holiday":
        return dict(out, mode="form", error=NEEDS_YEAR)
    if years - {"2014", "2015", "2016"}:
        return dict(out, mode="form", error=MISSING["outside_dates"])
    free = (left_out or plan.get("measure") == "unsupported" or bool(WHY.search(question))
            or bool(BEYOND_FORM.search(question)) or _forecast_week(plan)
            or plan.get("period") == "holiday" and not _named(str(plan.get("holiday")), question))
    if not free and names_a_date(question) and plan.get("period") not in ("dates", "holiday"):
        if not years:
            return dict(out, mode="form", error=DATE_MISSED)
        free = True
    if not free:
        try:
            check_question(question, plan)
            sql = compile_sql(plan)
            columns, rows, _ = run_sql(db, sql)
            return dict(out, mode="form", sql=sql, columns=columns, rows=rows, note=note(plan, rows))
        except Refuse as exc:
            return dict(out, mode="form", error=str(exc))
        except ValueError:
            pass  # the form has no way to say this, so the model writes the query
    return dict(out, **_free(question, planner, db))


def _free(question, planner, db):
    reply = planner.write_sql(question)
    for attempt in (1, 2):
        sql = reply.get("sql", "").strip().rstrip(";")
        if not sql:
            break
        try:
            result = run_sql(db, sql)
            break
        except (duckdb.ParserException, duckdb.BinderException, duckdb.CatalogException) as exc:
            result = None  # a mistake in the SQL: the writer sees the message, the visitor never does
            if attempt == 2:
                break
            reply = planner.write_sql(question, failed=f"{sql}\nError: {str(exc)[:300]}")
        except Exception:  # anything else, including our own refusals, is not sent back
            result = None
            break
    missing, sql = reply.get("missing", "none"), reply.get("sql", "").strip().rstrip(";")
    if missing != "none" and not (missing == "cause" and sql):
        return dict(mode="sql", error=MISSING.get(missing, FAILED), written=reply)
    if not sql or result is None:
        return dict(mode="sql", error=FAILED, written=reply)
    columns, rows, cut = result
    if not any(value is not None for row in rows for value in row):
        return dict(mode="sql", error=NO_MATCH, sql=sql, written=reply)
    text = [str(reply.get("reading", ""))[:400]]
    if missing == "cause" or WHY.search(question):
        text.append(NO_REASON)
    if re.search(r"\b(?:2014|2016)\b(?!\s+(?:units|items))", question):
        text.append(f"{COVERS}, so a period reaching outside is only partly counted.")
    if cut:
        text.append(f"Only the first {MAX_ROWS} rows are shown.")
    return dict(mode="sql", sql=sql, columns=columns, rows=rows, note=" ".join(t for t in text if t),
                written=reply)

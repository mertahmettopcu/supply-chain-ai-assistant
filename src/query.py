"""Compile constrained language model output into DuckDB SELECT statements."""
import duckdb
import pandas as pd

from .dates import BY_WEEKDAY, DAYS, DEFAULTS, HOLIDAYS, STATES, check_days, spans

HOLIDAY_TABLE = pd.DataFrame([dict(name=name, date=pd.Timestamp(day), state_holiday_in=STATES[name])
                              for name, days in HOLIDAYS.items() for day in days])

FIELDS = {
    "period": ["week", "prior", "four", "latest", "first", "all", "next", "dates", "holiday"],
    "measure": ["sum", "daily_mean", "change", "unsupported"],
    "store": ["all", "CA_1", "TX_1", "WI_1"],
    "category": ["all", "FOODS", "HOUSEHOLD", "HOBBIES"],
    "group": ["none", "day", "category", "store", "store_category", "month", "dayofweek", "weekpart"],
    "rank": ["none", "highest", "lowest", "top3"],
    "on_day": ["any", *DAYS, "weekend", "workdays"],
    "holiday": ["none", *HOLIDAYS],
    "holiday_year": ["any", "2014", "2015", "2016"],
    "holiday_window": ["day", "days_before"]
}
TEXT_FIELDS = ["start", "end", "start2", "end2"]  # ISO dates, parsed in dates.py before they reach SQL


def compile_sql(plan):
    plan = {**DEFAULTS, **plan}
    if (set(plan) != {*FIELDS, *TEXT_FIELDS} or any(plan[k] not in vals for k, vals in FIELDS.items())
            or not all(isinstance(plan[k], str) for k in TEXT_FIELDS)):
        raise ValueError("Invalid query plan")
    measure, period = plan["measure"], plan["period"]
    if measure == "unsupported":
        raise ValueError("Outside the supported measures")
    if plan["start2"] and measure == "change":
        measure = "sum"  # both totals are shown, and the note states the difference
    if plan["start2"] and plan["group"] == "none":
        plan["rank"] = "none"
    if plan["rank"] != "none" and plan["group"] == "none":
        raise ValueError("I can't name a best or worst product: the data only has totals for each "
                         "store and category. I can compare stores, categories or days.")
    table = "projection" if period == "next" else "sales"
    windows = {"week": "age BETWEEN 0 AND 6", "prior": "age BETWEEN 7 AND 13",
               "four": "age BETWEEN 0 AND 27", "latest": "age = 0",
               "first": "age = (SELECT MAX(age) FROM sales)", "all": "TRUE", "next": "TRUE"}
    if period == "latest" and plan["on_day"] != "any":
        period = "week"  # "last Saturday" is the Saturday of the final week, not the final day
    ranges = spans(plan)
    where = [windows[period]] if ranges is None else [
        f"day BETWEEN DATE '{a}' AND DATE '{b}'" for a, b in ranges[:1]]
    group = plan["group"]
    dims = [] if group == "none" else group.split("_")
    for k in ("store", "category"):
        if plan[k] != "all":
            where.append(f"{k} = '{plan[k]}'")
    measure = check_days(plan, measure)
    on_day = plan["on_day"]
    if on_day != "any":
        where.append({"weekend": "isodow(day) > 5", "workdays": "isodow(day) <= 5"}.get(
            on_day, f"dayname(day) = '{on_day}'"))
    if measure == "daily_mean" and (group in BY_WEEKDAY or on_day != "any"):
        where.append("NOT (month(day) = 12 AND day(day) = 25)")  # closed: it would drag one weekday down
    expr = "SUM(units)"
    if measure == "daily_mean":
        expr += " / COUNT(DISTINCT day)"
    if measure == "change":
        if period != "week" or group == "day":
            raise ValueError("Change requires two comparable weeks")
        where[0] = "age BETWEEN 0 AND 13"
        expr = "SUM(CASE WHEN age < 7 THEN units ELSE -units END)"
    expressions = {"month": "strftime(day, '%Y-%m') AS month", "dayofweek": "dayname(day) AS dayofweek",
                   "weekpart": "CASE WHEN isodow(day) > 5 THEN 'Weekend' ELSE 'Monday to Friday' END AS weekpart"}
    shown = [expressions.get(d, d) for d in dims]
    cols = ", ".join(shown + [expr + " AS value"])
    keys, order = ", ".join(dims), ""
    if dims:
        direction = "ASC" if plan["rank"] == "lowest" else "DESC"
        # days of the week run Monday to Sunday, not alphabetically
        natural = "min(isodow(day))" if group in BY_WEEKDAY else keys
        order = natural if plan["rank"] == "none" else f"value {direction}, {keys}"

    def select(filters, label=""):
        sql = f"SELECT {label}{cols} FROM {table} WHERE " + " AND ".join(filters)
        if dims:
            sql += f" GROUP BY {keys} ORDER BY {order}"
            if plan["rank"] != "none":
                sql += " LIMIT " + ("3" if plan["rank"] == "top3" else "1")
        elif plan["on_day"] != "any":
            sql += " HAVING COUNT(*) > 0"  # a short range may not contain that day at all
        return sql

    if ranges is None or len(ranges) == 1:
        return select(where)
    compared = plan["start2"] != ""
    # one labelled result per occurrence, so two Christmases are never added together
    parts = []
    for a, b in ranges:
        days, label = f"day BETWEEN DATE '{a}' AND DATE '{b}'", f"'{a} to {b}' AS occurrence, " if compared else f"DATE '{a}' AS occurrence, "
        parts.append("(" + select([days, *where[1:]], label) + ")")
    parts = " UNION ALL ".join(parts)
    return f"SELECT * FROM ({parts}) ORDER BY occurrence" + (f", {order}" if order else "")


def connect(df, future):
    """An in-memory database holding only our three tables. Model-written SQL runs here too,
    so files, the network, Python variables and settings are all switched off."""
    db = duckdb.connect(config={"enable_external_access": "false", "threads": 1,
                                "memory_limit": "256MB", "max_temp_directory_size": "0KiB",
                                "python_enable_replacements": "false"})
    db.register("daily", df.assign(age=(df.day.max()-df.day).dt.days))
    db.register("ahead", future[["day", "store", "category", "units"]])
    db.register("feasts", HOLIDAY_TABLE)
    # real DATE columns, and weeks and weekday names ready made, so no query has to work them out
    extra = "CAST(day AS DATE) AS day, CAST(date_trunc('week', day) AS DATE) AS week_start, dayname(day) AS weekday"
    db.execute(f"CREATE VIEW sales AS SELECT {extra}, store, category, units, age FROM daily")
    db.execute(f"CREATE VIEW projection AS SELECT {extra}, store, category, units FROM ahead")
    db.execute("CREATE VIEW holidays AS SELECT name, CAST(date AS DATE) AS date, state_holiday_in FROM feasts")
    db.execute("SET lock_configuration=true")
    return db


def answer(db, plan):
    sql = compile_sql(plan)
    rows = db.execute(sql).fetchall()
    return sql, [[*(str(x)[:10] if hasattr(x, "isoformat") else x for x in row[:-1]),
                   float(row[-1])] for row in rows]

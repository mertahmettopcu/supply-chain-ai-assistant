"""Compile constrained language model output into DuckDB SELECT statements."""
import duckdb

FIELDS = {
    "period": ["week", "prior", "four", "latest", "first", "all", "next"],
    "measure": ["sum", "daily_mean", "change", "unsupported"],
    "store": ["all", "CA_1", "TX_1", "WI_1"],
    "category": ["all", "FOODS", "HOUSEHOLD", "HOBBIES"],
    "group": ["none", "day", "category", "store", "store_category"],
    "rank": ["none", "highest", "lowest", "top3"]
}


def compile_sql(plan):
    if set(plan) != set(FIELDS) or any(plan[k] not in vals for k, vals in FIELDS.items()):
        raise ValueError("Invalid query plan")
    measure, period = plan["measure"], plan["period"]
    if measure == "unsupported":
        raise ValueError("Outside the supported measures")
    if plan["rank"] != "none" and plan["group"] == "none":
        raise ValueError("I can't name a best or worst product: the data only has totals for each "
                         "store and category. I can compare stores, categories or days.")
    table = "projection" if period == "next" else "sales"
    windows = {"week": "age BETWEEN 0 AND 6", "prior": "age BETWEEN 7 AND 13",
               "four": "age BETWEEN 0 AND 27", "latest": "age = 0",
               "first": "age = (SELECT MAX(age) FROM sales)", "all": "TRUE", "next": "TRUE"}
    where = [windows[period]]
    group = plan["group"]
    dims = [] if group == "none" else group.split("_")
    for k in ("store", "category"):
        if plan[k] != "all":
            where.append(f"{k} = '{plan[k]}'")
    expr = "SUM(units)"
    if measure == "daily_mean":
        expr += " / COUNT(DISTINCT day)"
    if measure == "change":
        if period != "week" or group == "day":
            raise ValueError("Change requires two comparable weeks")
        where[0] = "age BETWEEN 0 AND 13"
        expr = "SUM(CASE WHEN age < 7 THEN units ELSE -units END)"
    cols = ", ".join(dims + [expr + " AS value"])
    sql = f"SELECT {cols} FROM {table} WHERE " + " AND ".join(where)
    if dims:
        keys = ", ".join(dims)
        sql += f" GROUP BY {keys} ORDER BY "
        rank = plan["rank"]
        if rank == "none":
            sql += keys
        else:
            direction = "ASC" if rank == "lowest" else "DESC"
            sql += f"value {direction}, {keys} LIMIT " + ("3" if rank == "top3" else "1")
    return sql


def connect(df, future):
    db = duckdb.connect(config={"enable_external_access": "false", "threads": 1})
    db.register("sales", df.assign(age=(df.day.max()-df.day).dt.days))
    db.register("projection", future[["day", "store", "category", "units"]])
    return db


def answer(db, plan):
    sql = compile_sql(plan)
    rows = db.execute(sql).fetchall()
    return sql, [[*(str(x)[:10] if hasattr(x, "date") else x for x in row[:-1]),
                   float(row[-1])] for row in rows]

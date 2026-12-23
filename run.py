import argparse
import builtins
import json
import math
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from src.agent import Planner
from src.demo import APP_URL, REPO_URL, payload
from src.forecast import run
from src.query import answer, connect
from src.reference import answers
from src.report import publish
from src.resolve import resolve
from src.sample import load_history, ROOT, load, extract


def matches(actual, expected):
    return len(actual) == len(expected) and all(
        row[:-1] == ref[:-1] and math.isclose(row[-1], ref[-1], rel_tol=0, abs_tol=1e-6)
        for row, ref in zip(actual, expected))


def flat(rows):
    return [cell for row in rows for cell in row]


def pandas_values(expression, df, future):
    """Evaluate a check written by the second model. Names go in globals, because a
    comprehension inside eval cannot see locals."""
    names = ("abs", "float", "int", "len", "list", "max", "min", "round", "sorted", "str", "sum", "__import__",
             "dict", "tuple", "set", "range", "zip", "enumerate", "any", "all")
    values = eval(expression, {"__builtins__": {n: getattr(builtins, n) for n in names}, "pd": pd,
                               "s": df.copy(),
                               # some checks call the forecast column "forecast"
                               "f": future[["day", "store", "category", "units"]].assign(forecast=future.units)})
    return [v.item() if hasattr(v, "item") else v for v in values]


def record_of(result, expected):
    record = dict(question=result["question"], expected=expected, plan=result["plan"], mode=result["mode"],
                  left_out=result.get("left_out", ""),
                  sql=result.get("sql"), written=result.get("written"), note=result.get("note", ""),
                  correct=False, error=result.get("error"))
    return record, result.get("rows")


def right(result, want):
    """The form must return exactly the expected rows. Model-written SQL may choose its
    columns, so there every expected value has to appear."""
    if "error" in result:
        return False
    if result["mode"] == "form":
        return matches(result["rows"], want)
    return matches_values(result["rows"], flat(want))


def evaluate(db, agent, questions, expected):
    records = []
    for q, target in zip(questions, expected, strict=True):
        result = resolve(q, agent, db)
        record, rows = record_of(result, target)
        record.update(actual=rows, correct=right(result, target))
        if not record["correct"] and not record["error"]:
            record["error"] = "Result differs from the pandas reference."
        records.append(record)
    return records


def evaluate_new(db, agent, df, future, items):
    """Questions written after the first live run, asked the way a visitor would. An item with
    a hand-written plan passes if the rows match; one the data cannot answer must be declined.
    Two the form had to decline are now answerable and carry a pandas check instead."""
    records = []
    for item in items:
        q, target = item["question"], item["expected"]
        result = resolve(q, agent, db)
        record, rows = record_of(result, target)
        if "check" in item:
            record["correct"] = ("error" not in result and matches_values(rows, pandas_values(item["check"], df, future))
                                 and item.get("note_says", "") in result["note"])
        elif target["measure"] == "unsupported":
            record["correct"] = "error" in result
        else:
            record["correct"] = right(result, answer(db, target)[1])
        records.append(record)
    return records


def evaluate_dates(db, agent, df, items):
    """Date and holiday questions. The expected rows come from pandas and the days written
    in the question file, not from the holiday table or the plan."""
    records = []
    for item in items:
        q, target = item["question"], item["expected"]
        result = resolve(q, agent, db)
        record, rows = record_of(result, target)
        if "error" in result:
            record["correct"] = target is None
        elif result["mode"] == "sql":
            # only comparisons of fixed date ranges have been seen to leave the form
            if target and "ranges" in target:
                part = df
                for key in ("store", "category"):
                    if target[key] != "all":
                        part = part[part[key] == target[key]]
                record["correct"] = matches_values(rows, [float(part[part.day.between(a, b)].units.sum())
                                                          for a, b in target["ranges"]])
            else:
                record["unscored"] = True
        else:
            if target and "forecast" in target:
                ahead = db.execute("SELECT day, SUM(units) AS units FROM projection GROUP BY day ORDER BY day").df()
                pairs = [(str(d)[:10], float(u)) for d, u in zip(ahead.day, ahead.units)]
                want = pairs if target["forecast"] == "daily" else [max(pairs, key=lambda r: r[1])]
                record["correct"] = [(r[0], r[-1]) for r in rows] == want
            elif target and ("weekday" in target or "weekend" in target or "on_day" in target):
                part = df[~((df.day.dt.month == 12) & (df.day.dt.day == 25))]
                for key in ("store", "category"):
                    if target.get(key):
                        part = part[part[key] == target[key]]
                day = part.groupby("day").units.sum()
                if "on_day" in target:
                    want = [day[day.index.day_name() == target["on_day"]].mean()]
                elif "weekend" in target:
                    end = day.index.day_of_week >= 5
                    by_part = {"Monday to Friday": day[~end].mean(), "Weekend": day[end].mean()}
                    rows = sorted(rows)
                    want = [by_part[k] for k in sorted(by_part)]
                    record["correct"] = [r[0] for r in rows] == sorted(by_part)
                else:
                    means = day.groupby(day.index.day_name()).mean()
                    name = means.idxmax() if target["weekday"] == "highest" else means.idxmin()
                    want = [means[name]]
                    record["correct"] = bool(rows) and rows[0][0] == name
                matched = len(rows) == len(want) and all(math.isclose(r[-1], w) for r, w in zip(rows, want))
                record["correct"] = matched and ("on_day" in target or record["correct"])
            elif target and "months" in target:
                part = df[df.day.between(*target["between"])]
                if target.get("category"):
                    part = part[part.category == target["category"]]
                sums = part.groupby(part.day.dt.strftime("%Y-%m")).units.sum()
                month = sums.idxmax() if target["months"] == "highest" else sums.idxmin()
                record["correct"] = rows == [[month, float(sums[month])]]
            elif target:
                part = df
                for key in ("store", "category"):
                    if target[key] != "all":
                        part = part[part[key] == target[key]]
                want = [float(part[part.day.between(a, b)].units.sum()) for a, b in target["ranges"]]
                record["correct"] = [row[-1] for row in rows] == want
        records.append(record)
    return records


def matches_values(rows, expected):
    """For model-written SQL the columns are free: every expected value must be in the
    result, and the result may not be a long dump that happens to contain it."""
    def same(cell, want):
        if isinstance(want, (int, float)):
            return isinstance(cell, (int, float)) and abs(cell - want) <= max(0.05, abs(want) * 0.001)
        return isinstance(cell, str) and cell.lower() == str(want).lower()
    cells = [c for row in rows for c in row]
    return len(rows) <= max(3, len(expected)) and all(any(same(c, w) for c in cells) for w in expected)


def evaluate_free(db, agent, df, future, items):
    """Questions written by a second model that saw neither the code nor the prompts. Each
    goes through the same path as a visitor's question."""
    records = []
    for item in items:
        result = resolve(item["question"], agent, db)
        record = dict(question=item["question"], answerable=item["answerable"], mode=result["mode"],
                      left_out=result.get("left_out", ""), plan=result["plan"], sql=result.get("sql"), written=result.get("written"),
                      rows=result.get("rows"), error=result.get("error"), expected=None)
        if item["answerable"]:
            try:  # a broken check is reported, not hidden
                record["expected"] = pandas_values(item["check"], df, future)
                record["correct"] = "error" not in result and matches_values(result["rows"], record["expected"])
            except Exception as exc:
                record.update(correct=False, reference_error=f"{type(exc).__name__}: {exc}"[:200])
        else:
            record["correct"] = "error" in result
        records.append(record)
    return records


def plan_answer(df, item):
    """The right answer to a question offered on the plan page, straight from the sales."""
    pair = df[(df.store == item["store"]) & (df.category == item["category"])]
    day = pair.set_index("day").units.sort_index()
    if item["kind"] == "weekday":
        mean = day[~((day.index.month == 12) & (day.index.day == 25))]
        mean = mean.groupby(mean.index.day_name()).mean()
        return [mean.idxmax(), float(mean.max())]
    if item["kind"] == "last_year":
        return [float(day["2015-05-25":"2015-05-31"].sum())]
    return [float(day.iloc[len(day) - 7*(i + 1):len(day) - 7*i].sum()) for i in range(4)]


def evaluate_plan(db, agent, df, items):
    """The questions the plan page suggests for each store and category. They are not a test of
    the model, only saved answers that are checked before they are offered."""
    records = []
    for item in items:
        result = resolve(item["question"], agent, db)
        record, rows = record_of(result, plan_answer(df, item))
        record.update(item, correct="error" not in result and matches_values(rows, record["expected"]))
        records.append(record)
    return records


def build_page():
    """A static copy of the demo that opens instantly, without the Streamlit server."""
    page = (ROOT / "ui/index.html").read_text(encoding="utf8")
    data = dict(data=payload(), repo=REPO_URL, liveUrl=APP_URL, live=dict(enabled=False, left=0))
    blob = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    marker = "<script>\n/* ---------- Streamlit component bridge"
    assert page.count(marker) == 1
    page = page.replace(marker, f"<script>window.PREVIEW={blob};</script>\n" + marker)
    (ROOT / "docs/index.html").write_text(page, encoding="utf8", newline="\n")
    for name in ("howto.mp4", "howto.png"):  # the video sits next to the page that plays it
        shutil.copy(ROOT / "ui" / name, ROOT / "docs" / name)


def main(live=False):
    agent = Planner(live)
    print(agent.source)
    df = load()
    audit, year, future, stats = run(load_history())
    questions = (ROOT / "data/questions.txt").read_text(encoding="utf8").splitlines()
    assert len(set(questions)) == len(questions) == 30
    new = json.loads((ROOT / "data/questions_new.json").read_text(encoding="utf8"))
    dated = json.loads((ROOT / "data/questions_dates.json").read_text(encoding="utf8"))
    free = json.loads((ROOT / "data/questions_free.json").read_text(encoding="utf8"))
    suggested = json.loads((ROOT / "data/questions_plan.json").read_text(encoding="utf8"))
    with connect(df, future) as db:
        try:
            results = evaluate(db, agent, questions, answers(df, future))
            new_results = evaluate_new(db, agent, df, future, new)
            date_results = evaluate_dates(db, agent, df, dated)
            free_results = evaluate_free(db, agent, df, future, free)
            plan_results = evaluate_plan(db, agent, df, suggested)
        finally:
            if live:
                print(f"Estimated API cost for reported usage: USD {agent.usd:.6f}")
    if live:
        agent.save(results + new_results + date_results + free_results + plan_results)
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp)
        readme = publish(out, df, audit, year, future, stats, results, new_results, date_results, free_results, agent)
        (out / "queries_plan.json").write_text(json.dumps(plan_results, indent=2), encoding="utf8")
        (ROOT / "reports").mkdir(exist_ok=True)
        for file in out.iterdir():
            file.replace(ROOT / "reports" / file.name)
        (ROOT / "README.md").write_text(readme, encoding="utf8")
    build_page()
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Billable live query evaluation")
    parser.add_argument("--rebuild", type=Path, help="Path to upstream m5.zip")
    args = parser.parse_args()
    if args.rebuild:
        extract(args.rebuild, ROOT / "data")
    main(args.live)

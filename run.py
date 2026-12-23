import argparse
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path

from src.agent import Planner
from src.demo import APP_URL, REPO_URL, payload
from src.forecast import run
from src.query import answer, connect
from src.reference import answers
from src.report import publish
from src.sample import ROOT, load, extract


def matches(actual, expected):
    return len(actual) == len(expected) and all(
        row[:-1] == ref[:-1] and math.isclose(row[-1], ref[-1], rel_tol=0, abs_tol=1e-6)
        for row, ref in zip(actual, expected))


def evaluate(db, agent, questions, expected):
    records = []
    for q, target in zip(questions, expected, strict=True):
        plan = agent.plan(q)
        record = dict(question=q, expected=target, plan=plan, sql=None,
                      actual=None, correct=False, error=None)
        try:
            sql, rows = answer(db, plan)
            ok = matches(rows, target)
            record.update(sql=sql, actual=rows, correct=ok,
                          error=None if ok else "Result differs from the pandas reference.")
        except ValueError as exc:
            record["error"] = str(exc)
        records.append(record)
    return records


def evaluate_new(db, agent, items):
    """Questions written after the first live run. A plan passes if it returns the same
    rows as the hand-written plan, or declines when that plan declines."""
    records = []
    for item in items:
        q, target = item["question"], item["expected"]
        plan = agent.plan(q)
        record = dict(question=q, expected=target, plan=plan, sql=None, correct=False)
        try:
            record["sql"], rows = answer(db, plan)
            record["correct"] = (target["measure"] != "unsupported"
                                 and matches(rows, answer(db, target)[1]))
        except ValueError:
            record["correct"] = target["measure"] == plan.get("measure") == "unsupported"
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


def main(live=False):
    agent = Planner(live)
    print(agent.source)
    df = load()
    audit, future, stats = run(df)
    questions = (ROOT / "data/questions.txt").read_text(encoding="utf8").splitlines()
    assert len(set(questions)) == len(questions) == 30
    new = json.loads((ROOT / "data/questions_new.json").read_text(encoding="utf8"))
    with connect(df, future) as db:
        try:
            results = evaluate(db, agent, questions, answers(df, future))
            new_results = evaluate_new(db, agent, new)
        finally:
            if live:
                print(f"Estimated API cost for reported usage: USD {agent.usd:.6f}")
    if live:
        agent.save(results + new_results)
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp)
        readme = publish(out, df, audit, future, stats, results, new_results, agent)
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
        extract(args.rebuild, ROOT / "data/sales.csv")
    main(args.live)

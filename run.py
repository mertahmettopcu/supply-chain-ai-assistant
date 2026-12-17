import argparse
import math
from tempfile import TemporaryDirectory
from pathlib import Path

from src.agent import Planner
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


def main(live=False):
    agent = Planner(live)
    print(agent.source)
    df = load()
    audit, future, stats = run(df)
    questions = (ROOT / "data/questions.txt").read_text(encoding="utf8").splitlines()
    assert len(set(questions)) == len(questions) == 30
    with connect(df, future) as db:
        try:
            results = evaluate(db, agent, questions, answers(df, future))
        finally:
            if live:
                print(f"Estimated API cost for reported usage: USD {agent.usd:.6f}")
    if live:
        agent.save(results)
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp)
        readme = publish(out, df, audit, future, stats, results, agent)
        (ROOT / "reports").mkdir(exist_ok=True)
        for file in out.iterdir():
            file.replace(ROOT / "reports" / file.name)
        (ROOT / "README.md").write_text(readme, encoding="utf8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Billable live query evaluation")
    parser.add_argument("--rebuild", type=Path, help="Path to upstream m5.zip")
    args = parser.parse_args()
    if args.rebuild:
        extract(args.rebuild, ROOT / "data/sales.csv")
    main(args.live)

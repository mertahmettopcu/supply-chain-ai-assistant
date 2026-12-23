import io
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from run import evaluate, evaluate_new
from src.agent import Planner
from src.demo import DailyCap, answer_live, payload
from src.forecast import predict, KEYS, MODELS, ORIGINS, SELECTION
from src.query import compile_sql, connect
from src.reference import answers
from src.sample import ROOT, load


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load()
        cls.out = ROOT / "reports"
        cls.audit = pd.read_csv(cls.out/"backtest.csv", parse_dates=["origin", "day"])
        cls.future = pd.read_csv(cls.out/"forecast.csv", parse_dates=["day"])
        cls.stats = json.loads((cls.out/"metrics.json").read_text())

    def test_backtest(self):
        a = self.audit
        self.assertTrue((a.day-a.origin).dt.days.between(1, 7).all())
        self.assertFalse(a.duplicated(["day", *KEYS]).any())
        known = self.df.set_index(["day", *KEYS]).units
        prev = a.assign(day=a.day-pd.Timedelta(days=7)).set_index(["day", *KEYS]).index
        np.testing.assert_array_equal(a.Seasonal, known.loc[prev])
        cut = a.origin.min()
        replay = predict(self.df[self.df.day <= cut])
        np.testing.assert_allclose(replay.XGBoost, a[a.origin == cut].XGBoost)

    def test_metrics(self):
        origins = sorted(self.audit.origin.unique())
        self.assertEqual(len(origins), ORIGINS)
        test = self.audit[self.audit.origin >= origins[SELECTION]]
        week = test.groupby(["origin", *KEYS])[["units", *MODELS]].sum()
        readme = (ROOT/"README.md").read_text(encoding="utf8")
        for name in MODELS:
            daily = np.abs(test.units-test[name]).sum()/test.units.sum()
            weekly = np.abs(week.units-week[name]).sum()/week.units.sum()
            self.assertAlmostEqual(daily, self.stats["holdout"][name]["WAPE"])
            self.assertAlmostEqual(weekly, self.stats["holdout"][name]["weekly_WAPE"])
            self.assertIn(f"{daily:.2%}", readme)
            self.assertIn(f"{weekly:.2%}", readme)
        # the four-week average baseline is the mean of the same weekday over four weeks
        known = self.df.set_index(["day", *KEYS]).units
        row = test.iloc[17]
        manual = np.mean([known[(row.day-pd.Timedelta(days=7*k), row.store, row.category)] for k in (1, 2, 3, 4)])
        self.assertAlmostEqual(row.WeekdayAvg, manual)
        # the chosen method was the best on selection weeks by weekly error
        val = self.stats["validation"]
        self.assertEqual(self.stats["chosen"], min(MODELS, key=lambda m: val[m]["weekly_WAPE"]))
        self.assertIn(f"{self.future.units.sum():,}", readme)
        self.assertEqual(self.future.day.min(), self.df.day.max()+pd.Timedelta(days=1))
        changes = self.future.groupby(KEYS).units.sum()-self.df.tail(63).groupby(KEYS).units.sum()
        self.assertIn(f"{changes.max():+,}", readme)

    def test_queries(self):
        agent = Planner()
        qs = (ROOT/"data/questions.txt").read_text().splitlines()
        with connect(self.df, self.future) as db:
            rows = evaluate(db, agent, qs, answers(self.df, self.future))
        self.assertEqual([i+1 for i,r in enumerate(rows) if not r["correct"]], [29,30])
        with self.assertRaises(ValueError):
            compile_sql(dict(agent.plan(qs[0]), store="arbitrary text"))

    def test_providers(self):
        q, plan = next(iter(Planner().cache.items()))
        for provider in ("openai", "anthropic"):
            text = json.dumps(plan)
            if provider == "openai":
                response = dict(choices=[dict(message=dict(content=text))],
                                usage=dict(prompt_tokens=100, completion_tokens=20))
            else:
                response = dict(content=[dict(type="text", text=text)], stop_reason="end_turn",
                                usage=dict(input_tokens=100, output_tokens=20))
            env = {"LLM_PROVIDER": provider, provider.upper()+"_API_KEY":"mock"}
            with patch.dict(os.environ, env), patch("src.agent.urlopen",
                    return_value=io.BytesIO(json.dumps(response).encode())):
                agent = Planner(True)
                self.assertEqual(agent.plan(q), plan)
                self.assertAlmostEqual(agent.usd, .000165 if provider=="openai" else .00002)

    def test_demo(self):
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        data = payload()
        self.assertEqual(len(data["questions"]), 30)
        self.assertEqual(sum(q["correct"] for q in data["questions"]), self.stats["correct"])
        self.assertEqual(data["totals"]["next"], int(self.future.units.sum()))
        self.assertEqual(len(data["series"]), 9)
        self.assertEqual(len(data["new_questions"]), self.stats["new_questions"]["total"])
        page = (ROOT/"docs/index.html").read_text(encoding="utf8")
        self.assertIn("window.PREVIEW=", page)

    def test_daily_cap(self):
        cap = DailyCap(2)
        self.assertEqual([cap.take() for _ in range(3)], [True, True, False])
        cap.day = None  # a new day starts the count again
        self.assertTrue(cap.take())

    def test_new_questions(self):
        items = json.loads((ROOT/"data/questions_new.json").read_text(encoding="utf8"))
        with connect(self.df, self.future) as db:
            rows = evaluate_new(db, Planner(), items)
        self.assertEqual(sum(r["correct"] for r in rows), self.stats["new_questions"]["correct"])

    def test_truncated_reply_is_rejected(self):
        response = dict(content=[], stop_reason="max_tokens", usage=dict(input_tokens=1, output_tokens=1))
        env = {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "mock"}
        with patch.dict(os.environ, env), patch("src.agent.urlopen",
                return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaises(ValueError):
                Planner(True).plan("q")

    def test_live_hook(self):
        plan = dict(period="week", measure="sum", store="TX_1", category="HOBBIES",
                    group="none", rank="none")

        class Fake:
            usd, model = 0.0, "fake"
            def plan(self, question):
                return plan
        with patch.dict(os.environ, {"LIVE_DEMO": ""}):
            self.assertIn("error", answer_live("anything"))
        out = answer_live("Texas hobby units last week?", planner_factory=Fake)
        week = self.df[self.df.day > self.df.day.max()-pd.Timedelta(days=7)]
        expected = week[(week.store == "TX_1") & (week.category == "HOBBIES")].units.sum()
        self.assertEqual(out["rows"], [[float(expected)]])
        bad = answer_live("x", planner_factory=lambda: type("B", (), {"usd": 0, "plan": lambda s, q: dict(plan, measure="unsupported")})())
        self.assertIn("error", bad)
        def leak(*_):
            raise ValueError("Invalid header value b'sk-secret'")
        out = answer_live("x", planner_factory=leak)
        self.assertNotIn("sk-secret", out["error"])
        with self.assertRaisesRegex(ValueError, "best or worst product"):
            compile_sql(dict(period="all", measure="sum", store="TX_1", category="HOBBIES", group="none", rank="highest"))

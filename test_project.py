import io
import json
import os
import re
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from run import evaluate, evaluate_dates, evaluate_new
from src.agent import Planner
from src.demo import DailyCap, answer_live, names_a_date, payload
from src.forecast import predict, KEYS, MODELS, ORIGINS, SELECTION
from src.dates import check_question, note, verdict
from src.query import answer, compile_sql, connect
from src.reference import answers
from src.sample import ROOT, load, load_history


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
        history = load_history()
        replay = predict(history[history.day <= cut])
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
        # the year's scores come from the saved year of predictions
        year = pd.read_csv(self.out/"backtest_year.csv", parse_dates=["origin", "day"])
        week = year.groupby(["origin", *KEYS])[["units", *MODELS]].sum()
        for name in MODELS:
            self.assertAlmostEqual(np.abs(week.units-week[name]).sum()/week.units.sum(),
                                   self.stats["year"]["scores"][name]["weekly_WAPE"])
        self.assertIn(f"{self.future.units.sum():,}", readme)
        self.assertEqual(self.future.day.min(), self.df.day.max()+pd.Timedelta(days=1))
        changes = self.future.groupby(KEYS).units.sum()-self.df.tail(63).groupby(KEYS).units.sum()
        self.assertIn(f"{changes.max():+,}", readme)

    def test_queries(self):
        agent = Planner()
        qs = (ROOT/"data/questions.txt").read_text().splitlines()
        with connect(self.df, self.future) as db:
            rows = evaluate(db, agent, qs, answers(self.df, self.future))
        self.assertEqual([i+1 for i,r in enumerate(rows) if not r["correct"]], [])  # 29 and 30 go to model-written SQL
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

    def test_sql_is_written_by_the_stronger_model(self):
        reply = dict(sql="SELECT 1", reading="", missing="none")
        response = dict(content=[dict(type="thinking", thinking=""), dict(type="text", text=json.dumps(reply))],
                        stop_reason="end_turn", usage=dict(input_tokens=100, output_tokens=20))
        env = {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "mock"}
        with patch.dict(os.environ, env), patch("src.agent.urlopen",
                return_value=io.BytesIO(json.dumps(response).encode())) as sent:
            agent = Planner(True)
            self.assertEqual(agent.write_sql("anything"), reply)
        body = json.loads(sent.call_args.args[0].data)
        self.assertEqual((body["model"], body["output_config"]["effort"], "thinking" in body),
                         ("claude-sonnet-5-6", "low", False))
        self.assertLessEqual(body["max_tokens"], 2000)  # caps what one public question can cost
        self.assertAlmostEqual(agent.usd, (100*2 + 20*10) / 1e6)
        self.assertEqual((agent.model, agent.writer), ("claude-haiku-5-5", "claude-sonnet-5-6"))

    def test_the_site_has_three_pages_and_every_link_has_a_target(self):
        page = (ROOT/"ui/index.html").read_text(encoding="utf8")
        pages = set(re.findall(r'id="p-(\w+)"', page))
        self.assertEqual(pages, {"ov", "plan", "acc"})
        targets = set(re.findall(r'(?:\bgo\("|data-go="|data-p=")(\w+)"', page))
        self.assertLessEqual(targets, pages)

    def test_every_pair_has_three_saved_questions_with_right_answers(self):
        asked = payload()["plan_questions"]
        pairs = [(q["store"], q["category"], q["kind"]) for q in asked]
        self.assertEqual((len(pairs), len(set(pairs))), (27, 27))
        self.assertEqual([q["question"] for q in asked if not q["correct"] or not q["rows"]], [])
        for q in asked[:3]:
            self.assertIsNone(answer_live(q["question"], planner_factory=Planner).get("error"))

    def test_the_model_reproduces_the_experiment_that_chose_it(self):
        # weekly error of XGBoost and the four-week average over a year, the latest 40 weeks and the latest 12.
        # The one-shot experiment gave 4.03, 4.04, 4.13 and 275; dropping the NBA-finals-end event moved them
        # to the numbers below
        got = {k: (round(100*v["XGBoost"]["weekly_WAPE"], 2), round(100*v["WeekdayAvg"]["weekly_WAPE"], 2))
               for k, v in (("year", self.stats["year"]["scores"]), ("40", self.stats["recent"]["scores"]),
                            ("12", self.stats["holdout"]))}
        self.assertEqual(got, {"year": (4.03, 5.21), "40": (4.05, 4.84), "12": (4.14, 4.06)})
        self.assertEqual((self.stats["year"]["weeks"], self.stats["year"]["xgb_wins"], self.stats["chosen"]),
                         (52, 274, "XGBoost"))

    def test_no_event_that_depends_on_game_results_reaches_the_forecast(self):
        from src.forecast import EVENTS
        self.assertNotIn("NBAFinalsEnd", set(EVENTS))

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
        for folder in ("ui", "docs"):
            self.assertIn(b"ftyp", (ROOT/folder/"howto.mp4").read_bytes()[:16])
            self.assertTrue((ROOT/folder/"howto.png").exists())

    def test_daily_cap(self):
        cap = DailyCap(2)
        self.assertEqual([cap.take() for _ in range(3)], [True, True, False])
        cap.day = None  # a new day starts the count again
        self.assertTrue(cap.take())

    def test_new_questions(self):
        items = json.loads((ROOT/"data/questions_new.json").read_text(encoding="utf8"))
        with connect(self.df, self.future) as db:
            rows = evaluate_new(db, Planner(), self.df, self.future, items)
        self.assertEqual(sum(r["correct"] for r in rows), self.stats["new_questions"]["correct"])

    def test_date_questions(self):
        items = json.loads((ROOT/"data/questions_dates.json").read_text(encoding="utf8"))
        with connect(self.df, self.future) as db:
            rows = evaluate_dates(db, Planner(), self.df, items)
        self.assertEqual(sum(r["correct"] for r in rows), self.stats["date_questions"]["correct"])
        self.assertEqual(len(payload()["date_questions"]), len(items))

    def test_truncated_reply_is_rejected(self):
        response = dict(content=[], stop_reason="max_tokens", usage=dict(input_tokens=1, output_tokens=1))
        env = {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "mock"}
        with patch.dict(os.environ, env), patch("src.agent.urlopen",
                return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaises(ValueError):
                Planner(True).plan("q")

    def test_ordinary_questions_are_not_taken_for_dates(self):
        asked = (ROOT/"data/questions.txt").read_text(encoding="utf8").splitlines()
        asked += [i["question"] for i in json.loads((ROOT/"data/questions_new.json").read_text(encoding="utf8"))]
        asked += ["May I see last week's sales?", "Which store may need more stock?", "Units for the eastern region last week?",
                  "Top 3 categories in the last 28 days",
                  "Which stores sold more than 2000 units last week?", "Market summary for the last 7 days"]
        self.assertEqual([q for q in asked if names_a_date(q)],
                         [q for q in asked if "March 2015" in q])

    def test_text_cut_from_a_long_question_cannot_skip_the_limits(self):
        calls = []

        class Fake:
            usd, model = 0.0, "fake"
            def __init__(self, *args, **kwargs):
                pass
            def plan(self, question):
                calls.append(question)
                return dict(period="week", measure="sum", store="TX_1", category="FOODS",
                            group="none", rank="none")
        event = dict(question="Texas food units last week?" + " " * 400 + "2015", nonce="1")
        with patch.dict(os.environ, {"LIVE_DEMO": "1", "ANTHROPIC_API_KEY": "mock"}), \
                patch("streamlit.components.v1.declare_component", return_value=lambda **_: event), \
                patch("src.agent.Planner", Fake):
            app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(calls), 1)
        self.assertEqual(app.session_state["asked"], 1)

    def run_plan(self, **changes):
        plan = dict(period="dates", measure="sum", store="all", category="all",
                    group="none", rank="none")
        plan.update(changes)
        with connect(self.df, self.future) as db:
            return answer(db, plan)[1]

    def units(self, start, end):
        return float(self.df[self.df.day.between(start, end)].units.sum())

    def test_explicit_dates(self):
        self.assertEqual(self.run_plan(start="2015-03-01", end="2015-03-31"),
                         [[self.units("2015-03-01", "2015-03-31")]])
        # only part of May 2014 is in the data
        self.assertEqual(self.run_plan(start="2014-05-01", end="2014-05-31"),
                         [[self.units("2014-05-26", "2014-05-31")]])

    def test_bad_dates_are_refused(self):
        for start, end, message in (("", "", "year"), ("2013-01-01", "2013-12-31", "covers"),
                                    ("2015-03-31", "2015-03-01", "before"),
                                    ("2015-03-01' OR '1'='1", "2015-03-31", "read")):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, message):
                self.run_plan(start=start, end=end)
        for changes in (dict(period="all", start="2015-03-01", end="2015-03-31"),
                        dict(period="all", holiday="Christmas"),
                        dict(period="holiday"),
                        dict(measure="change", start="2015-03-01", end="2015-03-31")):
            with self.subTest(changes), self.assertRaises(ValueError):
                self.run_plan(**changes)

    def test_holidays(self):
        both = self.run_plan(period="holiday", holiday="Thanksgiving")
        self.assertEqual(both, [["2014-11-27", self.units("2014-11-27", "2014-11-27")],
                                ["2015-11-26", self.units("2015-11-26", "2015-11-26")]])
        self.assertEqual(self.run_plan(period="holiday", holiday="Easter", holiday_year="2016"),
                         [[self.units("2016-03-27", "2016-03-27")]])
        self.assertEqual(self.run_plan(period="holiday", holiday="Christmas", holiday_year="2015",
                                       holiday_window="days_before"),
                         [[self.units("2015-12-18", "2015-12-24")]])
        top = self.run_plan(period="holiday", holiday="Halloween", group="store", rank="highest")
        self.assertEqual([row[0] for row in top], ["2014-10-31", "2015-10-31"])
        with self.assertRaisesRegex(ValueError, "covers"):
            self.run_plan(period="holiday", holiday="Easter", holiday_year="2014")

    def test_notes_explain_closures_coverage_and_states(self):
        self.assertIn("closed", note(dict(period="holiday", holiday="Christmas")))
        self.assertIn("2014-05-26", note(dict(period="dates", start="2014-05-01", end="2014-05-31")))
        self.assertIn("TX", note(dict(period="holiday", holiday="San Jacinto Day")))
        self.assertEqual(note(dict(period="week")), "")
        for federal in ("Independence Day", "Memorial Day", "Columbus Day", "Christmas"):
            self.assertNotIn("state holiday", note(dict(period="holiday", holiday=federal)))
        for name in ("Harvey Milk Day", "Ronald Reagan Day", "Casimir Pulaski Day",
                     "Susan B. Anthony Day", "Lincoln's Birthday"):
            self.assertIn("Days used", note(dict(period="holiday", holiday=name)))

    def test_plan_that_ignores_a_date_is_not_answered(self):
        class Fake:
            usd, model = 0.0, "fake"
            def plan(self, question):
                return dict(period="all", measure="sum", store="all", category="all",
                            group="none", rank="none")
        for q in ("Total units in March?", "How did Christmas go?", "Easter sales?"):
            with self.subTest(q):
                out = answer_live(q, planner_factory=Fake)
                self.assertIn("date", out["error"])
                self.assertNotIn("rows", out)
        # with the year written, the model writes the query instead of the form's wrong period
        Fake.write_sql = lambda self, q: dict(sql="SELECT 7 AS value", reading="March 2015.", missing="none")
        self.assertEqual(answer_live("Total units in March 2015?", planner_factory=Fake)["mode"], "sql")

    def test_a_year_the_model_made_up_is_not_answered(self):
        class Fake:
            usd, model = 0.0, "fake"
            def plan(self, question):
                return dict(period="dates", measure="sum", store="all", category="all",
                            group="none", rank="none", start="2015-01-01", end="2015-01-31")
        out = answer_live("Total sales in January?", planner_factory=Fake)
        self.assertIn("year", out["error"])
        self.assertNotIn("rows", out)
        self.assertIn("rows", answer_live("Total sales in January 2015?", planner_factory=Fake))

    def month_total(self, month):
        return float(self.df[self.df.day.dt.strftime("%Y-%m") == month].units.sum())

    def test_months_are_ranked_on_whole_months_only(self):
        every = self.run_plan(period="all", group="month")
        self.assertEqual((every[0][0], every[-1][0], len(every)), ("2014-06", "2016-04", 23))
        low = self.run_plan(period="all", group="month", rank="lowest")[0]
        sums = {m: self.month_total(m) for m, _ in every}
        self.assertEqual(low, [min(sums, key=sums.get), min(sums.values())])
        best = self.run_plan(group="month", rank="highest", start="2016-01-01", end="2016-12-31")
        self.assertIn(best[0][0], ("2016-01", "2016-02", "2016-03", "2016-04"))
        self.assertIn("complete months", note(dict(period="all", group="month")))
        with self.assertRaisesRegex(ValueError, "month"):
            self.run_plan(period="week", group="month")

    def test_two_periods_are_compared(self):
        march = dict(start="2015-03-01", end="2015-03-31", start2="2016-03-01", end2="2016-03-31")
        a, b = self.units("2015-03-01", "2015-03-31"), self.units("2016-03-01", "2016-03-31")
        rows = self.run_plan(**march)
        self.assertEqual(rows, [["2015-03-01 to 2015-03-31", a], ["2016-03-01 to 2016-03-31", b]])
        self.assertEqual(self.run_plan(**march, rank="highest"), rows)
        self.assertEqual(self.run_plan(**march, measure="change"), rows)  # the model says change
        plan = dict(period="dates", measure="sum", store="all", category="all", group="none",
                    rank="none", **march)
        higher = "2016-03-01 to 2016-03-31" if b > a else "2015-03-01 to 2015-03-31"
        self.assertIn(f"{higher} was higher by {abs(b - a):,.0f} units", note(plan, rows))

    def test_comparisons_that_would_mislead_are_refused(self):
        def years(one, two, **extra):
            return dict(start=f"{one}-01-01", end=f"{one}-12-31", start2=f"{two}-01-01",
                        end2=f"{two}-12-31", **extra)
        for changes, message in ((years(2015, 2016), "per day"), (years(2013, 2015), "covers"),
                                 (dict(start="2015-03-01", end="2015-03-31", start2="2016-03-01"), "year"),
                                 (dict(period="all", start2="2015-03-01", end2="2015-03-31"), "window"),
                                 (dict(start="2015-03-01", end="2015-03-31", start2="x' OR '1", end2="x"), "read")):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.run_plan(**changes)
        self.assertEqual(len(self.run_plan(**years(2015, 2016, measure="daily_mean"))), 2)

    def test_every_planned_year_must_be_written(self):
        check_question("March 2015 and March 2016?", dict(period="dates", start="2015-03-01",
                   end="2015-03-31", start2="2016-03-01", end2="2016-03-31"))
        check_question("Sales since June 2015?", dict(period="dates", start="2015-06-01", end="2016-05-22"))
        check_question("Units on the very first date in the data?",
                       dict(period="dates", start="2014-05-26", end="2014-05-26"))
        with self.assertRaises(ValueError):
            check_question("Sales in March 2015?", dict(period="dates", start="2016-03-01", end="2016-03-31"))

    def weekday_means(self, part):
        day = part[~((part.day.dt.month == 12) & (part.day.dt.day == 25))].groupby("day").units.sum()
        return day.groupby(day.index.day_name()).mean()

    def test_days_of_the_week_are_ranked_on_averages(self):
        means = self.weekday_means(self.df)
        rows = self.run_plan(period="all", group="dayofweek")
        self.assertEqual([r[0] for r in rows], ["Monday", "Tuesday", "Wednesday", "Thursday",
                                                "Friday", "Saturday", "Sunday"])
        for name, value in rows:
            self.assertAlmostEqual(value, means[name])
        self.assertEqual(self.run_plan(period="all", group="dayofweek", rank="highest")[0][0], means.idxmax())
        december = self.df[self.df.day.between("2015-12-01", "2015-12-31")]
        low = self.run_plan(group="dayofweek", rank="lowest", start="2015-12-01", end="2015-12-31")[0]
        self.assertEqual(low[0], self.weekday_means(december).idxmin())
        self.assertIn("25 December", note(dict(period="all", group="dayofweek")))
        self.assertIn("average", note(dict(period="all", group="dayofweek")).lower())

    def test_one_weekday_and_weekends(self):
        rows = self.run_plan(period="week", on_day="Saturday")
        week = self.df[self.df.day > self.df.day.max() - pd.Timedelta(days=7)]
        self.assertEqual(rows, [[float(week[week.day.dt.day_name() == "Saturday"].units.sum())]])
        parts = dict(self.run_plan(period="all", group="weekpart"))
        self.assertGreater(parts["Weekend"], parts["Monday to Friday"])
        monday = self.run_plan(period="next", on_day="Monday")
        future = self.future[self.future.day.dt.day_name() == "Monday"]
        self.assertEqual(monday, [[float(future.units.sum())]])
        with connect(self.df, self.future) as db:
            for bad in (dict(period="holiday", holiday="Christmas", on_day="Monday"),
                        dict(period="all", group="month", on_day="Monday"),
                        dict(period="holiday", holiday="Easter", group="dayofweek"),
                        dict(period="dates", start="2015-03-01", end="2015-03-31", start2="2016-03-01",
                             end2="2016-03-31", group="dayofweek")):
                plan = dict(measure="sum", store="all", category="all", group="none", rank="none")
                plan.update(bad)
                with self.subTest(bad), self.assertRaises(ValueError):
                    answer(db, plan)

    def test_last_saturday_and_a_range_without_that_day(self):
        saturday = self.df[self.df.day == "2016-05-21"].units.sum()
        self.assertEqual(self.run_plan(period="latest", on_day="Saturday"), [[float(saturday)]])
        self.assertEqual(self.run_plan(start="2015-03-02", end="2015-03-03", on_day="Sunday"), [])

    def test_a_different_day_than_the_one_asked_is_not_answered(self):
        for q, day in (("Sales on Saturdays?", "Sunday"), ("Saturday or Sunday, which is bigger?", "Sunday"),
                       ("Sales on Saturdays?", "weekend")):
            with self.subTest(q=q, day=day), self.assertRaisesRegex(ValueError, "day"):
                check_question(q, dict(period="all", group="none", on_day=day))
        check_question("Sales on Saturdays?", dict(period="all", group="none", on_day="Saturday"))

    def test_week_over_week_weekends_are_totals_not_averages(self):
        self.assertNotIn("25 December", note(dict(period="week", measure="change", group="dayofweek")))
        with self.assertRaisesRegex(ValueError, "day"):
            check_question("Sales last Saturday?", dict(period="latest", group="none"))
        self.assertNotIn("average", note(dict(period="week", measure="change", group="weekpart")))

    def test_next_week_days_and_periods_in_notes(self):
        check_question("Which day of the week will be busiest next week?",
                       dict(period="next", group="day", rank="highest"))
        with self.assertRaisesRegex(ValueError, "day"):
            check_question("How much did we sell on Saturdays in March 2015?",
                           dict(period="dates", start="2015-03-01", end="2015-03-31", group="none"))
        check_question("Units on Saturday 21 May 2016?",
                       dict(period="dates", start="2016-05-21", end="2016-05-21", group="none"))
        self.assertNotIn("25 December", note(dict(period="four", group="dayofweek")))
        self.assertNotIn("25 December", note(dict(period="dates", group="dayofweek",
                                                  start="2015-03-01", end="2015-03-31")))
        self.assertIn("25 December", note(dict(period="dates", group="dayofweek",
                                               start="2015-12-01", end="2015-12-31")))
        self.assertNotIn("average", note(dict(period="next", group="dayofweek")))

    def test_a_weekday_question_is_not_answered_with_something_else(self):
        for q in ("Which day of the week sells the most?", "How much do we sell on Saturdays?",
                  "Which weekday is weakest?", "Are weekends busier?"):
            with self.subTest(q), self.assertRaisesRegex(ValueError, "day"):
                check_question(q, dict(period="all", group="none", rank="none"))
        check_question("Which day sold the most units last week?", dict(period="week", group="day"))
        check_question("Units on the latest Sunday?", dict(period="latest", group="none"))
        check_question("Food sales for each day of the week before last?", dict(period="prior", group="day"))
        both = dict(period="all", group="dayofweek", rank="highest")
        check_question("Do we sell more on Saturday or Sunday?", both)
        self.assertEqual(both["rank"], "none")

    def test_review_findings(self):
        both = dict(period="dates", measure="daily_mean", group="none", start="2015-01-01",
                    end="2015-12-31", start2="2016-01-01", end2="2016-12-31")
        self.assertIn("only that part", note(both))
        small = dict(start2="x", group="none", measure="daily_mean")
        self.assertIn("by 0.29 units per day", verdict(small, [["a", 229.77], ["b", 229.48]]))
        for q, year in (("Christmas 2013 sales?", "2015"), ("Christmas 2013 sales?", "any"),
                        ("Christmas sales?", "2015")):
            with self.subTest(q=q, year=year), self.assertRaisesRegex(ValueError, "year"):
                check_question(q, dict(period="holiday", holiday="Christmas", holiday_year=year))
        check_question("Christmas 2015 sales?", dict(period="holiday", holiday="Christmas", holiday_year="2015"))
        self.assertTrue(names_a_date("Sales on 04.07.15") and names_a_date("Sales on 04-07-15"))

    def test_every_question_scored_correct_is_also_answered_live(self):
        for name in ("queries", "queries_new", "queries_dates"):
            for r in json.loads((self.out/f"{name}.json").read_text(encoding="utf8")):
                if r["correct"]:  # a correct refusal must be refused live in the same words
                    with self.subTest(r["question"]):
                        self.assertEqual(answer_live(r["question"], planner_factory=Planner).get("error"), r.get("error"))

    def test_the_same_holiday_in_two_years_can_be_compared(self):
        plan = dict(period="holiday", holiday="Thanksgiving", holiday_year="any")
        check_question("Did we sell more on Thanksgiving 2014 or 2015?", plan)
        with self.assertRaisesRegex(ValueError, "year"):
            check_question("Thanksgiving 2013 or 2015?", plan)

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

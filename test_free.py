"""Questions the fixed form cannot express: the model writes one SELECT, which runs locked down."""
import unittest

import pandas as pd

from src.query import connect
from src.resolve import resolve, run_sql
from src.sample import ROOT, load


class Writer:
    """Stands in for the model: a fixed form plan and a fixed SQL reply."""
    usd = 0

    def __init__(self, plan=None, sql="SELECT 1 AS value", reading="r", missing="none"):
        self._plan = dict(dict(period="week", measure="unsupported", store="all", category="all",
                               group="none", rank="none"), **(plan or {}))
        self.reply = dict(sql=sql, reading=reading, missing=missing)
        self.asked, self.failed, self.fixed = 0, None, None

    def plan(self, question):
        return dict(self._plan)

    def write_sql(self, question, failed=None):
        self.asked += 1
        self.failed = failed
        return dict(self.reply, sql=self.fixed) if failed and self.fixed else dict(self.reply)


class Free(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load()
        cls.future = pd.read_csv(ROOT / "reports/forecast.csv", parse_dates=["day"])

    def db(self):
        return connect(self.df, self.future)

    def ask(self, question, writer):
        with self.db() as db:
            return resolve(question, writer, db)

    def test_nothing_but_one_select_on_our_tables_runs(self):
        bad = ["SELECT * FROM read_text('app.py')", "SELECT * FROM glob('*')", "SELECT * FROM df",
               "SELECT * FROM 'data/sales.csv'", "COPY (SELECT 1) TO 'o.csv'", "ATTACH 'x.db'",
               "INSTALL httpfs", "SET threads=4", "PRAGMA database_list", "DROP TABLE sales",
               "SELECT 1; SELECT 2", "SELECT getenv('PATH')", "UPDATE sales SET units=0", ""]
        for sql in bad:
            with self.subTest(sql=sql), self.db() as db, self.assertRaises(Exception):
                run_sql(db, sql)
        self.assertFalse((ROOT / "o.csv").exists() or (ROOT / "x.db").exists())

    def test_runaway_queries_are_stopped_and_long_results_cut(self):
        endless = "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM t) SELECT max(n) FROM t"
        with self.db() as db, self.assertRaises(Exception):
            run_sql(db, endless, seconds=1)
        with self.db() as db:
            columns, rows, cut = run_sql(db, "SELECT day FROM sales")
        self.assertEqual((columns, len(rows), cut), (["day"], 100, True))

    def test_the_writer_answers_what_the_form_cannot(self):
        sql = "SELECT store, 100.0*SUM(units) FILTER (age<7)/SUM(units) FILTER (age BETWEEN 7 AND 13)-100 AS pct_growth FROM sales GROUP BY store ORDER BY pct_growth DESC LIMIT 1"
        got = self.ask("Which store grew the most in percent?", Writer(sql=sql, reading="Week on week."))
        self.assertEqual((got["mode"], got["columns"], got["rows"][0][0]), ("sql", ["store", "pct_growth"], "TX_1"))
        self.assertIn("Week on week.", got["note"])

    def test_the_form_still_answers_what_it_can(self):
        writer = Writer(plan=dict(measure="sum"))
        got = self.ask("Units last week?", writer)
        self.assertEqual((got["mode"], got["rows"], writer.asked), ("form", [[85919]], 0))

    def test_shares_counts_and_thresholds_never_go_to_the_form(self):
        for q in ("What share of last week's sales was food?", "How many days did we sell more than 13,000 units?",
                  "Sales two weeks before Thanksgiving 2015?", "Median daily units?", "Sales excluding Texas last week?"):
            with self.subTest(q=q):
                got = self.ask(q, Writer(plan=dict(measure="sum")))
                self.assertEqual(got["mode"], "sql")
        for q in ("Units over the last four weeks?", "How many units did we sell last week?"):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q, Writer(plan=dict(measure="sum"))).get("mode"), "form")

    def test_model_sql_gets_real_dates_and_ready_week_columns(self):
        with self.db() as db:
            columns, rows, _ = run_sql(db, "SELECT day - 1 AS before, week_start, weekday FROM sales WHERE day = DATE '2016-05-22' LIMIT 1")
        self.assertEqual(rows, [["2016-05-21", "2016-05-16", "Sunday"]])

    def test_forecast_dates_rankings_and_causes_are_not_left_to_the_form(self):
        ahead = dict(measure="sum", period="dates", start="2016-05-23", end="2016-05-29")
        for q, plan in (("Which store sells most for May 23 to 29, 2016?", ahead),
                        ("Rank the categories by units last week, from highest to lowest.", dict(measure="sum")),
                        ("What caused the change in food sales?", dict(measure="change"))):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q, Writer(plan=plan))["mode"], "sql")

    def test_a_holiday_the_visitor_did_not_name_is_not_answered_by_the_form(self):
        eid = dict(measure="sum", period="holiday", holiday="Eid al-Fitr")
        self.assertEqual(self.ask("What did we sell on Diwali?", Writer(plan=eid))["mode"], "sql")

    def test_huge_or_nested_cells_are_refused_before_they_reach_python(self):
        for sql in ("SELECT range(1000000)", "SELECT repeat('a', 1000000)", "SELECT {'a': 1}"):
            with self.subTest(sql=sql), self.db() as db, self.assertRaises(ValueError):
                run_sql(db, sql)

    def test_a_very_wide_result_is_refused(self):
        with self.db() as db, self.assertRaises(ValueError):
            run_sql(db, "SELECT " + ", ".join(["1"] * 41))
        with self.db() as db:
            self.assertEqual(len(run_sql(db, "SELECT " + ", ".join(["1"] * 40))[0]), 40)

    def test_a_quantity_is_not_a_year_and_a_partial_year_is_stated(self):
        got = self.ask("How many days sold more than 2020 units last week?", Writer())
        self.assertNotIn("error", got)
        got = self.ask("What share of 2016 sales was food?", Writer())
        self.assertIn("2016-05-22", got["note"])

    def test_second_review_findings(self):
        self.assertNotIn("error", self.ask("Which stores sold more than 2020 Units?", Writer()))
        holiday = dict(measure="sum", period="holiday", holiday="Independence Day")
        self.assertEqual(self.ask("Sales on July 40", Writer(plan=holiday))["mode"], "sql")
        compare = dict(measure="sum", period="dates", start="2016-05-16", end="2016-05-22",
                       start2="2016-05-23", end2="2016-05-29")
        self.assertEqual(self.ask("Compare May 16-22 with May 23-29, 2016.", Writer(plan=compare))["mode"], "sql")

    def test_what_the_planner_could_not_fit_goes_to_the_writer(self):
        got = self.ask("Second best month of 2015?", Writer(plan=dict(measure="sum", left_out="second best")))
        self.assertEqual(got["mode"], "sql")
        got = self.ask("Units last week?", Writer(plan=dict(measure="sum", left_out="")))
        self.assertEqual((got["mode"], got["rows"], "left_out" in got["plan"]), ("form", [[85919]], False))

    def test_a_query_that_does_not_run_is_rewritten_once(self):
        writer = Writer(sql="SELECT nothing FROM sales")
        writer.fixed = "SELECT 5 AS value"
        got = self.ask("Anything?", writer)
        self.assertEqual((got["rows"], writer.asked), ([[5]], 2))
        self.assertIn("nothing", writer.failed)
        writer = Writer(sql="SELECT nothing FROM sales")
        self.assertIn("error", self.ask("Anything?", writer))
        self.assertEqual(writer.asked, 2)
        writer = Writer(sql="DROP TABLE sales")  # refused by us, so never sent back
        self.ask("Anything?", writer)
        self.assertEqual(writer.asked, 1)

    def test_the_saved_plan_replays_the_same_route(self):
        got = self.ask("Second best month?", Writer(plan=dict(measure="sum", left_out="second best")))
        self.assertEqual((got["left_out"], "left_out" in got["plan"]), ("second best", False))

    def test_the_writer_is_told_the_calendar_dates_of_each_week(self):
        from src.agent import SQL_PROMPT
        for text in ("2016-05-16 to 2016-05-22", "2016-05-09 to 2016-05-15", "2016-04-25 to 2016-05-22"):
            self.assertIn(text, SQL_PROMPT)

    def test_a_why_question_shows_the_change_and_says_there_is_no_reason(self):
        got = self.ask("Why did sales drop?", Writer(plan=dict(measure="change"), missing="cause"))
        self.assertEqual(got["mode"], "sql")
        self.assertIn("reason", got["note"])

    def test_missing_data_is_refused_in_our_own_words(self):
        for missing, word in (("stock", "stock"), ("price", "price"), ("product", "product")):
            got = self.ask("How much do we have?", Writer(missing=missing, sql=""))
            self.assertIn(word, got["error"])
            self.assertIsNone(got.get("sql"))

    def test_years_are_never_guessed(self):
        for question, plan in (("Growth from March to April?", None),
                               ("Which store grew most in March?", dict(measure="sum")),
                               ("Growth in March 2019?", None)):
            with self.subTest(question=question):
                writer = Writer(plan=plan)
                got = self.ask(question, writer)
                self.assertIn("error", got)
                self.assertEqual(writer.asked, 0)

    def test_an_empty_result_is_not_shown_as_zero(self):
        for sql in ("SELECT SUM(units) FROM sales WHERE age < 0", "SELECT units FROM sales WHERE age < 0"):
            got = self.ask("Days above a million?", Writer(sql=sql))
            self.assertIn("No matching", got["error"])

    def test_a_broken_query_does_not_show_database_messages(self):
        got = self.ask("Anything?", Writer(sql="SELECT * FROM read_text('C:/secret')"))
        self.assertNotIn("secret", got["error"])


if __name__ == "__main__":
    unittest.main()

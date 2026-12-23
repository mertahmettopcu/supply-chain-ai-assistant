"""Turn the date part of a query plan into the days it covers in the data."""
import csv
import re
from datetime import date, timedelta

from .sample import ROOT

FIRST, LAST = date(2014, 5, 26), date(2016, 5, 22)
DEFAULTS = dict(start="", end="", start2="", end2="", holiday="none", holiday_year="any",
                holiday_window="day", on_day="any")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BY_WEEKDAY = ("dayofweek", "weekpart")
HOLIDAYS, STATES = {}, {}
with open(ROOT / "data/holidays.csv", newline="", encoding="utf8") as file:
    for row in csv.DictReader(file):
        HOLIDAYS.setdefault(row["name"], []).append(date.fromisoformat(row["date"]))
        STATES[row["name"]] = row["state_holiday_in"]
COVERS = f"The data covers {FIRST} to {LAST}"


class Refuse(ValueError):
    """A deliberate no: model-written SQL must not be used to get around it."""


def check_question(question, plan):
    """Refuse a plan the model is known to get wrong on a real question. It may also drop a
    rank: "Saturday or Sunday?" needs both days, not only the winner."""
    named = {d for d in DAYS if re.search(rf"\b{d}s?\b", question, re.IGNORECASE)}
    general = re.search(r"\bweekdays?\b|\bweekends?\b|day of (?:the )?week(?!\s+before)", question, re.IGNORECASE)
    uses_days = plan.get("on_day", "any") != "any" or plan.get("group") in BY_WEEKDAY
    # "the latest Sunday", "Black Friday" and written dates name one day, not a weekday pattern
    single = plan.get("period") in ("latest", "holiday") or (
        plan.get("period") == "dates" and plan.get("start") == plan.get("end"))
    # next week has each weekday once, so single forecast days already answer it
    uses_days = uses_days or plan.get("period") == "next" and plan.get("group") == "day"
    if (general or named) and not uses_days and not single and plan.get("measure") != "unsupported":
        raise ValueError("I couldn't match the day of the week in your question. Try: which day "
                         "of the week sells the most?")
    last_day = DAYS[LAST.weekday()]
    if named and plan.get("period") == "latest" and plan.get("on_day", "any") == "any" and named != {last_day}:
        raise ValueError(f"The latest day in the data is a {last_day}. Ask for the last week's "
                         "day instead.")
    if named and plan.get("on_day", "any") != "any" and named != {plan["on_day"]}:
        raise ValueError("I couldn't match the day of the week in your question. Ask about one "
                         "day, or which day of the week sells the most.")
    if len(named) > 1 and plan.get("group") == "dayofweek":
        plan["rank"] = "none"
    _check_year(question, plan)


def check_days(plan, measure):
    """Days of the week occur unequally often in a range, so they are compared on averages."""
    weekly = plan["group"] in BY_WEEKDAY
    if weekly and (plan["period"] == "holiday" or plan["start2"]):
        raise ValueError("I can rank days of the week for one range of dates, not for holidays "
                         "or two periods.")
    if plan["on_day"] != "any" and (plan["period"] == "holiday" or plan["group"] == "month"):
        raise ValueError("I can't pick a day of the week within holidays or month rankings.")
    return "daily_mean" if weekly and measure == "sum" else measure


def _check_year(question, plan):
    """The model sometimes fills in a year nobody wrote, so calendar dates must come from the question."""
    written = set(re.findall(r"\b(?:19|20)\d\d\b", question))
    if plan.get("period") == "holiday":
        year = plan.get("holiday_year", "any")
        allowed = [set(), {str(d.year) for d in HOLIDAYS.get(plan.get("holiday"), [])}]
        if written not in (allowed if year == "any" else [{year}]):
            raise Refuse(f"Please ask about one year the data has. {COVERS}.")
    if plan.get("period") != "dates":
        return
    planned = [plan.get(k, "") for k in ("start", "end", "start2", "end2")]
    # "since June 2015" runs to the last day of data, whose year need not be written
    needed = {d[:4] for d in planned if d and d not in (str(FIRST), str(LAST))}
    if not needed <= written:
        raise Refuse("Which dates? Please include the year, for example March 2015.")


def _dates(start, end):
    if not start or not end:
        raise Refuse("Which dates? Please include the year, for example March 2015.")
    try:
        start, end = date.fromisoformat(start), date.fromisoformat(end)
    except (TypeError, ValueError):
        raise ValueError("I couldn't read those dates.") from None
    if end < start:
        raise Refuse("The end date is before the start date.")
    return start, end


def _requested(plan):
    """The day ranges the plan asks for, before trimming to the data."""
    if plan["period"] == "all":
        return [(FIRST, LAST)]
    if plan["period"] == "dates":
        ranges = [_dates(plan["start"], plan["end"])]
        if plan["start2"] or plan["end2"]:
            ranges.append(_dates(plan["start2"], plan["end2"]))
        return ranges
    days = [d for d in HOLIDAYS.get(plan["holiday"], [])
            if plan["holiday_year"] in ("any", str(d.year))]
    if not days:
        raise Refuse(f"{COVERS}, and it has no such holiday in that time.")
    if plan["holiday_window"] == "days_before":
        return [(d - timedelta(days=7), d - timedelta(days=1)) for d in days]
    return [(d, d) for d in days]


def _whole_months(start, end):
    """Trim a range to complete months, so a month with a few days of data is never ranked."""
    if start.day != 1:
        start = (start.replace(day=1) + timedelta(days=32)).replace(day=1)
    if (end + timedelta(days=1)).day != 1:
        end = end.replace(day=1) - timedelta(days=1)
    return start, end


def spans(plan):
    """Inclusive (start, end) ranges inside the data, or None for the relative windows."""
    plan = {**DEFAULTS, **plan}
    monthly = plan.get("group") == "month"
    stray = (plan["period"] != "dates" and any(plan[k] for k in ("start", "end", "start2", "end2"))
             or plan["period"] != "holiday" and plan["holiday"] != "none")
    if stray:
        raise ValueError("I couldn't match that date to a time window.")
    if monthly and plan["period"] not in ("all", "dates"):
        raise ValueError("I can only compare months over all the data or a range of dates.")
    if plan["period"] not in ("dates", "holiday") and not monthly:
        return None
    asked = _requested(plan)
    inside = [(max(a, FIRST), min(b, LAST)) for a, b in asked if b >= FIRST and a <= LAST]
    compared = bool(plan["start2"])
    if not inside or compared and len(inside) < len(asked):
        raise Refuse(f"{COVERS}, so I have nothing for that time.")
    if compared and monthly:
        raise ValueError("I can't compare two periods month by month.")
    if compared and plan.get("measure") != "daily_mean" and inside != asked:
        raise Refuse(f"{COVERS}, so those two totals would not cover the same time. Ask for "
                         "units per day, or for dates that are fully in the data.")
    if monthly:
        inside = [r for r in (_whole_months(*r) for r in inside) if r[0] <= r[1]]
        if not inside:
            raise Refuse("There is no complete month in that time.")
    return inside


def verdict(plan, rows):
    """Which of two compared periods is higher, worked out here and not by the model."""
    if not plan["start2"] or plan.get("group") != "none" or not rows or len(rows) != 2:
        return ""
    unit = "units per day" if plan.get("measure") == "daily_mean" else "units"
    low, high = sorted(rows, key=lambda r: r[-1])
    if low[-1] == high[-1]:
        return "Both periods are the same."
    digits = 2 if plan.get("measure") == "daily_mean" else 0
    return f"{high[0]} was higher by {high[-1] - low[-1]:,.{digits}f} {unit} than {low[0]}."


def note(plan, rows=None):
    """What a reader must know to trust a dated answer; empty for other questions."""
    plan = {**DEFAULTS, **plan}
    ranges = spans(plan)
    days = []
    if plan.get("group") in BY_WEEKDAY and plan.get("measure") != "change" and plan["period"] != "next":
        days.append("These are average units per day, so a day that occurs more often does not win.")
    averaged = (plan.get("group") in BY_WEEKDAY and plan.get("measure") != "change"
                or plan.get("measure") == "daily_mean" and plan["on_day"] != "any")
    # mention Christmas only when the days asked about contain one; recent weeks never do
    looked_at = ranges or ([(FIRST, LAST)] if plan["period"] == "all" else [])
    if averaged and any(a <= date(y, 12, 25) <= b for a, b in looked_at for y in range(a.year, b.year + 1)):
        days.append("25 December is left out, because the stores were closed.")
    if not ranges:
        return " ".join(days)
    parts = ["Days used: " + ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in ranges) + "."]
    if plan.get("group") == "month":
        parts.append("Only complete months are counted, because May 2014 and May 2016 are partly missing.")
    elif plan["period"] == "dates" and any(a < FIRST or b > LAST for a, b in _requested(plan)):
        parts.append(f"{COVERS}, so only that part is counted.")
    if any(a <= date(y, 12, 25) <= b and (b - a).days < 7 for a, b in ranges for y in (a.year,)):
        parts.append("The stores were closed on 25 December: almost no sales are recorded.")
    states = STATES.get(plan["holiday"], "").split()
    if states:
        parts.append(f"{plan['holiday']} is a state holiday in {', '.join(states)}. "
                     "All three stores are counted unless you name one.")
    if rows is not None and verdict(plan, rows):
        parts.insert(0, verdict(plan, rows))
    return " ".join(parts + days)

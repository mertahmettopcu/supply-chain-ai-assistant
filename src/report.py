import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .forecast import MODELS, KEYS, LABELS
from .sample import ROOT


def plot(audit, path, stats):
    """Weekly WAPE of every method at every backtest origin."""
    week = audit.groupby(["origin", *KEYS])[["units", *MODELS]].sum().groupby(level=0)
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    starts = sorted(audit.origin.unique())
    x = range(len(starts))
    ax.axvspan(-.5, stats["selection_weeks"] - .5, color="#f2f3f0")
    ax.text(.1, .97, "Range set", transform=ax.get_xaxis_transform(), va="top", color="#77847f", fontsize=9)
    ax.text(stats["selection_weeks"] - .3, .97, "Latest test weeks", transform=ax.get_xaxis_transform(), va="top",
            color="#0b6e78", fontsize=9, weight="bold")
    styles = {"Seasonal": ("#a9b4b1", "-"), "WeekdayAvg": ("#c2711a", "-"), "XGBoost": ("#0b6e78", "-")}
    for name in MODELS:
        pct = 100 * week.apply(lambda g: (g[name] - g.units).abs().sum() / g.units.sum())
        color, style = styles[name]
        ax.plot(list(x), pct.values, style, color=color, lw=2, marker="o", ms=3.5, label=LABELS[name])
    ax.set_xticks(list(x)[::2], [(pd.Timestamp(s) + pd.Timedelta(days=1)).strftime("%d %b") for s in starts][::2])
    ax.set_ylabel("Weekly WAPE (%)")
    ax.set_title("Weekly forecast error by week", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, None)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def weekly(df, future, stats):
    recent = df[df.day > df.day.max()-pd.Timedelta(days=7)]
    prior = df[df.day.between(df.day.max()-pd.Timedelta(days=13),
                              df.day.max()-pd.Timedelta(days=7))]
    comparison = pd.concat([x.groupby(KEYS).units.sum() for x in (recent, future)], axis=1)
    comparison.columns = ["recent", "forecast"]
    comparison["change"] = comparison.forecast-comparison.recent
    comparison = comparison.sort_values("change", ascending=False)
    (store, cat), top = next(iter(comparison.iterrows()))
    action = "increase" if top.change > 0 else "smallest decline"
    start, end = future.day.min().date(), future.day.max().date()
    direction = "below" if future.units.sum() < recent.units.sum() else "above"
    summary = (f"{LABELS[stats['chosen']]} projects {future.units.sum():,} units for {start} to {end}. "
               f"That is {abs(future.units.sum()/recent.units.sum()-1):.1%} {direction} the latest week.")
    decision = (f"Largest projected {action}: {cat.lower()} at {store}, {top.change:+,} units "
                "against last week. Review stock on hand and inbound shipments before "
                "adjusting replenishment.")
    pair = next(r for r in stats["series"] if r["store"] == store and r["category"] == cat)
    if abs(top.change) < pair[stats["chosen"]]["weekly"] * top.recent:
        decision += " The change is smaller than this pair's average weekly forecast error, so treat it as noise."
    lines = [f"# Weekly sales outlook | {df.day.max().date()}", summary, decision,
             f"Observed sales moved from {prior.units.sum():,} to {recent.units.sum():,} units "
             f"({recent.units.sum()/prior.units.sum()-1:+.1%}).",
             "## Allocation review",
             "| Store | Category | Last week | Forecast | Change |\n|---|---|---:|---:|---:|"]
    table = [f"| {s} | {c} | {v.recent:,} | {v.forecast:,} | {v.change:+,} |"
             for (s,c), v in comparison.iterrows()]
    lines[-1] += "\n" + "\n".join(table)
    lines.extend(["## Reliability",
                  "One-year test: " + ", ".join(f"{LABELS[name]} {v['weekly_WAPE']:.2%}"
                                                for name, v in stats['year']['scores'].items()) + " weekly WAPE.",
                  *[f"{LABELS[name]}: {v['weekly_WAPE']:.2%} weekly WAPE and "
                  f"{v['WAPE']:.2%} daily WAPE over the latest {stats['holdout_weeks']} weeks."
                  for name, v in stats['holdout'].items()],
                  "This historical simulation covers sampled stores only. Lost sales and stock "
                  "levels are unknown. Do not treat the forecast as a purchase order."])
    return "\n\n".join(lines), summary, decision


def publish(out, df, audit, year, future, stats, records, new_records, date_records, free_records, agent):
    plot(audit, out / "error.png", stats)
    report, summary, decision = weekly(df, future, stats)
    (out / "weekly.md").write_text(report, encoding="utf8")
    audit.to_csv(out / "backtest.csv", index=False)
    year.to_csv(out / "backtest_year.csv", index=False)
    future.to_csv(out / "forecast.csv", index=False)
    misses = [r for r in records if not r["correct"]]
    n = len(records)
    good = n - len(misses)
    stats.update(correct=good, total=n, accuracy=good/n, source=agent.source,
                 usd=agent.usd if agent.live else None, summary=summary, decision=decision)
    declines = [r for r in new_records if r["expected"]["measure"] == "unsupported"]
    answerable = [r for r in new_records if r not in declines]
    stats["new_questions"] = dict(
        total=len(new_records), correct=sum(r["correct"] for r in new_records),
        answerable=len(answerable), answered=sum(r["correct"] for r in answerable),
        out_of_scope=len(declines), declined=sum(r["correct"] for r in declines))
    stats["date_questions"] = dict(total=len(date_records), correct=sum(r["correct"] for r in date_records))
    can = [r for r in free_records if r["answerable"]]
    cannot = [r for r in free_records if not r["answerable"]]
    stats["free_questions"] = dict(
        total=len(free_records), answerable=len(can), right=sum(r["correct"] for r in can),
        wrong_shown=sum(not r["correct"] and not r["error"] for r in can),
        refused_wrongly=sum(bool(r["error"]) for r in can), by_sql=sum(r["mode"] == "sql" for r in can),
        out_of_scope=len(cannot), declined=sum(r["correct"] for r in cannot))
    for name, value in [("queries_free", free_records), ("metrics", stats), ("queries", records), ("queries_new", new_records),
                        ("queries_dates", date_records)]:
        (out / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf8")
    failures = ["# Question failures", agent.source]
    for r in misses:
        failures.extend(["## " + r["question"], r["error"],
                         f"Expected {r['expected']}. Returned {r['actual']}."]
                         + ([f"```sql\n{r['sql']}\n```"] if r["sql"] else []))
    if not misses:
        failures.append("All benchmark answers matched.")
    new_misses = [r for r in new_records if not r["correct"]]
    failures.append("# Misses on the new questions")
    for r in new_misses:
        failures.extend(["## " + r["question"], f"Expected plan {r['expected']}. Model plan {r['plan']}."])
    if not new_misses:
        failures.append("None.")
    failures.append("# Misses on the date and holiday questions")
    date_misses = [r for r in date_records if not r["correct"]]
    for r in date_misses:
        failures.extend(["## " + r["question"], f"Expected {r['expected']}. Model plan {r['plan']}."])
    if not date_misses:
        failures.append("None.")
    (out / "failures.md").write_text("\n\n".join(failures), encoding="utf8")
    if agent.live:
        status = f"The live run over all four question sets cost about USD {agent.usd:.4f}."
    elif agent.meta:
        status = f"The live run over all four question sets cost about USD {agent.meta['usd']:.4f}."
    else:
        status = "This tests the saved plans and SQL execution. Live translation accuracy is unknown."
    template = (ROOT / "src/readme.md.in").read_text(encoding="utf8")
    return template.format(**stats, failed=len(misses), status=status, size=len(df),
                           days=df.day.nunique(), stores=df.store.nunique(),
                           cats=df.category.nunique(), start=df.day.min().date(),
                           cf=stats["check_first"], cfa=stats["check_first_by"]["WeekdayAvg"], iv=stats["interval"], ww=stats["weekly_wins"],
                           nq=stats["new_questions"], fq=stats["free_questions"], dq=stats["date_questions"], ea=stats["earlier"])

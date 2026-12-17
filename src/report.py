import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .forecast import MODELS, KEYS
from .sample import ROOT


def plot(audit, path):
    cut = audit.origin.unique()[4]
    test = audit[audit.origin >= cut].copy()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    positions = range(4)
    for name, offset, color in zip(MODELS, [-.19, .19], ["#8a9eb8", "#087b72"]):
        test["error"] = (test.units - test[name]).abs()
        weekly = test.groupby("origin")[["error", "units"]].sum()
        pct = 100 * weekly.error / weekly.units
        bars = ax.bar([i + offset for i in positions], pct, .36, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(list(positions), (weekly.index + pd.Timedelta(days=1)).strftime("%d %b"))
    ax.set_xlabel("Week starting in 2016")
    ax.set_title("Weekly forecast error  |  WAPE", loc="left", weight="bold")
    ax.set_ylim(0, ax.get_ylim()[1]*1.28)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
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
    summary = (f"{stats['chosen']} projects {future.units.sum():,} units for {start} to {end}. "
               f"That is {abs(future.units.sum()/recent.units.sum()-1):.1%} {direction} the latest week.")
    decision = (f"Check {cat.lower()} at {store} first. The largest projected {action} "
                f"is {top.change:+,} units against last week. "
                "Compare available stock and inbound shipments before changing orders.")
    lines = [f"# Weekly sales outlook | {df.day.max().date()}", summary, decision,
             f"Observed sales moved from {prior.units.sum():,} to {recent.units.sum():,} units "
             f"({recent.units.sum()/prior.units.sum()-1:+.1%}).",
             "## Allocation review",
             "| Store | Category | Last week | Forecast | Change |\n|---|---|---:|---:|---:|"]
    table = [f"| {s} | {c} | {v.recent:,} | {v.forecast:,} | {v.change:+,} |"
             for (s,c), v in comparison.iterrows()]
    lines[-1] += "\n" + "\n".join(table)
    lines.extend(["## Reliability", *[f"{name} recorded {v['WAPE']:.2%} WAPE and "
                  f"{v['MAE']:.2f} units MAE on the holdout." for name,v in stats['holdout'].items()],
                  "This historical simulation covers sampled stores only. Lost sales and stock "
                  "levels are unknown. Do not treat the forecast as a purchase order."])
    return "\n\n".join(lines), summary, decision


def publish(out, df, audit, future, stats, records, agent):
    plot(audit, out / "error.png")
    report, summary, decision = weekly(df, future, stats)
    (out / "weekly.md").write_text(report, encoding="utf8")
    audit.to_csv(out / "backtest.csv", index=False)
    future.to_csv(out / "forecast.csv", index=False)
    misses = [r for r in records if not r["correct"]]
    n = len(records)
    good = n - len(misses)
    stats.update(correct=good, total=n, accuracy=good/n, source=agent.source,
                 usd=agent.usd if agent.live else None, summary=summary, decision=decision)
    for name, value in [("metrics", stats), ("queries", records)]:
        (out / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf8")
    failures = ["# Question failures", agent.source]
    for r in misses:
        failures.extend(["## " + r["question"], r["error"],
                         f"Expected {r['expected']}. Returned {r['actual']}."]
                         + ([f"```sql\n{r['sql']}\n```"] if r["sql"] else []))
    if not misses:
        failures.append("All benchmark answers matched.")
    (out / "failures.md").write_text("\n\n".join(failures), encoding="utf8")
    if agent.live:
        status = f"The live run cost about USD {agent.usd:.4f}."
    elif agent.meta:
        status = f"The live run cost about USD {agent.meta['usd']:.4f}."
    else:
        status = "This tests the saved plans and SQL execution. Live translation accuracy is unknown."
    template = (ROOT / "src/readme.md.in").read_text(encoding="utf8")
    return template.format(**stats, failed=len(misses), status=status, size=len(df),
                           days=df.day.nunique(), stores=df.store.nunique(),
                           cats=df.category.nunique(), start=df.day.min().date(),
                           change=stats["holdout"]["Seasonal"]["WAPE"] -
                                  stats["holdout"]["XGBoost"]["WAPE"])

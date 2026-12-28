"""Where is demand going, and where does it stay unanswered? Every number here uses only what was known at the end of its quarter."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .topics import QUESTIONS

START, END = "2019-01-01", "2026-01-01"                       # whole quarters only
LAST, BEFORE = ("2025-03-01", "2026-03-01"), ("2024-03-01", "2025-03-01")   # each ends 30 days before its own dump does


def quarters(d=None) -> pd.DataFrame:
    """Topic and quarter: questions, share, and how many had no answer after 30 days. Answers that came later do not count, so old and new quarters compare fairly."""
    d = d or duckdb.connect()
    return d.sql(f"""
        with a as (select site, question, min(created) first_answer from read_parquet('data/answers_*.parquet') group by all),
        q as (select q.site, q.id, date_trunc('quarter', q.created::timestamp)::date as quarter, q.created::timestamp c, a.first_answer::timestamp f, views
              from {QUESTIONS} q left join a on a.site = q.site and a.question = q.id where q.created >= '{START}' and q.created < '{END}')
        select *, questions / sum(questions) over (partition by quarter) share from (
          select t.topic, t.name, quarter, count(*) questions, count(*) filter (f is null or f > c + interval 30 day) unmet, sum(views) as views
          from q join read_parquet('data/topics.parquet') t using (site, id) group by all) order by 1, 3""").df()


def backtest(q: pd.DataFrame, first_test="2023-01-01") -> dict:
    """Forecast each topic's share one quarter ahead with simple rules. The error is in percentage points of all questions."""
    p = q.pivot_table(index="quarter", columns="topic", values="share", fill_value=0).sort_index()
    v, days = p.to_numpy(), pd.to_datetime(p.index)
    err = {}
    for i in range(len(v)):
        if days[i] < pd.Timestamp(first_test):
            continue
        past = v[:i]
        smooth = past[0]
        for row in past[1:]:
            smooth = .4 * row + .6 * smooth
        slope = np.polyfit(np.arange(6), past[-6:], 1)
        guess = {"same as last quarter": past[-1], "average of 4 quarters": past[-4:].mean(0), "smoothed": smooth, "trend of 6 quarters": np.clip(slope[0] * 6 + slope[1], 0, None), "same quarter last year": past[-4]}
        for k, g in guess.items():
            err.setdefault(k, []).append(np.abs(g - v[i]).mean() * 100)
    return {k: round(float(np.mean(e)), 3) for k, e in sorted(err.items(), key=lambda x: np.mean(x[1]))}


def persistence(q: pd.DataFrame, first="2023-01-01") -> dict:
    """Does a topic that is badly served this half year stay badly served in the next?"""
    q = q[pd.to_datetime(q.quarter) >= first].copy()
    q["half"] = pd.PeriodIndex(q.quarter, freq="Q").map(lambda x: f"{x.year}-{1 if x.quarter < 3 else 2}")
    h = q.groupby(["half", "topic"])[["questions", "unmet"]].sum()
    h["rate"] = h.unmet / h.questions
    r = h[h.questions >= 15].rate.unstack("half")
    return {f"{a} to {b}": round(float(spearmanr(r[a], r[b], nan_policy="omit").statistic), 2) for a, b in zip(r.columns, r.columns[1:])}


def year(period, folder="data") -> pd.DataFrame:
    """One year of questions by topic. A question is unmet if it had no answer after 30 days."""
    return duckdb.sql(f"""
        with a as (select site, question, min(created::timestamp) f from read_parquet('{folder}/answers_*.parquet') group by all)
        select t.topic, t.name, count(*) questions, count(*) filter (f is null or f > created::timestamp + interval 30 day) unmet, sum(views) as views
        from read_parquet('{folder}/questions_*.parquet') q left join a on a.site = q.site and a.question = q.id join read_parquet('data/topics.parquet') t on t.site = q.site and t.id = q.id
        where created >= '{period[0]}' and created < '{period[1]}' group by all""").df()


def same_mix() -> float:
    """Last year's unmet rate if the sites had the same weight as the year before."""
    parts = []
    for folder, (a, b) in (("data", LAST), ("data/2025", BEFORE)):
        parts.append(duckdb.sql(f"""with a as (select site, question, min(created::timestamp) f from read_parquet('{folder}/answers_*.parquet') group by all)
            select q.site, count(*) n, avg((f is null or f > q.created::timestamp + interval 30 day)::int) u from read_parquet('{folder}/questions_*.parquet') q
            left join a on a.site = q.site and a.question = q.id where q.created >= '{a}' and q.created < '{b}' group by 1""").df().set_index("site"))
    last, before = parts
    if set(last.index) != set(before.index):
        raise ValueError("the two dumps do not cover the same sites")
    return float((last.u * before.n / before.n.sum()).sum())


def rate(t) -> float:
    return float(t.unmet.sum() / t.questions.sum())


def now(last, before) -> pd.DataFrame:
    """The last year against the year before, both as they looked one month after they ended."""
    t = last.merge(before[["topic", "questions", "unmet"]], on="topic", how="left", suffixes=("", "_before")).fillna({"questions_before": 0, "unmet_before": 0})
    n, n0 = t.questions.sum(), t.questions_before.sum()
    t["share"], t["share_before"] = t.questions / n, t.questions_before / n0
    t["unmet_rate"], t["unmet_rate_before"] = t.unmet / t.questions, t.unmet_before / t.questions_before
    prior = 20                                                # small topics are pulled toward the average rate
    t["unmet_fair"] = (t.unmet + prior * rate(last)) / (t.questions + prior)
    t["change_z"] = (t.share - t.share_before) / np.sqrt(t.share * (1 - t.share) / n + t.share_before * (1 - t.share_before) / n0)
    t["gap"] = t.share * t.unmet_fair * 1000                  # open questions per 1,000 asked
    return t.sort_values("gap", ascending=False)


def main():
    q = quarters()
    q.to_parquet("data/quarters.parquet")
    last, before, survivors = year(LAST), year(BEFORE, "data/2025"), year(BEFORE)
    t = now(last, before)
    t.to_parquet("data/now.parquet")
    d = rate(last) - rate(before)
    se = np.sqrt(sum(rate(x) * (1 - rate(x)) / x.questions.sum() for x in (last, before)))
    out = dict(forecast_error=backtest(q), gap_stays=persistence(q), questions_last_year=int(last.questions.sum()), questions_year_before=int(before.questions.sum()),
               unmet_last_year=round(rate(last), 3), unmet_year_before=round(rate(before), 3), change=[round(float(x), 3) for x in (d, d - 1.96 * se, d + 1.96 * se)],
               unmet_last_year_same_site_mix=round(same_mix(), 3),
               year_before_in_the_new_dump=dict(questions=int(survivors.questions.sum()), unmet=round(rate(survivors), 3)))
    Path("results/demand.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(t[["name", "questions", "questions_before", "share", "share_before", "change_z", "unmet_rate", "unmet_rate_before", "gap"]].head(16).round(3).to_string())


if __name__ == "__main__":
    main()

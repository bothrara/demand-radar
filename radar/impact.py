"""What makes an answer valued? Answers to the same question are compared with each other, so the topic and its audience cannot explain the difference."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import statsmodels.api as sm

FEATURES = dict(log_words="Twice as long", code="Has a code block", has_link="Links to a source", has_list="Has a list", has_image="Has a picture", has_heading="Has headings", has_quote="Quotes something")


def table():
    """One row per answer. The outcome is whether it has the highest score under its question, so effects are percentage points. Writer skill is the mean score of the writer's other answers, order is the place in the queue."""
    return duckdb.sql("""
        with a as (select *, asinh(score) s, (score = max(score) over (partition by site, question))::int y, count(*) over (partition by site, question) n from read_parquet('data/answers_*.parquet') where user is not null and created < '2025-12-01')
        select site || question as q, site || user as writer, y, log2(words + 1) log_words, code::int code, (links > 0)::int has_link, (lists > 0)::int has_list, (images > 0)::int has_image,
          (heads > 0)::int has_heading, (quotes > 0)::int has_quote, row_number() over (partition by site, question order by created, id) as place,
          (sum(s) over w - s) / nullif(count(*) over w - 1, 0) skill, count(*) over w - 1 as others
        from a where n between 2 and 30 window w as (partition by site, user)""").df()


def effects(t, within: bool):
    t = t[t.others >= 3].copy()
    for k in range(2, 6):
        t[f"place{k}"] = ((t.place == k) if k < 5 else (t.place >= 5)).astype(int)
    x = [*FEATURES] + (["skill"] + [f"place{k}" for k in range(2, 6)] if within else [])
    if within:
        t = t[t.groupby("q").y.transform("size") > 1]
        z = t[["y", *x]] - t.groupby("q")[["y", *x]].transform("mean")
        fit = sm.OLS(z.y, z[x]).fit(cov_type="cluster", cov_kwds=dict(groups=t.q.astype("category").cat.codes))
    else:
        fit = sm.OLS(t.y, sm.add_constant(t[x].astype(float))).fit(cov_type="HC1")
    return {k: dict(effect=round(float(fit.params[k]) * 100, 1), low=round(float(fit.conf_int().loc[k, 0]) * 100, 1), high=round(float(fit.conf_int().loc[k, 1]) * 100, 1)) for k in x if k != "const"}, len(t)


def main():
    t = table()
    plain, n0 = effects(t, False)
    fair, n1 = effects(t, True)
    out = dict(answers=n1, plain=plain, same_question=fair)
    Path("results/impact.json").write_text(json.dumps(out, indent=1))
    for k in fair:
        print(f"{k:12} plain {plain.get(k, {}).get('effect')}  same question {fair[k]}")
    print(n0, n1)


if __name__ == "__main__":
    main()

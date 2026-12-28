"""What kind of help does a question want? A model reads a sample, and a second, stronger model reads part of it again."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .llm import ask, last_json
from .topics import QUESTIONS

KINDS = ["do", "fix", "understand", "decide"]
PERIODS = {"before": ("2021-12-01", "2022-12-01"), "after": ("2025-04-01", "2026-04-01")}      # one year each, around the arrival of ChatGPT on 30 November 2022
GUIDE = """You sort questions that IT professionals asked online by the kind of help they want:
do: how to carry out a concrete task
fix: something does not work or gives a strange result, and they want the cause or the repair
understand: they want an explanation of a concept, a term, a paper or how something works
decide: they want judgment: which option, is this a good idea, what is good practice, how others handle it, what to expect
Pick the one that fits best. Answer with one JSON object that maps each number to its kind."""


def label(rows, model, size=20) -> dict:
    parts = [rows[i:i + size] for i in range(0, len(rows), size)]

    def one(p):
        text = "\n\n".join(f"{n}. {r['title']}\n{r['text'][:400]}" for n, r in enumerate(p, 1))
        for _ in range(3):
            a = last_json(ask(GUIDE, text, model))
            if all(a.get(str(n)) in KINDS for n in range(1, len(p) + 1)):
                return {(r["site"], r["id"]): a[str(n)] for n, r in enumerate(p, 1)}
        raise ValueError("labels missing")
    with ThreadPoolExecutor(8) as ex:
        return {k: v for m in ex.map(one, parts) for k, v in m.items()}


def main(per_site=150):
    d = duckdb.connect()
    d.sql("select setseed(0.4)")
    s = pd.concat(d.sql(f"""select site, id, title, text, '{p}' as period from {QUESTIONS} where created >= '{a}' and created < '{b}'
        qualify row_number() over (partition by site order by hash(site || id)) <= {per_site}""").df() for p, (a, b) in PERIODS.items())
    rows = s.sample(frac=1, random_state=0).to_dict("records")   # mixed, so the model cannot tell the periods apart by their place
    first = label(rows, "claude-haiku-4-5")
    again = label(rows[:400], "claude-sonnet-5-6")
    s["kind"] = [first[(a, b)] for a, b in zip(s.site, s.id)]
    s[["site", "id", "period", "kind"]].to_parquet("data/intent.parquet")
    a, b = [first[k] for k in again], list(again.values())
    out = dict(sample=len(s), checked=len(b), agreement=round(sum(x == y for x, y in zip(a, b)) / len(b), 3), kappa=round(cohen_kappa_score(a, b), 3), table=confusion_matrix(a, b, labels=KINDS).tolist())
    Path("results/intent_check.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()

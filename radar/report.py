"""Writes the two things a manager opens: an Excel workbook with live formulas and a short PowerPoint."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import DataBarRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .intent import KINDS, PERIODS
from .topics import QUESTIONS

WORDS = dict(do="How do I do this?", fix="Why does this fail?", understand="How does this work?", decide="Which way is right for us?")


def kinds(draws=2000, seed=0) -> dict:
    """Questions per kind of help in each period. The sample took the same number from every site, so each site is weighted by its real size."""
    s = duckdb.sql("select * from 'data/intent.parquet'").df()
    size = {p: duckdb.sql(f"select site, count(*) n from {QUESTIONS} where created >= '{a}' and created < '{b}' group by 1").df().set_index("site").n for p, (a, b) in PERIODS.items()}
    r, out = np.random.default_rng(seed), {}
    total = {}
    for p in PERIODS:
        t = np.zeros((draws + 1, len(KINDS)))
        for site, g in s[s.period == p].groupby("site"):
            c = np.array([(g.kind == k).sum() for k in KINDS])
            n = size[p][site]
            t[0] += n * c / c.sum()
            left = 1 - c.sum() / n                            # small sites were read completely, so they add no sampling error
            t[1:] += n * (c / c.sum() + np.sqrt(left) * (r.multinomial(c.sum(), c / c.sum(), draws) / c.sum() - c / c.sum()))
        total[p] = t
    for i, k in enumerate(KINDS):
        ratio = total["after"][:, i] / total["before"][:, i] - 1
        share = {p: total[p][:, i] / total[p].sum(1) for p in PERIODS}
        d = share["after"] - share["before"]
        out[k] = dict(before=int(total["before"][0, i]), after=int(total["after"][0, i]), change=round(float(ratio[0]), 3), low=round(float(np.quantile(ratio[1:], .025)), 3), high=round(float(np.quantile(ratio[1:], .975)), 3),
                      share_before=round(float(share["before"][0]), 3), share_after=round(float(share["after"][0]), 3), share_change=[round(float(x), 3) for x in (d[0], *np.quantile(d[1:], [.025, .975]))])
    un = duckdb.sql(f"""with a as (select site, question, min(created::timestamp) f from read_parquet('data/answers_*.parquet') group by all)
        select kind, avg((f is null or f > q.created::timestamp + interval 30 day)::int) unmet, count(*) n from 'data/intent.parquet' i join {QUESTIONS} q using (site, id) left join a on a.site = q.site and a.question = q.id
        where period = 'after' and q.created < '2026-03-01' group by 1""").df().set_index("kind")
    for k in KINDS:
        out[k]["unmet_after"] = round(float(un.unmet[k]), 3)
    return out


HEAD = PatternFill("solid", fgColor="1F3A5F")


def sheet(wb, name, cols, rows, widths, note=None):
    w = wb.create_sheet(name)
    top = 1
    if note:
        w["A1"] = note
        w["A1"].alignment = Alignment(wrap_text=True, vertical="top")
        w.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(cols))
        w.row_dimensions[1].height = 48
        top = 2
    w.append(cols)
    for c in w[top]:
        c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFF"), HEAD, Alignment(wrap_text=True, vertical="center")
    for r in rows:
        w.append(r)
    for i, x in enumerate(widths, 1):
        w.column_dimensions[get_column_letter(i)].width = x
    w.freeze_panes = w.cell(top + 1, 2)
    return w, top + 1


def workbook(t, kind, demand, impact, path):
    wb = Workbook()
    wb.remove(wb.active)
    n = len(t)
    w, first = sheet(wb, "Priorities", ["Topic", "Questions, last year", "Questions, year before", "Unanswered, last year", "Unanswered, year before", "Share", "Change in share (points)", "Unanswered rate", "Adjusted rate", "Open per 1,000 asked", "Priority", "Rank"],
                     [[r["name"], int(r.questions), int(r.questions_before), int(r.unmet), int(r.unmet_before)] for _, r in t.iterrows()], [36, 12, 12, 13, 13, 9, 12, 12, 11, 12, 11, 8],
                     "Unanswered: no answer after 30 days. The rate is pulled toward the average for small topics. Change the two weights on the sheet 'Settings' and the ranking follows.")
    last = first + n - 1
    for r in range(first, last + 1):
        w[f"F{r}"] = f"=B{r}/Settings!$B$4"
        w[f"G{r}"] = f"=(F{r}-C{r}/Settings!$B$5)*100"
        w[f"H{r}"] = f"=D{r}/B{r}"
        w[f"I{r}"] = f"=(D{r}+Settings!$B$2*Settings!$B$6)/(B{r}+Settings!$B$2)"
        w[f"J{r}"] = f"=F{r}*I{r}*1000"
        w[f"K{r}"] = f"=J{r}*(1+Settings!$B$3*MAX(0,G{r}))"
        w[f"L{r}"] = f"=RANK(K{r},$K${first}:$K${last})"
        for c, f in dict(F="0.0%", G="+0.0;-0.0;0.0", H="0%", I="0%", J="0.0", K="0.0").items():
            w[f"{c}{r}"].number_format = f
    w.conditional_formatting.add(f"K{first}:K{last}", DataBarRule("num", 0, "max", color="5B8DB8"))
    w.auto_filter.ref = f"A{first - 1}:L{last}"
    c = BarChart()
    c.type, c.title, c.legend, c.height, c.width = "bar", "Open questions per 1,000 asked, top 12 topics", None, 11, 18
    c.add_data(Reference(w, min_col=10, min_row=first, max_row=first + 11))
    c.set_categories(Reference(w, min_col=1, min_row=first, max_row=first + 11))
    c.y_axis.delete = c.x_axis.delete = False
    c.x_axis.scaling.orientation = "maxMin"
    w.add_chart(c, f"N{first}")
    s, _ = sheet(wb, "Settings", ["Setting", "Value", "Meaning"], [["Prior questions", 20, "How strongly small topics are pulled toward the average rate"], ["Growth weight", .25, "Extra priority per point of growing share. 0 ignores growth"],
                                                                ["All questions, last year", demand["questions_last_year"], "Includes questions without a clear topic, which are not listed"], ["All questions, year before", demand["questions_year_before"], ""], ["Average unanswered rate", demand["unmet_last_year"], ""]], [26, 10, 62])
    s["B2"].font = s["B3"].font = Font(color="0000FF")
    sheet(wb, "Kinds of help", ["Kind", "Questions, Dec 2021 to Nov 2022", "Questions, Apr 2025 to Mar 2026", "Change", "Low", "High", "Unanswered after 30 days"],
          [[WORDS[k], v["before"], v["after"], v["change"], v["low"], v["high"], v["unmet_after"]] for k, v in kind.items()], [30, 18, 18, 10, 10, 10, 16], "Estimated from 2,568 questions read by a language model. Low and high are the 95% range from sampling only.")
    from .impact import FEATURES
    sheet(wb, "Valued answers", ["Feature of the answer", "Simple comparison (points)", "Same question (points)", "Low", "High"], [[n, impact["plain"][k]["effect"], *impact["same_question"][k].values()] for k, n in FEATURES.items()], [28, 18, 18, 10, 10],
          "Change in the chance to be the best scored answer, in percentage points. 'Same question' compares answers to one question and adjusts for the writer and the order of arrival.")
    for ws, cols in (("Kinds of help", "DEFG"),):
        for r in wb[ws].iter_rows(min_row=3):
            for c in r[3:]:
                c.number_format = "0%"
    wb.save(path)


def main():
    t = pd.read_parquet("data/now.parquet")
    kind, demand, impact = kinds(), json.loads(Path("results/demand.json").read_text()), json.loads(Path("results/impact.json").read_text())
    Path("results/kinds.json").write_text(json.dumps(kind, indent=1))
    t.round(4).to_csv("results/topics_last_year.csv", index=False)
    workbook(t[t["name"] != "Other"], kind, demand, impact, "results/demand_radar.xlsx")
    from .slides import deck
    deck(t[t["name"] != "Other"], kind, demand, impact, "results/demand_radar.pptx")
    print(json.dumps(kind, indent=1))


if __name__ == "__main__":
    main()

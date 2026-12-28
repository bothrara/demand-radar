import io
import json

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from radar import demand, impact, intent, load, report


def write(folder, questions, answers):
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(questions), folder / "questions_x.parquet")
    pq.write_table(pa.Table.from_pylist(answers), folder / "answers_x.parquet")


def test_posts_become_rows():
    xml = b"""<posts><row Id="1" PostTypeId="1" CreationDate="2025-01-01T00:00:00" Score="3" Title="Why?" Body="&lt;p&gt;Hello &lt;b&gt;you&lt;/b&gt;&lt;/p&gt;" Tags="|llm|rag|" ViewCount="9" AnswerCount="1"/>
      <row Id="2" PostTypeId="2" ParentId="1" CreationDate="2025-01-02T00:00:00" Score="1" Body="&lt;pre&gt;x&lt;/pre&gt;&lt;p&gt;Use &lt;a href='u'&gt;this&lt;/a&gt;&lt;/p&gt;"/><row Id="3" PostTypeId="5" CreationDate="2025-01-02T00:00:00"/></posts>"""
    (k1, q), (k2, a) = load.rows(io.BytesIO(xml), "x")
    assert (k1, k2) == ("questions", "answers") and q["tags"] == ["llm", "rag"] and q["text"] == "Hello you"
    assert a["question"] == 1 and a["code"] and a["words"] == 2


def test_a_late_answer_does_not_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = [dict(site="x", id=i, created="2025-05-01T00:00:00", views=1) for i in (1, 2, 3)]
    a = [dict(site="x", question=1, created="2025-05-02T00:00:00"), dict(site="x", question=2, created="2025-07-01T00:00:00")]
    write(tmp_path / "data", q, a)
    pd.DataFrame(dict(site="x", id=[1, 2, 3], topic=0, name="T")).to_parquet("data/topics.parquet")
    t = demand.year(demand.LAST)
    assert t.questions[0] == 3 and t.unmet[0] == 2


def test_forecasts_never_see_the_quarter_they_predict():
    days = pd.date_range("2021-01-01", periods=12, freq="QS")
    r = np.random.default_rng(0)
    q = pd.DataFrame([dict(quarter=d, topic=k, share=r.random()) for d in days for k in range(3)])
    seen = demand.backtest(q, "2023-10-01")                   # only the last quarter is tested
    changed = q.copy()
    changed.loc[changed.quarter == days[-1], "share"] += 1.0  # moving the target by one point moves every error, so no rule had looked at it
    assert all(demand.backtest(changed, "2023-10-01")[k] > seen[k] + 20 for k in seen)


def test_same_question_comparison_removes_a_fake_effect():
    """Here code does nothing, but good writers and early answers have more of it. The simple comparison is fooled."""
    r = np.random.default_rng(1)
    n = 6000
    t = pd.DataFrame(dict(q=np.repeat(np.arange(n // 3), 3), place=np.tile([1, 2, 3], n // 3), skill=r.normal(size=n), others=10))
    for f in impact.FEATURES:
        t[f] = r.integers(0, 2, n)
    t["code"] = (t.skill + (t.place == 1) + r.normal(size=n) > .5).astype(int)
    t["has_link"] = r.integers(0, 2, n)
    value = t.skill + (t.place == 1) + .5 * t.has_link + r.normal(size=n)
    t["y"] = (value == value.groupby(t.q).transform("max")).astype(int)
    plain, fair = impact.effects(t, False)[0], impact.effects(t, True)[0]
    assert plain["code"]["effect"] > 10 and fair["code"]["low"] < 0 < fair["code"]["high"]
    assert fair["has_link"]["low"] > 3


def test_labels_are_asked_again_if_one_is_missing(monkeypatch):
    replies = iter(['{"1": "do"}', '{"1": "do", "2": "decide"}'])
    monkeypatch.setattr(intent, "ask", lambda *a: next(replies))
    rows = [dict(site="x", id=i, title="t", text="") for i in (1, 2)]
    assert intent.label(rows, "m") == {("x", 1): "do", ("x", 2): "decide"}


def test_workbook_ranks_with_live_formulas(tmp_path):
    formulas = pytest.importorskip("formulas")
    last = pd.DataFrame(dict(topic=[0, 1], name=["A", "B"], questions=[90, 10], unmet=[9, 9], views=0))
    before = pd.DataFrame(dict(topic=[0, 1], questions=[95, 5], unmet=[9, 2]))
    d = dict(questions_last_year=100, questions_year_before=100, unmet_last_year=.18)
    kind = {k: dict(before=1, after=1, change=0, low=0, high=0, unmet_after=0) for k in intent.KINDS}
    e = {k: dict(effect=1, low=0, high=2) for k in impact.FEATURES}
    t = demand.now(last, before)
    report.workbook(t, kind, d, dict(plain=e, same_question=e), tmp_path / "x.xlsx")
    m = formulas.ExcelModel().loads(str(tmp_path / "x.xlsx")).finish()
    m.calculate()
    m.write(dirpath=str(tmp_path / "out"))
    w = openpyxl.load_workbook(next((tmp_path / "out").glob("*")), data_only=True)
    s = w[next(n for n in w.sheetnames if n.upper() == "PRIORITIES")]
    got = {r[0]: r[9] for r in s.iter_rows(min_row=3, values_only=True) if r[0]}
    for _, r in t.iterrows():
        assert got[r["name"]] == pytest.approx(r.gap, rel=1e-6)


def test_published_numbers_agree_with_each_other():
    d = json.loads(open("results/demand.json").read())
    assert d["year_before_in_the_new_dump"]["unmet"] < d["unmet_last_year"] < d["unmet_year_before"]
    t = pd.read_csv("results/topics_last_year.csv")
    assert t.questions.sum() == d["questions_last_year"] and t.questions_before.sum() == d["questions_year_before"]

"""Downloads public question sites, reads the posts and keeps one small table of questions and one of answers. Nothing else stays on disk."""
from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DUMPS = {"": "https://huggingface.co/datasets/flymin/stackexchange_20260331/resolve/main/{}.stackexchange.com.7z",
         "2025": "https://archive.org/download/stackexchange_20250331/stackexchange_20250331/{}.stackexchange.com.7z"}     # one year older, see demand.py
SITES = ["genai", "devops", "pm", "sqa", "ai", "networkengineering", "datascience", "security", "dba", "softwareengineering"]
DATA = Path("data")


def clean(t: str) -> str:
    t = re.sub(r"<pre.*?</pre>", " ", t, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).strip()


def shape(body: str) -> dict:
    """What an answer looks like. Only things a writer can choose."""
    text = clean(body)
    return dict(words=len(text.split()), code="<pre" in body, links=body.count("<a href"), lists=body.count("<li"), images=body.count("<img"), heads=len(re.findall(r"<h\d", body)),
                quotes=body.count("<blockquote"), first=" ".join(text.split()[:25]))


def rows(stream, site):
    root = None
    for event, el in ET.iterparse(stream, events=("start", "end")):
        if root is None:
            root = el
        if event == "end" and el.tag == "row":
            a = el.attrib
            base = dict(site=site, id=int(a["Id"]), created=a["CreationDate"], score=int(a.get("Score", 0)), user=int(a["OwnerUserId"]) if a.get("OwnerUserId") else None)
            if a["PostTypeId"] == "1":
                yield "questions", base | dict(title=a.get("Title", ""), text=clean(a.get("Body", ""))[:600], tags=re.findall(r"[^<>|]+", a.get("Tags", "")), views=int(a.get("ViewCount", 0) or 0),
                                               answers=int(a.get("AnswerCount", 0) or 0), accepted=int(a["AcceptedAnswerId"]) if a.get("AcceptedAnswerId") else None, closed=a.get("ClosedDate"))
            elif a["PostTypeId"] == "2":
                yield "answers", base | dict(question=int(a["ParentId"])) | shape(a.get("Body", ""))
            root.clear()


def load(site: str, dump: str = "") -> None:
    folder = DATA / dump
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"answers_{site}.parquet").exists():
        return
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        f = Path(tmp, "site.7z")
        subprocess.run(["curl", "-sSLf", "--retry", "3", "-o", f, DUMPS[dump].format(site)], check=True)
        p = subprocess.Popen(["bsdtar", "-xOf", f, "Posts.xml"], stdout=subprocess.PIPE)
        out = dict(questions=[], answers=[])
        for kind, r in rows(p.stdout, site):
            if not dump or r["created"] >= "2024-01-01":       # of the older dump only the last year is needed
                out[kind].append(r)
        if p.wait():
            raise RuntimeError(f"could not unpack {site}")
    for kind, rs in out.items():
        pq.write_table(pa.Table.from_pylist(rs), folder / f"{kind}_{site}.parquet")
    print(dump, site, {k: len(v) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    for d in DUMPS:
        for s in sys.argv[1:] or SITES:
            load(s, d)

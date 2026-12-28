"""Groups questions into topics by their words and tags, and names each topic."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from .llm import ask, last_json

N = 40
GENERATIVE = r"(?i)\b(llms?|chatgpt|gpt-?[2-5]\w*|large.language.models?|generative.ai|genai|rag|retrieval.augmented\w*|prompt.(ing|engineering|design|injection)|claude|gemini|copilot|openai|langchain|llama\w*|ai.agents?)\b"
QUESTIONS = "read_parquet('data/questions_*.parquet')"
EVERY = """(select * from read_parquet(['data/questions_*.parquet', 'data/2025/questions_*.parquet']) where created >= '2019-01-01'
  qualify row_number() over (partition by site, id order by views desc) = 1)"""   # some questions exist only in the older dump, because they were deleted since
STOP = "use using used like want need way know one get does work question problem example different better make possible understand trying would could should".split()


def words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return list(ENGLISH_STOP_WORDS | set(STOP))


def fit(texts, seed=0):
    v = TfidfVectorizer(stop_words=words(), min_df=25, max_df=.15, max_features=12000, sublinear_tf=True, token_pattern=r"(?u)\b[a-z][a-z0-9+#.\-]+\b")
    x = v.fit_transform(texts)
    z = make_pipeline(TruncatedSVD(150, random_state=seed), Normalizer(copy=False)).fit_transform(x)
    group = KMeans(N, n_init=3, random_state=seed).fit_predict(z)
    names, mean = np.array(v.get_feature_names_out()), np.asarray(x.mean(0)).ravel()
    top = [names[np.argsort(-(np.asarray(x[group == i].mean(0)).ravel() - mean))[:12]].tolist() for i in range(N)]
    strength = [np.linalg.norm(z[group == i].mean(0)) for i in range(N)]     # near 1: the questions in a group are alike
    return group, top, strength


def main():
    d = duckdb.connect()
    q = d.sql(f"select site, id, title || ' ' || title || ' ' || array_to_string(tags, ' ') || ' ' || array_to_string(tags, ' ') || ' ' || text as t from {EVERY} order by site, id").df()
    topic, top, strength = fit(q.t)
    q["topic"] = topic
    other, *_ = fit(q.t.iloc[::4], seed=1)                     # does another random start find the same groups?
    same = adjusted_mutual_info_score(topic[::4], other)
    listing = []
    for i in range(N):
        some_rows = q[q.topic == i].sample(min(8, (q.topic == i).sum()), random_state=0)
        titles = d.sql(f"select title from {EVERY} a join some_rows using (site, id)").df().title.tolist()
        listing.append(f"{i}: words {', '.join(top[i])} | questions: {' / '.join(titles)}")
    names = last_json(ask("You name topics for business readers. Two to four plain words each, specific, no two alike, no word 'questions'. Answer with one JSON object that maps each number to a name.", "\n".join(listing), "claude-sonnet-5-6"))
    # Word groups scatter new words such as "RAG" over old topics. One written rule keeps generative AI together, and the group without a clear theme gets an honest name.
    loose = int(np.argmin(strength))
    names[str(loose)] = "Other"
    q["name"] = [names.get(str(i), "Unclear") for i in topic]
    rule = d.sql(f"select site, id, site = 'genai' or regexp_matches(title || ' ' || array_to_string(tags, ' '), ?) as hit from {EVERY} order by site, id", params=[GENERATIVE]).df()
    q.loc[rule.hit.to_numpy(), ["topic", "name"]] = [N, "Generative AI"]
    q[["site", "id", "topic", "name"]].to_parquet("data/topics.parquet")
    Path("results/topics.json").write_text(json.dumps(dict(topics=[dict(topic=i, name=names[str(i)], words=top[i], questions=int((topic == i).sum())) for i in range(N)], agreement_between_runs=round(same, 2)), indent=1))
    print(round(same, 2), loose, sorted(zip(np.round(strength, 2), names.values()))[:4], int(rule.hit.sum()))


if __name__ == "__main__":
    main()

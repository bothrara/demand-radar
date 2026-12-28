# demand-radar

If your business answers questions, two things matter: **which questions stay open**, and **what makes an answer valued**. This project works both out from
330,000 real public questions of IT professionals and 582,000 answers, and hands over a workbook and five slides.

Data: ten Stack Exchange sites (artificial intelligence, generative AI, data science, databases, DevOps, networks, project management, security, software
engineering, software testing), up to 31 March 2026, licensed CC BY-SA.

* [Slides](results/demand_radar.pptx), five of them, each title is a finding
* [Workbook](results/demand_radar.xlsx), 40 topics ranked by open demand, with live formulas and two weights you can change

## What came out

**1. The obvious headline was wrong.** In today's data the share of questions with no answer after 30 days rises from 25.1% to 34.8% in one year. But these sites delete
old questions that nobody answered, so every past year looks better than it was. I took a copy of the data made one year earlier and measured both years at the same age:

| Questions with no answer after 30 days | |
|---|---|
| March 2024 to February 2025, in today's data | 25.1% |
| The same year, in the data from March 2025 | **39.7%** |
| March 2025 to February 2026 | **34.8%** |

The share **fell** by 4.9 points (95% range 3.1 to 6.7). It is still 35.1% if every site keeps its old weight, so a different mix of sites does not explain it.

**2. Generative AI is the largest open need.** It went from 4.7% to 8.0% of all questions in a year, and 41% of them have no answer after 30 days. Docker and Kubernetes are a steady 4% of questions,
but around 60% of those stay open. Badly answered topics tend to stay that way in the next half year (rank correlation 0.39 to 0.80).

**3. Fewer questions, similar needs.** Against the last year before ChatGPT there are 78% fewer questions. "How do I do this?" fell most (82%, range 78 to 84), "why does this fail?" and
"which way is right for us?" least (75% each, range 70 to 79). Numbers were already falling before ChatGPT, so this does not show that AI tools caused it.

**4. What makes an answer the best scored one.** Percentage points, 285,134 answers:

| | Simple comparison | Answers to the same question, adjusted for writer and order |
|---|---|---|
| Has a picture | +7.0 | +11.7 |
| Has a code block | +13.1 | +8.4 |
| Twice as long | +2.4 | +7.5 |
| Links to a source | +9.1 | +4.5 |
| Is second instead of first | | -11.5 |

The simple comparison mixes up answers with their questions: some topics simply need more code or get fewer answers. Comparing only answers to the same question removes that.

## How it works

* **Topics** (`topics.py`): TF-IDF, SVD and k-means on title, tags and text, named by a language model. A second random start agrees at 0.81 (adjusted mutual information). One
  written rule collects generative AI, because its words are too new and scatter over the old topics. The least coherent group is called "Other" and never ranked.
* **Demand** (`demand.py`): SQL in DuckDB. Shares of small topics are noisy, so their unanswered rate is pulled toward the average. For the next quarter's topic shares I tested five simple
  forecasts from 2023 on. A smoothed average was best (error 0.44 points), and following the trend was no better than "same as last quarter" (0.48 and 0.49).
* **Kinds of help** (`intent.py`): `claude-haiku-4-5` read 2,568 questions, the two periods mixed. A larger model read 400 of them again and agreed on 80% (Cohen's kappa 0.73).
* **Valued answers** (`impact.py`): linear model with a fixed effect per question and errors grouped by question. The writer's skill is the mean score of the writer's *other* answers.

## Run it

```bash
pip install -e ".[dev]"
pytest -q
python -m radar.load      # about 3 GB of downloads, 150 MB stay
python -m radar.topics    # this step and radar.intent need the Claude Code command line, signed in
python -m radar.demand
python -m radar.impact
python -m radar.intent
python -m radar.report
```

## Limits

* People who ask in public are not a company's clients. The method carries over, the numbers do not.
* Only the year-on-year comparison is corrected for deleted questions. The longer series is not, so the 78% is more likely too low than too high.
* The kinds of help were labeled by models. Two models agreeing is not the same as being right.
* The patterns in point 4 are not proof of cause. Careful writers may both add pictures and write better.
* Scores keep growing with time, so I left out answers from the last four months.
* The slides state the findings in their titles. If the data changes, the titles have to be checked by a person.

Built with Claude Code. Questions and answers are by their authors on [Stack Exchange](https://stackexchange.com), CC BY-SA 4.0 and earlier versions.

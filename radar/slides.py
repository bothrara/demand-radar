"""Five slides for a busy reader. Each title is the finding, each chart is native, so numbers can be checked in PowerPoint."""
from __future__ import annotations

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.util import Inches, Pt

from .impact import FEATURES
from .report import WORDS

NAVY, TEAL, GREY, INK = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0xB4, 0xBE, 0xC9), RGBColor(0x33, 0x3D, 0x4A)


def text(slide, x, y, w, h, lines, size=16, color=INK, bold=False, gap=8):
    f = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    f.word_wrap = True
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.color.rgb, r.font.name = line, Pt(size), bold, color, "Calibri"


def chart(slide, x, y, w, h, names, series, colors, fmt, kind=XL_CHART_TYPE.BAR_CLUSTERED):
    d = CategoryChartData()
    d.categories = names
    for n, v in series:
        d.add_series(n, v)
    c = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
    c.font.size, c.font.name, c.font.color.rgb = Pt(13), "Calibri", INK
    c.has_title, c.has_legend = False, len(series) > 1
    if len(series) > 1:
        c.legend.position, c.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    c.value_axis.visible = c.value_axis.has_major_gridlines = False
    c.category_axis.format.line.color.rgb = GREY
    if kind == XL_CHART_TYPE.BAR_CLUSTERED:
        c.category_axis.reverse_order = True
    p = c.plots[0]
    p.gap_width, p.has_data_labels = 45, True
    p.data_labels.number_format, p.data_labels.number_format_is_linked = fmt, False
    p.data_labels.font.size = Pt(12)
    for s, col in zip(p.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = col
        s.invert_if_negative = False


def deck(t, kind, demand, impact, path):
    d = Presentation()
    d.slide_width, d.slide_height = Inches(13.333), Inches(7.5)

    def new(title, note):
        s = d.slides.add_slide(d.slide_layouts[5])
        s.shapes.title.text = title
        s.shapes.title.left, s.shapes.title.top, s.shapes.title.width, s.shapes.title.height = Inches(.6), Inches(.4), Inches(12.1), Inches(1.15)
        p = s.shapes.title.text_frame.paragraphs[0]
        p.alignment, p.font.size, p.font.bold, p.font.color.rgb, p.font.name = 1, Pt(28), True, NAVY, "Calibri"
        s.shapes.title.text_frame.word_wrap = True
        text(s, .6, 6.95, 12.1, .4, note, 11, RGBColor(0x6B, 0x77, 0x85))
        return s
    drop = 1 - sum(k["after"] for k in kind.values()) / sum(k["before"] for k in kind.values())
    un, was, fake = demand["unmet_last_year"], demand["unmet_year_before"], demand["year_before_in_the_new_dump"]["unmet"]
    ai = t[t["name"] == "Generative AI"].iloc[0]
    source = "Source: public questions and answers from ten Stack Exchange sites for IT professionals, data to 31 March 2026."

    s = new(f"IT professionals ask {drop:.0%} fewer questions in public, and a third of those still get no answer", source)
    for i, (big, small) in enumerate([(f"{drop:.0%}", "fewer questions than in the last year before ChatGPT"), (f"{un:.0%}", f"have no answer after 30 days. A year earlier it was {was:.0%}"), (f"{ai.share_before:.0%} to {ai.share:.0%}", "share of generative AI in one year. It is now the largest open need")]):
        text(s, .6 + i * 4.15, 2.0, 3.8, 1.1, big, 48, TEAL, True)
        text(s, .6 + i * 4.15, 3.1, 3.6, 1.3, small, 18)
    text(s, .6, 4.6, 12, 1.6, ["What to do: put new content on generative AI and container platforms first, and publish early, with pictures and worked examples.", "This is public data. The same method would work on a company's own client questions."], 18)

    s = new("All kinds of questions fell, and simple \"how do I\" questions fell the most", source + " Kinds were read by a language model from a sample of 2,568. Ranges show sampling error only.")
    chart(s, .6, 1.7, 7.4, 5.0, [WORDS[k] for k in kind], [("Dec 2021 to Nov 2022", [v["before"] for v in kind.values()]), ("Apr 2025 to Mar 2026", [v["after"] for v in kind.values()])], [GREY, TEAL], "#,##0")
    text(s, 8.4, 2.0, 4.4, 4.5, [f"{WORDS[k]}  {v['change']:.0%} ({v['low']:.0%} to {v['high']:.0%})" for k, v in kind.items()] + ["Questions that need judgment held up a little better. The difference is small, and the fall began before ChatGPT, so this does not prove that AI tools caused it."], 16, gap=12)

    top = t.head(10)
    s = new("Generative AI leaves more questions open than any other topic", source + " Last year: March 2025 to February 2026. The rate for small topics is pulled toward the average.")
    chart(s, .6, 1.6, 7.6, 5.2, top["name"].tolist(), [("Open per 1,000 asked", top.gap.round(1).tolist())], [TEAL], "0.0")
    r = demand["gap_stays"]
    text(s, 8.5, 2.0, 4.3, 4.6, ["Bars show open questions per 1,000 asked.", f"Topics that are badly answered in one half year tend to stay that way in the next (rank correlation {min(r.values()):.2f} to {max(r.values()):.2f}). So a gap found today is usually still there next half year.",
                                 "Best forecast of next quarter's topics: a smoothed average. Following the trend was worse."], 16, gap=14)

    s = new("The unanswered share looks as if it jumped. In fact it fell", source + " Year before: March 2024 to February 2025.")
    chart(s, .6, 1.7, 6.6, 5.0, ["Year before, in today's data", "Year before, in data from then", "Last year"], [("No answer after 30 days", [fake, was, un])], [TEAL], "0%", XL_CHART_TYPE.COLUMN_CLUSTERED)
    text(s, 7.7, 2.0, 5.0, 4.6, [f"Today's data shows a rise from {fake:.0%} to {un:.0%}. That would be an alarming headline.", "The sites delete old questions that nobody answered. So every past year looks better than it was.", f"I compared with a copy of the data that was made one year earlier. The true figure was {was:.0%}, so the share fell. With every site at its old weight, last year is {demand['unmet_last_year_same_site_mix']:.0%}."], 18, gap=16)

    f = sorted(FEATURES, key=lambda k: -impact["same_question"][k]["effect"])
    s = new("Early, thorough answers with a picture or code are valued most", source + f" {impact['answers']:,} answers. Points: change in the chance to be the best scored answer.")
    chart(s, .6, 1.6, 7.4, 5.2, [FEATURES[k] for k in f], [("Simple comparison", [impact["plain"][k]["effect"] for k in f]), ("Same question, same writer skill", [impact["same_question"][k]["effect"] for k in f])], [GREY, TEAL], "0.0")
    text(s, 8.4, 2.0, 4.4, 4.6, [f"The second answer to a question is {-impact['same_question']['place2']['effect']:.0f} points less likely to end up best than the first. Being early matters more than most features.",
                                 "Comparing answers to the same question changes the picture: twice the length counts three times as much, and code and links count less.", "These are patterns, not proof. Good writers may also add more pictures."], 16, gap=14)
    d.save(path)

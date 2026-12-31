"""Turn the report's PDF into clean sentences, each with its page and heading."""
import re

import pandas as pd

sentence_end = r"(?<=[a-z0-9)%”][.?!]|[.?!]”)"


def clean(text):
    """Join split words, drop the page footer and the small footnote numbers."""
    text = re.sub(r"\ufffe(?=\d)", "\n", text.replace("\r\n", "\n").strip())
    text = re.sub(r"\ufffe|(?<=[a-z])- (?!and |or )", "", text)
    text = re.sub(r"\n(\d+ Economic Well-Being of U.S. Households in 2025"
                  r"|[A-Z][A-Za-z, -]+ \d+|\d+)$", "", text)
    return re.sub(r"([a-z)”%][.,]|20\d\d\.)\d{1,2}(?=\s)", r"\1", text)


def split_sentences(text):
    parts = re.split(sentence_end + r"\s+(?=[A-Z“•@])|\s+(?=•)", text)
    return [" ".join(part.split()) for part in parts if part.strip()]


def mark_headings(text, titles):
    for title in titles:
        words = r"\s+".join(map(re.escape, title.split()))
        text = re.sub(rf"(^|\s){words}(?=\n|$| •)", f"\n\n# {title}\n\n",
                      text, count=1)
    return text


def split_page(text):
    """The running text, the footnotes, and the figures and tables."""
    body, *figures = re.split(r"\s(?=(?:Figure|Table) [A-Z0-9]+\. [A-Z])", text)
    body, *footnotes = re.split(r"\n(?=\d{1,2} [A-Z“])", body, maxsplit=1)
    return body, footnotes, figures


def read_report(pdf, first=5, last=85):
    """A table of sentences, and a list of footnotes and figures."""
    headings = {}
    for entry in pdf.get_toc():
        page = entry.get_dest().get_index() + 1
        title = " ".join(entry.get_title().split())
        headings.setdefault(page, []).append(title)

    # Join the pages: a sentence can end on the next one. "@13" starts page 13.
    report, extras = "", []
    for page in range(first, last + 1):
        text = clean(pdf[page - 1].get_textpage().get_text_range())
        body, footnotes, figures = split_page(
            mark_headings(text, headings.get(page, [])))
        report += f"\n@{page} {body}"
        extras += [[page, "Footnote\n", split_sentences(n)] for n in footnotes]
        extras += [[page, "", [figure]] for figure in figures]
    report = re.sub(sentence_end + r"\n(?=[A-Z“•@])", "\n\n", report)

    rows, page, heading = [], first, ""
    for number, paragraph in enumerate(re.split(r"\n\n+", report)):
        if paragraph.startswith("# "):
            heading = paragraph[2:]
            continue
        for sentence in split_sentences(paragraph):
            marks = [int(mark) for mark in re.findall(r"@(\d+)", sentence)]
            if sentence.startswith("@"):
                page = marks[0]
            text = " ".join(re.sub(r"@\d+", "", sentence).split())
            if text:
                rows.append([page, heading, number, text])
            page = marks[-1] if marks else page
    columns = ["page", "heading", "paragraph", "text"]
    return pd.DataFrame(rows, columns=columns), extras

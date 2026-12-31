"""Loads the WixQA articles and questions for section 03."""
from datasets import load_dataset

SETS = {"dev": "wixqa_simulated", "test": "wixqa_expertwritten"}


def load_articles():
    articles = load_dataset("Wix/WixQA", "wix_kb_corpus")["train"].to_pandas()
    words = articles["contents"].str.split()
    articles["text"] = words.str[:200].str.join(" ")
    return articles[["id", "title", "text"]]


def load_questions(split):
    rows = load_dataset("Wix/WixQA", SETS[split])["train"]
    question, right = {}, {}
    for number, row in enumerate(rows):
        question[f"{split}-{number}"] = row["question"]
        right[f"{split}-{number}"] = {doc: 1 for doc in row["article_ids"]}
    return question, right

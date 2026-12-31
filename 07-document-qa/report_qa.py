"""Search the report and answer with page numbers (run 07-1 first)."""
import logging
from pathlib import Path

import bm25s
import pandas as pd
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForImageTextToText, AutoProcessor

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

folder = Path(__file__).resolve().parent
chunks = pd.read_csv(folder / "output" / "chunks.csv")
client = QdrantClient("http://localhost:6333")

embedder = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
reranker = CrossEncoder("Qwen/Qwen3-Reranker-0.6B")
keyword_index = bm25s.BM25()
keyword_index.index(bm25s.tokenize(chunks.text.tolist(), show_progress=False),
                    show_progress=False)

name = "Qwen/Qwen3.5-4B"
processor = AutoProcessor.from_pretrained(name)
model = AutoModelForImageTextToText.from_pretrained(name, device_map="auto")

rules = """Answer the question using only the report pages below.
Answer in one short sentence and end it with the page number, like [page 12].
If the question asks for a number, give that number first, in digits.
If the pages do not contain the answer, reply only: The report does not say."""


def by_meaning(question):
    vector = embedder.encode_query(question)
    points = client.query_points("report", query=vector, limit=20).points
    return [point.id for point in points]


def by_words(question):
    tokens = bm25s.tokenize(question, show_progress=False)
    ids, _ = keyword_index.retrieve(tokens, k=20, show_progress=False)
    return ids[0].tolist()


def fuse(first, second, k=60):
    points = {}
    for ranking in (first, second):
        for place, doc in enumerate(ranking, 1):
            points[doc] = points.get(doc, 0) + 1 / (k + place)
    return sorted(points, key=points.get, reverse=True)


def by_both(question):
    return fuse(by_meaning(question), by_words(question))[:20]


def by_reranker(question):
    ids = by_both(question)
    pairs = [(question, text) for text in chunks.text[ids]]
    scores = reranker.predict(pairs, show_progress_bar=False)
    return [ids[i] for i in scores.argsort()[::-1]]


def search(question, k=5):
    return chunks.loc[by_reranker(question)[:k]]


def build_prompt(question, found):
    parts = [f"[page {p}]\n{t}" for p, t in zip(found.page, found.text)]
    return rules + "\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


def ask(prompt, length=120):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=length, do_sample=False)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    question = "What is the median monthly rent?"
    print(ask(build_prompt(question, search(question))))

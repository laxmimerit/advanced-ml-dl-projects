"""Search papers, photos and report pages. The vectors are in Qdrant."""
import os
from pathlib import Path

import bm25s
import pandas as pd
import torch
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

PROJECT = Path(__file__).resolve().parents[2]
PHOTOS = PROJECT / "data/photos"
PAGES = PROJECT / "14-search-app/output/pages"

client = QdrantClient(os.getenv("QDRANT_URL", "http://localhost:6333"))

text_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
reranker = CrossEncoder("Qwen/Qwen3-Reranker-0.6B")
if not torch.accelerator.is_available():
    reranker.float()
photo_model = SentenceTransformer("google/siglip2-base-patch16-224")
photo_model[0].processing_kwargs = {
    "text": {"padding": "max_length", "max_length": 64}}

points, _ = client.scroll("report", limit=10_000)
chunks = pd.DataFrame([p.payload for p in points], index=[p.id for p in points])
words = bm25s.tokenize(chunks.text.tolist(), show_progress=False)
bm25 = bm25s.BM25()
bm25.index(words, show_progress=False)


def nearest(name, vector, k):
    return client.query_points(name, query=vector, limit=k).points


def table(points):
    return pd.DataFrame([p.payload | {"score": round(p.score, 3)} for p in points])


def search_papers(query, k=5):
    return table(nearest("papers", text_model.encode_query(query), k))


def search_photos(query, k=8):
    if isinstance(query, str):
        query = query.lower()
    vector = photo_model.encode(query, normalize_embeddings=True)
    found = table(nearest("photos", vector, k))
    return found.assign(path=[str(PHOTOS / f) for f in found.file])


def fuse(first, second, k=60):
    points = {}
    for ranking in (first, second):
        for place, row in enumerate(ranking, 1):
            points[row] = points.get(row, 0) + 1 / (k + place)
    return sorted(points, key=points.get, reverse=True)


def search_report(question, k=5):
    vector = text_model.encode_query(question)
    by_meaning = [p.id for p in nearest("report", vector, 20)]
    words = bm25s.tokenize(question, show_progress=False)
    rows, _ = bm25.retrieve(words, k=20, show_progress=False)
    by_words = chunks.index[rows[0]].tolist()

    found = chunks.loc[fuse(by_meaning, by_words)[:20]]
    pairs = [(question, text) for text in found.text]
    scores = reranker.predict(pairs, show_progress_bar=False)
    found = found.assign(score=scores).nlargest(k, "score")
    return found.assign(path=[str(PAGES / f"page-{p}.jpg") for p in found.page])

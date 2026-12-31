"""Search scores used in sections 03 and 12.

ranking: document ids, best match first.
grades: {document id: grade} for one question, 1 for a right document.
"""
import math


def recall_at_10(ranking, grades):
    found = [doc for doc in ranking[:10] if doc in grades]
    return len(found) / len(grades)


def ndcg_at_10(ranking, grades):
    gains = [grades.get(doc, 0) for doc in ranking[:10]]
    best = sorted(grades.values(), reverse=True)[:10]
    dcg = sum(gain / math.log2(place + 2) for place, gain in enumerate(gains))
    ideal = sum(gain / math.log2(place + 2) for place, gain in enumerate(best))
    return dcg / ideal

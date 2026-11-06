"""Flat BM25 control with train-only query expansion from the reviewed corpus."""

import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def bm25(query, documents, top_k=3, k1=1.2, b=0.75):
    if not documents:
        return []
    # Both retrieval systems may learn these same training paraphrases. Never
    # append development/final questions to retrieval_queries.
    bags = [
        Counter(tokens(" ".join([d["title"], d["text"], *d.get("retrieval_queries", [])])))
        for d in documents
    ]
    lengths = [sum(bag.values()) for bag in bags]
    average = sum(lengths) / len(lengths) or 1
    frequency = Counter(term for bag in bags for term in bag)
    query_terms = set(tokens(query))
    ranked = []
    for doc, bag, length in zip(documents, bags, lengths):
        score = 0.0
        for term in query_terms:
            count = bag[term]
            if count:
                idf = math.log(1 + (len(bags) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * count * (k1 + 1) / (count + k1 * (1 - b + b * length / average))
        if score > 0:
            ranked.append(dict(doc, retrieval_score=score))
    return sorted(ranked, key=lambda d: (-d["retrieval_score"], d["document_id"]))[:top_k]

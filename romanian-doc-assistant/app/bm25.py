"""Small, dependency-free BM25 index for comparing lexical retrieval methods."""
from collections import Counter
import math
import re

from app.text_utils import normalize


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text), flags=re.UNICODE)


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(document) for document in documents]
        self.term_frequencies = [Counter(document) for document in self.tokens]
        self.lengths = [len(document) for document in self.tokens]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

        document_frequency = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())

        count = len(documents)
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, query: str) -> list[float]:
        query_terms = set(tokenize(query))
        scores = []

        for frequencies, length in zip(self.term_frequencies, self.lengths):
            score = 0.0
            length_normalizer = 1 - self.b + self.b * length / self.average_length if self.average_length else 0
            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if term_frequency:
                    denominator = term_frequency + self.k1 * length_normalizer
                    score += self.idf[term] * term_frequency * (self.k1 + 1) / denominator
            scores.append(score)

        return scores

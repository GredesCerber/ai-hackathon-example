"""Offline TF-IDF examples and a nearest-neighbor error classifier for ablation."""

import math
import re
from collections import Counter

from app.experiments.answers import equivalent, text_key


def terms(task):
    return Counter(re.findall(r"[^\W\d_]+|[#=+*/<>]", re.sub(r"\d+(?:[.,]\d+)?", "#", text_key(task))))


class TutorIndex:
    def __init__(self, rows):
        self.rows = list(rows)
        counts = [terms(row["task"]) for row in self.rows]
        frequencies = Counter(token for document in counts for token in document)
        self.idf = {token: math.log((len(counts) + 1) / (df + 1)) + 1
                    for token, df in frequencies.items()}
        self.vectors = [self._vector(document) for document in counts]

    def _vector(self, counts):
        weighted = {token: (1 + math.log(count)) * self.idf[token]
                    for token, count in counts.items() if token in self.idf}
        norm = math.sqrt(sum(value ** 2 for value in weighted.values())) or 1
        return {token: value / norm for token, value in weighted.items()}

    def search(self, query, k=2, *, labeled_only=False):
        if k <= 0:
            return []
        vector = self._vector(terms(query["task"]))
        source = text_key(query["task"])
        hits = []
        for row, document in zip(self.rows, self.vectors, strict=True):
            if (
                row["subject"] != query["subject"] or row["language"] != query["language"]
                or text_key(row["task"]) == source or (labeled_only and not row.get("error_type"))
            ):
                continue
            score = sum(value * document.get(token, 0.0) for token, value in vector.items())
            if score > 0:
                hits.append((score, row))
        hits.sort(key=lambda hit: (-hit[0], hit[1]["id"]))
        return hits[:k]

    def classify(self, query, *, min_similarity=.50):
        symbolic = query["subject"] == "informatics" and any(
            re.fullmatch("[01]{2,}", query[field].strip()) for field in ("student_answer", "correct_answer")
        )
        if equivalent(query["student_answer"], query["correct_answer"], symbolic=symbolic):
            return "correct"
        neighbors = self.search(query, k=5, labeled_only=True)
        if not neighbors or neighbors[0][0] < min_similarity:
            return None
        votes = Counter()
        for score, example in neighbors:
            if score >= min_similarity:
                votes[example["error_type"]] += score
        (label, weight), *other = votes.most_common(2)
        return label if not other or weight > other[0][1] * 1.2 else None

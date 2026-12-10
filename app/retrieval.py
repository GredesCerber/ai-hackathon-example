"""Адаптивный few-shot: похожий пример из открытого train.csv для текущей записи.

Индекс TF-IDF (app.experiments.retrieval.TutorIndex, общий с экспериментами Влада) строится один раз
при старте сервиса. Кандидаты — тот же предмет и язык; предпочтение примеру с тем же типом случая
(ответ ученика верный / неверный), чтобы модель видела нужный стиль: подтверждение или диагноз.
Только train.csv: check.csv в индекс не попадает. Эталон найденного примера модель видит как
образец ответа на ДРУГУЮ задачу, верный ответ текущей задачи из индекса не берётся.

FEWSHOT_EXCLUDE — путь к JSONL с полем id (например, kaggle/prepared/validation.jsonl): эти записи
исключаются из индекса, чтобы честно мерить на отложенной выборке.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from app.experiments.retrieval import TutorIndex
from app.leak import is_same_answer

ROOT = Path(__file__).resolve().parent.parent


class ExampleRetriever:
    def __init__(self, path: Path | None = None, exclude: str | None = None):
        path = path or ROOT / "data" / "train.csv"
        skip = set()
        exclude = exclude if exclude is not None else os.getenv("FEWSHOT_EXCLUDE", "")
        if exclude:
            skip = {json.loads(line)["id"] for line in
                    Path(exclude).read_text(encoding="utf-8").splitlines() if line.strip()}
        with path.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis") and r["id"] not in skip]
        self.index = TutorIndex(rows)

    def examples(self, row: dict, k: int = 1) -> list[dict]:
        if k <= 0:
            return []
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        hits = [r for _, r in self.index.search(row, k=25)]
        same_case = [r for r in hits if (r["is_correct"] == "true") == right]
        picked = (same_case + [r for r in hits if r not in same_case])[:k]
        return picked

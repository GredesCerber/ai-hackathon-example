"""Пакеты для LLM-судьи и сводка его оценок.

  python -m experiments.judge_pack pack  experiments/runs/v1_ablation.json C_bounded out.jsonl [--guard v2 --lang-guard]
  python -m experiments.judge_pack score experiments/runs/judge_<name>.json

pack: ответы, которые реально отдал бы сервис (сырой ответ → guard → страховка формата/языка),
вместе с условием, верным ответом, ответом ученика и эталонным диагнозом.
score: средний балл (0–100) и разбивка по языку/верности. Судья — ориентир, не копия жюри.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pack(run_path: str, variant: str, out_path: str, guard: str, lang_guard: bool) -> None:
    os.environ["TUTOR_BACKEND"] = "rule"
    from app.guard import guard_answer
    from app.tutor import complete_answer, parse_answer, remove_leaks

    rows = {r["id"]: r for r in csv.DictReader((ROOT / "data/train.csv").open(encoding="utf-8"))}
    recs = json.loads(Path(run_path).read_text(encoding="utf-8"))["variants"][variant]["records"]
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            row = rows[rec["id"]]
            ans = parse_answer(rec["raw"])
            if ans is not None:
                ans = guard_answer(ans, row)[0] if guard == "v2" else remove_leaks(ans, row)
            ans, src = complete_answer(ans, row, lang_guard=lang_guard)
            f.write(json.dumps({
                "id": row["id"], "language": row["language"], "subject": row["subject"],
                "task": row["task"], "correct_answer": row["correct_answer"],
                "student_answer": row["student_answer"], "student_correct": row["is_correct"],
                "reference_diagnosis": row["ref_diagnosis"], "source": src,
                "tutor": ans.to_dict()}, ensure_ascii=False) + "\n")


def score(path: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = {}
    pack_path = path.replace("judge_", "pack_").replace(".json", ".jsonl")
    if Path(pack_path).exists():
        meta = {json.loads(l)["id"]: json.loads(l) for l in
                Path(pack_path).read_text(encoding="utf-8").splitlines()}
    def mean(xs):
        return round(statistics.mean(xs), 1) if xs else None
    out = {"n": len(data), "score": mean([d["score"] for d in data]),
           "diagnosis": mean([d["diagnosis"] for d in data]), "path": mean([d["path"] for d in data]),
           "check": mean([d["check"] for d in data]),
           "leak": sum(d["leak"] for d in data), "lang": sum(d["lang"] for d in data)}
    for key in ("language", "student_correct", "source"):
        groups = {}
        for d in data:
            if d["id"] in meta:
                groups.setdefault(meta[d["id"]][key], []).append(d["score"])
        out[key] = {k: (len(v), mean(v)) for k, v in sorted(groups.items())}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        args = sys.argv[2:]
        guard = args[args.index("--guard") + 1] if "--guard" in args else "v1"
        pack(args[0], args[1], args[2], guard, "--lang-guard" in args)
    else:
        score(sys.argv[2])

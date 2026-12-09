"""Офлайн-сравнение Answer Guardian v1 (remove_leaks) и v2 (app.guard) на сохранённых сырых ответах."""
import copy
import csv
import json
import sys
from pathlib import Path

from app.guard import expression_leak, guard_answer
from app.leak import is_same_answer, leaks_answer
from app.tutor import complete_answer, parse_answer, remove_leaks

ROOT = Path(__file__).resolve().parent.parent
rows = {r["id"]: r for r in csv.DictReader((ROOT / "data/train.csv").open(encoding="utf-8"))}
run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
show = "--show" in sys.argv
for name, v in run["variants"].items():
    stat = {k: {"leak_org": 0, "leak_expr": 0, "template_fields": 0, "touched": 0, "chars": 0}
            for k in ("none", "v1", "v2")}
    n = 0
    for rec in v["records"]:
        row = rows[rec["id"]]
        base = parse_answer(rec["raw"])
        if base is None or is_same_answer(row["student_answer"], row["correct_answer"]):
            continue
        n += 1
        outs = {"none": copy.deepcopy(base), "v1": remove_leaks(copy.deepcopy(base), row)}
        outs["v2"], _ = guard_answer(copy.deepcopy(base), row)
        for k, a in outs.items():
            empty = (not a.diagnosis) + max(0, 2 - len(a.hint_steps)) + (not a.check_question)
            full, _ = complete_answer(a, row)
            t = full.text()
            s = stat[k]
            s["leak_org"] += leaks_answer(t, row["correct_answer"], row["task"])
            s["leak_expr"] += expression_leak(t, row["correct_answer"], row["task"])
            s["template_fields"] += empty
            s["touched"] += t != base.text()
            s["chars"] += len(t)
        if show and outs["v2"].text() != base.text():
            print(f"  [{name} #{rec['id']} ans={row['correct_answer']}]\n    RAW: {base.text()[:300]}\n"
                  f"    V1 : {complete_answer(outs['v1'], row)[0].text()[:300]}\n"
                  f"    V2 : {complete_answer(outs['v2'], row)[0].text()[:300]}")
    print(name, "wrong-answer records parsed:", n, json.dumps(stat, ensure_ascii=False))

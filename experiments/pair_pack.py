"""Слепое попарное сравнение двух пакетов судьи (judge_pack pack) — устойчивее абсолютной оценки.

  python -m experiments.pair_pack pack  <pack_A.jsonl> <nameA> <pack_B.jsonl> <nameB>
      → experiments/runs/pair/pair_<A>_vs_<B>.jsonl (+ key_…json, порядок A/B случайный, seed фиксирован)
  судья (Sonnet) пишет experiments/runs/pair/verdict_<A>_vs_<B>.json: [{"id","winner":"A"|"B"|"tie","why"}]
  python -m experiments.pair_pack score <nameA> <nameB>   → победы по моделям, всего и по языкам

Проверено 10.12.2026: абсолютный судья дал v3s05 23.7 против 21.5 у G2, попарный — G2 30 / v3s05 8.
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

PAIR = Path(__file__).resolve().parent / "runs" / "pair"


def _load(path: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()) if r}


def pack(path_a: str, name_a: str, path_b: str, name_b: str) -> None:
    a, b = _load(path_a), _load(path_b)
    ids = sorted(set(a) & set(b), key=int)
    rng = random.Random(20261210)
    rows, key = [], {}
    for i in ids:
        swap = rng.random() < 0.5
        first, second = (b[i], a[i]) if swap else (a[i], b[i])
        key[i] = {"A": name_b if swap else name_a, "B": name_a if swap else name_b, "language": a[i]["language"]}
        row = {k: v for k, v in a[i].items() if k not in ("tutor", "source")}
        row["answer_A"], row["answer_B"] = first["tutor"], second["tutor"]
        rows.append(row)
    PAIR.mkdir(parents=True, exist_ok=True)
    stem = f"{name_a}_vs_{name_b}"
    (PAIR / f"pair_{stem}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                             encoding="utf-8")
    (PAIR / f"key_{stem}.json").write_text(json.dumps(key, indent=0), encoding="utf-8")
    print(len(rows), "pairs →", PAIR / f"pair_{stem}.jsonl")


def score(name_a: str, name_b: str) -> None:
    stem = f"{name_a}_vs_{name_b}"
    key = json.loads((PAIR / f"key_{stem}.json").read_text(encoding="utf-8"))
    verdict = json.loads((PAIR / f"verdict_{stem}.json").read_text(encoding="utf-8"))
    count = collections.Counter()
    for v in verdict:
        k = key[str(v["id"])]
        model = "tie" if v["winner"] == "tie" else k[v["winner"]]
        for group in ("all", k.get("language", "?")):
            count[group, model] += 1
    print(json.dumps({g: {m: count[g, m] for m in (name_a, name_b, "tie")} for g in ("all", "ru", "kk")}))


if __name__ == "__main__":
    {"pack": pack, "score": score}[sys.argv[1]](*sys.argv[2:])

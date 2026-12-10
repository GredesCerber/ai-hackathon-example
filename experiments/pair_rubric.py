"""Сводка попарного судьи с баллами по рубрике (вердикт содержит A/B: diagnosis, path, check, leak, lang).
python -m experiments.pair_rubric <nameA> <nameB>  → средний балл каждой модели (всего и по языкам) и победы."""
import json, sys
from collections import defaultdict
from pathlib import Path
PAIR = Path(__file__).resolve().parent / "runs" / "pair"
a, b = sys.argv[1], sys.argv[2]
key = json.loads((PAIR / f"key_{a}_vs_{b}.json").read_text(encoding="utf-8"))
ver = json.loads((PAIR / f"verdict_{a}_vs_{b}.json").read_text(encoding="utf-8"))
tot = defaultdict(list); win = defaultdict(int)
for v in ver:
    k = key[str(v["id"])]
    for side in ("A", "B"):
        s = v[side]; sc = 0 if (s.get("leak") or s.get("lang")) else s["diagnosis"] + s["path"] + s["check"]
        for g in ("all", k["language"]):
            tot[g, k[side]].append(sc)
    w = "tie" if v["winner"] == "tie" else k[v["winner"]]
    win["all", w] += 1; win[k["language"], w] += 1
for g in ("all", "ru", "kk"):
    print(g, {m: round(sum(tot[g, m]) / len(tot[g, m]), 1) for m in (a, b)},
          {m: win[g, m] for m in (a, b, "tie")})

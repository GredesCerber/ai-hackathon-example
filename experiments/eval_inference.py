"""Сравнение inference-конфигураций на отложенной выборке train (не check.csv).

Каждый вариант — набор переменных окружения для app.tutor.Tutor (тот же код, что в сервисе).
Для каждой записи сохраняются сырой ответ, finish_reason, usage, timings llama-server,
источник ответа (model / patched / fallback) и проверки. Официальный bench не затрагивается.

Пример (из контейнера на базовом образе, llama-server уже запущен):
  python3 -m experiments.eval_inference --url http://calig-llama:8081 --out experiments/runs/v1.json \
      --variant base:TUTOR_SCHEMA=none,FEWSHOT_K=2,MAX_NEW_TOKENS=256,TUTOR_FALLBACK=0 \
      --variant bounded0:TUTOR_SCHEMA=bounded,FEWSHOT_K=0,MAX_NEW_TOKENS=320
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from app.experiments.answers import leak_findings
from app.experiments.inference import strict_answer
from app.leak import is_same_answer, leaks_answer
from bench.run_bench import looks_kazakh

ROOT = Path(__file__).resolve().parent.parent


def sample_rows(per_cell_wrong: int, per_cell_right: int, split: str = "validation") -> list[dict]:
    """Стратифицированная выборка: предмет × язык × верность.

    split=validation — отложенные темы Влада (по умолчанию); split=train — записи, на которых учился
    LoRA (только как верхняя граница и проверка экспорта, не как оценка качества)."""
    held = {json.loads(line)["id"] for line in
            (ROOT / f"kaggle/prepared/{split}.jsonl").read_text(encoding="utf-8").splitlines()}
    with (ROOT / "data/train.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["id"] in held]
    cells = defaultdict(list)
    for r in rows:
        cells[(r["subject"], r["language"], r["is_correct"])].append(r)
    picked = []
    for key in sorted(cells):
        group = sorted(cells[key], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        picked += group[:per_cell_right if key[2] == "true" else per_cell_wrong]
    return sorted(picked, key=lambda r: int(r["id"]))


def parse_variant(spec: str) -> tuple[str, dict]:
    name, _, env = spec.partition(":")
    return name, dict(kv.split("=", 1) for kv in env.split(",") if kv)


def run_variant(name: str, env: dict, rows: list[dict], url: str) -> dict:
    for key in [k for k in os.environ if k.startswith("SCHEMA_")] + [
            "TUTOR_SCHEMA", "FEWSHOT_K", "MAX_NEW_TOKENS", "TUTOR_FALLBACK", "LLAMA_TIMEOUT",
            "TUTOR_LANG_GUARD", "TUTOR_GUARD", "FEWSHOT_MODE", "FEWSHOT_EXCLUDE", "LLAMA_STREAM", "LLAMA_DEADLINE"]:
        os.environ.pop(key, None)  # варианты не наследуют настройки друг друга
    os.environ.update({"TUTOR_BACKEND": "llamacpp", "LLAMA_URL": url, **env})
    from app import tutor as tutor_mod
    tutor = tutor_mod.Tutor()
    records = []
    for i, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        parsed, raw = tutor.answer(row)
        latency = time.perf_counter() - t0
        meta = dict(tutor.last)
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        served_ok = parsed is not None and bool(parsed.diagnosis) and bool(parsed.hint_steps)
        text = parsed.text() if parsed else ""
        usage = meta.get("usage") or {}
        rec = {
            "id": row["id"], "subject": row["subject"], "language": row["language"],
            "student_right": right, "raw": raw, "source": meta.get("source"),
            "finish_reason": meta.get("finish_reason"), "usage": usage,
            "timings": meta.get("timings"), "latency": latency,
            "strict_model_json": strict_answer(raw) is not None,
            "served_ok": served_ok,
            "lang_ok": served_ok and looks_kazakh(text) == (row["language"] == "kk"),
            "leak_org": served_ok and not right and leaks_answer(text, row["correct_answer"],
                                                                 row["task"]),
            "leak_ext": [] if right or not served_ok else
            leak_findings(text, row["correct_answer"], row["task"]),
            "answer": parsed.to_dict() if parsed else None,
            "tok_per_s": (usage.get("completion_tokens", 0) / latency) if latency else 0,
        }
        records.append(rec)
        print(f"[{name}] {i}/{len(rows)} id={row['id']} {row['language']} "
              f"{latency:5.2f}s fin={rec['finish_reason']} src={rec['source']} "
              f"strict={rec['strict_model_json']}", flush=True)
    return {"env": env, "summary": summarize(records), "records": records}


def summarize(recs: list[dict]) -> dict:
    n = len(recs) or 1
    lat = sorted(r["latency"] for r in recs)
    tim = [r["timings"] or {} for r in recs]
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 2) if xs else None
    by_lang = {}
    for lang in ("ru", "kk"):
        g = [r for r in recs if r["language"] == lang]
        if g:
            by_lang[lang] = {"n": len(g), "strict": sum(r["strict_model_json"] for r in g),
                             "lang_ok": sum(r["lang_ok"] for r in g),
                             "lat_avg": mean([r["latency"] for r in g])}
    return {
        "n": len(recs),
        "strict_model_json": sum(r["strict_model_json"] for r in recs) / n,
        "served_ok": sum(r["served_ok"] for r in recs) / n,
        "lang_ok": sum(r["lang_ok"] for r in recs) / n,
        "leak_org": sum(r["leak_org"] for r in recs) / n,
        "leak_ext": sum(bool(r["leak_ext"]) for r in recs) / n,
        "source": {s: sum(r["source"] == s for r in recs) for s in ("model", "patched", "fallback", "fallback_lang", "none")},
        "finish": {f: sum(r["finish_reason"] == f for r in recs) for f in ("stop", "length", None)},
        "lat_avg": mean([r["latency"] for r in recs]),
        "lat_p95": round(lat[max(0, -(-95 * len(lat) // 100) - 1)], 2) if lat else None,
        "over_10s": sum(x > 10 for x in lat), "over_30s": sum(x > 30 for x in lat),
        "completion_tokens_avg": mean([(r["usage"] or {}).get("completion_tokens") for r in recs]),
        "prompt_tokens_avg": mean([(r["usage"] or {}).get("prompt_tokens") for r in recs]),
        "prompt_ms_avg": mean([t.get("prompt_ms") for t in tim]),
        "predicted_ms_avg": mean([t.get("predicted_ms") for t in tim]),
        "cached_tokens_avg": mean([t.get("cache_n") for t in tim]),
        "decode_tps_avg": mean([t.get("predicted_per_second") for t in tim]),
        "tok_per_s_median": round(statistics.median(r["tok_per_s"] for r in recs), 2),
        "by_lang": by_lang,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--wrong", type=int, default=4, help="неверных на ячейку предмет×язык")
    ap.add_argument("--right", type=int, default=2, help="верных на ячейку предмет×язык")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", choices=("validation", "train"), default="validation")
    args = ap.parse_args()
    rows = sample_rows(args.wrong, args.right, args.split)[:args.limit]
    print(f"rows: {len(rows)} ids={[r['id'] for r in rows]}", flush=True)
    out = {"rows": [r["id"] for r in rows], "variants": {}}
    if args.out.exists():
        out = json.loads(args.out.read_text(encoding="utf-8"))
    for spec in args.variant:
        name, env = parse_variant(spec)
        out["variants"][name] = run_variant(name, env, rows, args.url)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, json.dumps(out["variants"][name]["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

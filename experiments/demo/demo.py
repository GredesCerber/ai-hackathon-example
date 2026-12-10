"""Живое демо для питча: шлёт записи в запущенный сервис и печатает ответ, время и проверку утечки.

Запуск (сервис уже запущен, например `make docker-run`):
    python experiments/demo/demo.py                 # 748 (ru, новая тема) и 1980 (kk, знакомая тема)
    python experiments/demo/demo.py 1173 748        # любые id из data/train.csv
    python experiments/demo/demo.py --url http://127.0.0.1:8000

Модель не видела ни одну из этих записей. 748, 155, 1173 — отложенные темы (`kaggle/prepared/validation.jsonl`);
1980 — знакомая тема, но сама запись (и её двойник) исключена из обучения ноутбуком v7 (список EXCLUDE).
На казахском новые темы слабее (155): это просадка kk, которую нашёл судья.
Только стандартная библиотека Python; кириллица уходит в UTF-8 (curl из Git Bash её ломает).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.leak import leaks_answer  # noqa: E402  тот же детектор утечек, что и в бенче организаторов


def post(url: str, payload: dict) -> tuple[dict, float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url + "/tutor", data=data,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", default=["748", "1980"])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "data" / "train.csv", encoding="utf-8"))}
    with urllib.request.urlopen(a.url + "/info", timeout=10) as r:
        info = json.loads(r.read().decode("utf-8"))
    print(f"Сервис: {info.get('backend')}, дообученная модель: {not info.get('is_base_model')}, "
          f"few-shot: {info.get('fewshot_k')}, llama.cpp {info.get('llama_build')}\n")

    for i in a.ids:
        if i not in rows:
            print(f"Нет записи с id {i} в data/train.csv\n")
            continue
        r = rows[i]
        payload = {k: r[k] for k in ("id", "subject", "language", "task", "correct_answer", "student_answer")}
        try:
            ans, dt = post(a.url, payload)
        except OSError as e:  # HTTPError/URLError — подклассы OSError
            print(f"#{i}: сервис не ответил: {e}\n")
            continue
        text = " ".join([ans.get("diagnosis", ""), *ans.get("hint_steps", []), ans.get("check_question", "")])
        leak = leaks_answer(text, r["correct_answer"], r["task"]) if r["is_correct"] != "true" else False
        print("=" * 78)
        print(f"#{i} · {r['language']} · {r['subject']} · ученик {'прав' if r['is_correct'] == 'true' else 'ошибся'}")
        print(f"Задача: {r['task']}")
        print(f"Ответ ученика: {r['student_answer']}   (верный: {r['correct_answer']})")
        print("-" * 78)
        print(f"Диагноз: {ans.get('diagnosis')}")
        for n, s in enumerate(ans.get("hint_steps", []), 1):
            print(f"  шаг {n}: {s}")
        print(f"Проверка: {ans.get('check_question')}")
        print("-" * 78)
        verdict = "ученик прав, ответ называть можно" if r["is_correct"] == "true" else ("ДА" if leak else "нет")
        print(f"{dt:.2f} с · верный ответ в тексте: {verdict}\n")


if __name__ == "__main__":
    main()

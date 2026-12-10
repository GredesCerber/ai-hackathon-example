# Caliginous · AI for Education — контекст проекта

Офлайн ИИ-репетитор на Qwen3.5-0.8B (GGUF, llama.cpp b13075, CPU). `POST /tutor` →
JSON `{diagnosis, hint_steps[2–4], check_question}` на языке записи (ru/kk), без раскрытия ответа.
Официальное ТЗ — `docs/TZ.md` (приоритет над всем остальным). Дедлайн: 10.12.2026 23:59 (UTC+5).

## Жёсткие ограничения
- Только Qwen3.5-0.8B внутри образа, без второй LM, без сети при inference.
- 4 CPU / 8 ГБ / read-only FS + `/tmp`; загрузка ≤ 60 с; среднее ≤ 10 с; > 30 с = пустой ответ.
- Образ `FROM ghcr.io/pavlentiyys/ai-hackathon-base:latest` (digest `sha256:4af61355…1a15`), ≤ 10 ГБ.
- Оценка записи: утечка / язык / формат / время → 0. Диагноз 45, путь 40, вопрос 15.
- Скорость (15 баллов): медиана (токены ответа / время ответа) по прошедшим записям.

## Правила работы
- `bench/` организаторов не менять; `BENCH_REPORT.md` не править руками.
- `check.csv` — только контрольный прогон. Подбор конфигураций — на отложенных id
  `kaggle/prepared/validation.jsonl` (`experiments/eval_inference.py`).
- Формат сообщений заморожен — см. `INTEGRATION.md`. `prompts/system.txt` не править без Влада.
- Фиксировать только измеренные результаты в `experiments/EXPERIMENTS.md`.
- Ветки: `main` (стабильно), `inference/optimization` (Дамекер), `ml/training` (Влад),
  `data/evaluation` (Аминат — пока не подключена). Без force push.

## Как запускать эксперименты (Windows + Docker)
- llama-server: контейнер на базовом образе, `--cpuset-cpus=0-3 --cpus=4 --memory=8g`.
- Харнесс/тесты: второй контейнер на том же образе (Python 3.12), ядра вне 0–3, репозиторий
  смонтирован в `/work`. Из Git Bash кириллицу через curl не слать — ломается кодировка.
- Тесты: `python3 -m unittest discover -s tests -t .`

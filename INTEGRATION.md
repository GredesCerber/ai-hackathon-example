# Интеграция: обучение ↔ inference

Договорённости между `ml/training` (Влад) и `inference/optimization` (Дамекер).
Любое изменение пунктов 1–3 согласуется в обе стороны: иначе модель учится на одном формате,
а в сервисе получает другой.

## 1. Формат сообщений (заморожен с коммита 887d161)

- Сообщения строит `app.tutor.build_messages(row, [])`: `system` = `prompts/system.txt`
  (байт в байт), `user` = `app.tutor.user_message(row)`. Few-shot в обучении нет.
- Chat template — встроенный в GGUF/токенизатор Qwen3.5, `enable_thinking=False`
  (генерация начинается после `<think>\n\n</think>\n\n`).
- Ответ ассистента — `json.dumps({...}, ensure_ascii=False)` с разделителями по умолчанию,
  порядок ключей `diagnosis`, `hint_steps`, `check_question`. Этот же порядок задаёт JSON Schema
  в сервисе (`app.tutor.answer_schema`).
- `prompts/system.txt`, `user_message`, `build_messages` правятся только вместе с переобучением.

## 2. Настройки сервиса для дообученной модели

| Переменная | Базовая модель (V1) | Дообученная модель (V2+) |
| --- | --- | --- |
| `FEWSHOT_K` | 2 (`FEWSHOT_K_BASE`). Если в `models/model.gguf` положить исходную Qwen, пересобранную ноутбуком, задать `ENV FEWSHOT_K=2` в `Dockerfile`: по пути entrypoint принял бы её за дообученную | **0** (`FEWSHOT_K_TUNED`) — выбирает `entrypoint.sh`, если `FEWSHOT_K` не задан. Так работает сдаваемый образ (LoRA, Version #8) |
| `TUTOR_SCHEMA` | `bounded` | `bounded` (проверить, не режет ли эталонные длины) |
| `MAX_NEW_TOKENS` | 320 | 320 |
| `LLAMA_TIMEOUT` | 25 | 25 (запас до 30 с лимита ТЗ) |
| `TUTOR_FALLBACK` | 1 | 1 |
| `TUTOR_LANG_GUARD` | 1 | 1 — ответ не на языке записи (или с иероглифами) заменяется шаблоном |
| `TUTOR_GUARD` | `v2` | `v2` — точечная зачистка утечек (`app/guard.py`) |
| `LLAMA_STREAM` | 1 | 1 — потоковая генерация; по дедлайну 22 с (`LLAMA_DEADLINE`) соединение рвётся, начатый JSON достраивается |
| `TUTOR_WARMUP` | 0 | 0 — прогрев меняет состояние кеша промпта и сами ответы; включать только после замера на 48 записях |
| `TUTOR_AVG_TARGET` | 8.5 | 8.5 — бюджет среднего времени: на медленном CPU дедлайн сокращается так, чтобы среднее оставалось < 10 с (ТЗ); на нормальном железе не срабатывает |

## 3. Что передаёт обучение для каждой модели

1. GGUF (`Q8_0` обязательно; `Q5_K_M`, `Q4_K_M` — для сравнения скорости/качества).
2. SHA-256 и размер каждого файла, формат квантования.
3. Git commit, ссылка и версия Kaggle-ноутбука, `pip freeze`, конфигурация, seed.
4. Train/validation loss по шагам, разбиение (`kaggle/prepared/*.jsonl`).
5. Подтверждение, что промпт обучения совпадает с тем, что рендерит llama-server
   (см. TASKS.md, задача Влада).

## 4. Подключение и проверка, какая модель реально работает

- Модель кладётся в `models/model.gguf` (в git не коммитится, прикладывается к Release).
- `docker/entrypoint.sh` печатает путь и размер загруженного файла; `GET /info` сервиса возвращает
  `model_path`, `model_bytes`, `is_base_model`, `llama_model_path`, настройки схемы и few-shot.
- Перед каждым финальным прогоном: `is_base_model` должен быть `false`, а SHA-256 в
  `BENCH_REPORT.md` совпадать с SHA из релиза.

## 5. Приёмка GGUF

```bash
bash experiments/eval_gguf.sh /c/path/to/tutor-Q8_0.gguf v2_q8      # скорость + 48 отложенных записей
python -m experiments.judge_pack pack experiments/runs/gguf_v2_q8.json v2_q8 experiments/runs/pack_v2_q8.jsonl --guard v2 --lang-guard
```

Дальше — судья по `experiments/judge_prompt.md` (калибровка: эталоны организаторов на этих 48 записях — 88.0,
исходная Qwen в сервисе V1 — 20.0) и сравнение с V1 в `experiments/EXPERIMENTS.md`.

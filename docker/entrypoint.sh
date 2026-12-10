#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

export MODEL_PATH
# Few-shot зависит от модели: дообученная училась без примеров (INTEGRATION.md), базовой
# примеры помогают держать формат. Явно заданный FEWSHOT_K имеет приоритет.
if [ "${MODEL_PATH}" = "${BASE_MODEL_PATH:-}" ]; then
  export FEWSHOT_K="${FEWSHOT_K:-${FEWSHOT_K_BASE:-2}}"
else
  export FEWSHOT_K="${FEWSHOT_K:-${FEWSHOT_K_TUNED:-0}}"
fi
# Явно пишем, какая модель запускается: базовую нельзя незаметно спутать с дообученной
echo "[entrypoint] model: ${MODEL_PATH} ($(stat -c %s "${MODEL_PATH}") bytes), FEWSHOT_K=${FEWSHOT_K}" >&2

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# -np 1: запросы идут по одному, один слот получает весь контекст и все потоки.
# --cache-ram: по умолчанию до 8 ГиБ под кеш промптов — при лимите 8 ГБ это риск OOM.
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -c "${LLAMA_CTX:-4096}" -np "${LLAMA_PARALLEL:-1}" \
  --cache-ram "${LLAMA_CACHE_RAM:-512}" --log-disable &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 1
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000

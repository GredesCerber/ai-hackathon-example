# Образ решения команды. Базовый образ организатора уже содержит llama.cpp (CPU),
# Python с зависимостями сервиса и базовую модель Qwen3.5-0.8B (/opt/models/base.gguf).
# Сборка базового образа — base/Dockerfile.
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/train.csv
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4

# Конфигурация V1.1 (experiments/EXPERIMENTS.md, разделы V1 и V1.1): ограниченная схема,
# защита языка, Answer Guardian v2, потоковая генерация с жёстким дедлайном 22 с.
# Прогрев выключен: он меняет состояние кеша промпта, и ответы расходятся с измеренными.
# FEWSHOT_K выбирает entrypoint: 2 для исходной Qwen, 0 для дообученной (INTEGRATION.md).
# Сдаём LoRA-модель из ноутбука v7 (Kaggle Version 8, SHIP="lora") в models/model.gguf,
# sha256 e835e191…. Путь не совпадает с BASE_MODEL_PATH, entrypoint выбирает K=0 (FEWSHOT_K_TUNED),
# как в замере v7lora. Для базовой модели из ноутбука (SHIP="base") нужно задать ENV FEWSHOT_K=2.
ENV TUTOR_SCHEMA=bounded \
    FEWSHOT_K_BASE=2 \
    FEWSHOT_K_TUNED=0 \
    MAX_NEW_TOKENS=320 \
    LLAMA_TIMEOUT=25 \
    TUTOR_FALLBACK=1 \
    TUTOR_LANG_GUARD=1 \
    TUTOR_GUARD=v2 \
    LLAMA_STREAM=1 \
    TUTOR_WARMUP=0 \
    TUTOR_AVG_TARGET=8.5

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]

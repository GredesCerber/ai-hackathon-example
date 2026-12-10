#!/usr/bin/env bash
# Приёмка GGUF: скорость (llama-bench) + 48 отложенных записей в конфигурации сервиса.
#   bash experiments/eval_gguf.sh /c/path/to/tutor-Q8_0.gguf v2_q8 [FEWSHOT_K] ["доп. аргументы eval_inference"]
#   модель из Docker-тома: vol:calig-models/base-Q6_K.gguf вместо пути
#   пример проверки на train: ... v3_q8_train 0 "--split train --wrong 2 --right 1"
# Результат: experiments/runs/gguf_<name>.json (+ .log, .bench.txt). Дальше — judge_pack.
# Запускать из Git Bash в корне репозитория; нужен локальный базовый образ организаторов.
set -euo pipefail
GGUF="$1"; NAME="$2"; K="${3:-0}"; EXTRA="${4:-}"
IMG=ghcr.io/pavlentiyys/ai-hackathon-base:latest
OUT="experiments/runs/gguf_${NAME}"
export MSYS_NO_PATHCONV=1
if [[ "$GGUF" == vol:* ]]; then  # vol:<docker-том>/<файл> — модель в Docker-томе (папки Windows в WSL медленные)
  SPEC="${GGUF#vol:}"; DIR="${SPEC%%/*}"; FILE="${SPEC#*/}"
  docker run --rm -v "$DIR:/m:ro" --entrypoint sh "$IMG" -c "echo sha256: \$(sha256sum /m/$FILE | cut -d' ' -f1)  size: \$(stat -c %s /m/$FILE)" | tee "${OUT}.bench.txt"
else
  DIR="$(cd "$(dirname "$GGUF")" && pwd -W)"; FILE="$(basename "$GGUF")"
  echo "sha256: $(sha256sum "$GGUF" | cut -d' ' -f1)  size: $(stat -c %s "$GGUF")" | tee "${OUT}.bench.txt"
fi
docker run --rm --cpuset-cpus=0-3 --cpus=4 --memory=8g --network none -v "$DIR:/m:ro" \
  --entrypoint /opt/llama/bin-dir/llama-bench "$IMG" -m "/m/$FILE" -t 4 -p 512 -n 128 -r 3 2>&1 \
  | grep -E "^\|" | tee -a "${OUT}.bench.txt"

docker network create calig-net >/dev/null 2>&1 || true
docker rm -f calig-gguf >/dev/null 2>&1 || true
docker run -d --name calig-gguf --network calig-net --cpuset-cpus=0-3 --cpus=4 --memory=8g \
  --memory-swap=8g --read-only --tmpfs /tmp:size=512m -v "$DIR:/m:ro" --entrypoint llama-server "$IMG" \
  -m "/m/$FILE" --host 0.0.0.0 --port 8081 -t 4 -c 4096 -np 1 --cache-ram 512 >/dev/null
for _ in $(seq 1 60); do docker logs calig-gguf 2>&1 | grep -q "listening on" && break; sleep 1; done

docker run --rm --network calig-net --cpuset-cpus=6-7 -v "$(pwd -W):/work" -w /work \
  -e PYTHONIOENCODING=utf-8 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 "$IMG" \
  -m experiments.eval_inference --url http://calig-gguf:8081 --out "${OUT}.json" $EXTRA \
  --variant "${NAME}:TUTOR_SCHEMA=bounded,FEWSHOT_K=${K},MAX_NEW_TOKENS=320,TUTOR_FALLBACK=1,TUTOR_LANG_GUARD=1,TUTOR_GUARD=v2,LLAMA_STREAM=1" \
  > "${OUT}.log" 2>&1
docker rm -f calig-gguf >/dev/null
tail -1 "${OUT}.log" | cut -c1-900

#!/usr/bin/env bash
# Локальная проверка экспорта LoRA → GGUF (см. repro_export.py). Запуск из Git Bash в корне репозитория:
#   bash experiments/kaggle/repro_export.sh /c/Users/.../models/repro [steps...]
# steps: setup base merge gen convert (по умолчанию все); loss, scale — диагностика;
#   build: ADAPTER=<путь в /w> NAME=<имя> [SCALE=1] — готовый Q8_0 в томе calig-models (для eval_gguf.sh vol:calig-models/<имя>-Q8_0.gguf). Рабочая папка (/w) содержит adapter/ и train_sample.jsonl;
# venv, кеш HF, исходники llama.cpp и промежуточные HF-папки лежат в Docker-томе calig-repro (/v) — на папке Windows pip очень медленный.
set -euo pipefail
WORK="$1"; shift; STEPS="${*:-setup base gen merge convert}"
IMG=ghcr.io/pavlentiyys/ai-hackathon-base:latest
export MSYS_NO_PATHCONV=1
REPO="$(pwd -W)"; WDIR="$(cd "$WORK" && pwd -W)"
in_box() {
  docker run --rm --cpuset-cpus=4-7 --memory=6g -v "$WDIR:/w" -v calig-repro:/v -v calig-models:/mm -v "$REPO/experiments/kaggle:/src:ro" \
    -e HF_HOME=/v/hf -e PYTHONIOENCODING=utf-8 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint bash "$IMG" -c "$1"
}
for step in $STEPS; do
  echo "== $step $(date +%T)"
  case "$step" in
    setup) in_box 'set -e; cd /v
      [ -x venv/bin/python ] || { python3 -m pip install -q --break-system-packages --target /v/vtool virtualenv
        PYTHONPATH=/v/vtool python3 -m virtualenv -q /v/venv; }
      venv/bin/pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
      venv/bin/pip install -q transformers==5.2.0 peft==0.18.1 accelerate==1.12.0 safetensors sentencepiece protobuf numpy
      [ -d llama.cpp-b13075 ] || python3 -c "import urllib.request,tarfile,io; tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(\"https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13075.tar.gz\").read())).extractall(\"/v\", filter=\"data\")"
      venv/bin/pip install -q --no-deps ./llama.cpp-b13075/gguf-py
      venv/bin/python -c "import torch,transformers,peft; print(torch.__version__, transformers.__version__, peft.__version__)"' ;;
    base|merge|gen|loss|scale) in_box "cd /v && venv/bin/python /src/repro_export.py $step" ;;
    build) : "${ADAPTER:?} ${NAME:?}"; SCALE="${SCALE:-1}"  # адаптер → слияние ×SCALE → F16 → Q8_0 в томе calig-models
      in_box "set -e; cd /v; venv/bin/python /src/repro_export.py build $ADAPTER $NAME $SCALE
        venv/bin/python llama.cpp-b13075/convert_hf_to_gguf.py hf_$NAME --outtype f16 --outfile /mm/$NAME-f16.gguf 2>&1 | tail -1
        /opt/llama/bin-dir/llama-quantize /mm/$NAME-f16.gguf /mm/$NAME-Q8_0.gguf Q8_0 4 2>&1 | tail -1
        rm -rf hf_$NAME /mm/$NAME-f16.gguf; ls -l /mm/$NAME-Q8_0.gguf" ;;
    convert) in_box 'set -e; cd /v
      for d in hf_base_rt hf_v3_merged; do if [ -d $d ] && [ ! -f /w/$d-f16.gguf ]; then
        venv/bin/python llama.cpp-b13075/convert_hf_to_gguf.py $d --outtype f16 --outfile /w/$d-f16.gguf 2>&1 | tail -3; fi; done; ls -l /w/*.gguf' ;;
  esac
done

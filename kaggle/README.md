# Обучение репетитора Qwen3.5-0.8B

**Модель в образе собирает [qwen35_tutor_release.ipynb](qwen35_tutor_release.ipynb).** Это [Version #8](https://www.kaggle.com/code/punyzxc/qwen35-tutor-lora-run2?scriptVersionId=380728884) ноутбука punyzxc/qwen35-tutor-lora-run2 на Kaggle (`SHIP = "lora"`, код из этого репозитория, коммит `887d161`). Ноутбук обучает LoRA r16, 0.5 эпохи, 98 шагов, 1557 записей `train` (без 48 отложенных записей и 40 их дублей), сливает адаптер с FP32-базой и экспортирует (FP16 → GGUF → Q8_0, llama.cpp b13075). Результат — `tutor-Q8_0.gguf`, 811 841 152 байт, SHA-256 `e835e1914502a8bd05c89c83b1aaf629e3b994c99decd6709c104fe318cf95b6`; этот файл и есть `models/model.gguf`. Ноутбук получен из `qwen35_tutor.ipynb` скриптом `python experiments/kaggle/patch_notebook_v7.py kaggle/qwen35_tutor.ipynb <out> lora 887d161e5e9c0f26b21f3d0b074142d4d34f5585 0.5` (на Windows результат побайтно совпадает с файлом здесь, SHA-256 `0f70bedb…`). Как выбирали между LoRA и исходной моделью — в [дневнике 10.12](../experiments/JOURNAL_2026-12-10.md). Ниже описан исходный ноутбук обучения.

Импортируйте [qwen35_tutor.ipynb](qwen35_tutor.ipynb) в Kaggle, выберите **GPU T4 ×2** и включите **Internet**. Запуск по умолчанию использует закреплённый шаблон организаторов и код, включённый в ноутбук. Для командного прогона укажите публичный GitHub-репозиторий и полный SHA коммита в `TEAM_REPO` и `TEAM_COMMIT`. Один процесс использует одну T4, FP16 на T4 и BF16 на GPU с поддержкой BF16.

1. `Run All` подготавливает датасет из `data/train.csv`, обучает LoRA на оригинальной chat-разметке без thinking и считает loss на отдельных темах.
2. Результаты лежат в `/kaggle/working/<RUN_NAME>`. Для продолжения подключите артефакт предыдущего прогона с `training.json` и `checkpoints/checkpoint-N`, укажите путь в `RESUME_CHECKPOINT` и выберите новое имя запуска. Для двухшаговой диагностики используется отдельная папка с суффиксом `-smoke`.
3. Экспорт сливает PEFT-адаптер с FP32-базой на CPU, сохраняет FP16 и конвертирует веса в llama.cpp `b13075`. Скрипт проверяет SHA архива llama.cpp и загружает каждый созданный GGUF тем же CPU-рантаймом. В manifest сохраняются хеш адаптера, три хеша GGUF, размеры, время загрузки и число сгенерированных токенов при smoke-проверке.
4. Сравните `tutor-Q8_0.gguf`, `tutor-Q5_K_M.gguf` и `tutor-Q4_K_M.gguf` на валидации. Выбранный GGUF из полного запуска поместите в `models/model.gguf`. Сформируйте отчёт полным исходным бенчмарком через Docker и сохраняйте `BENCH_REPORT.md` как сгенерирован. Показатели исходного rule и исходной Qwen лежат отдельно в [журнале](../experiments/EXPERIMENTS.md).

## Локальное воспроизведение датасета

```powershell
py -3.12 -X utf8 -m kaggle.prepare
py -3.12 -X utf8 -m kaggle.build_notebook
```

В `prepared/` лежат обе выборки в JSONL, идентификаторы строк и двуязычных групп, а также JSON-аудит. Исключение темы относится только к измерению обобщения. Шаблон организаторов при запуске сам берёт свои первые few-shot из исходного CSV.

Для 16-битного режима, загрузки семейства Qwen3.5 и настройки языковых слоёв использованы [официальное руководство Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune) и [ноутбук Unsloth для 0.8B](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_%280_8B%29_Vision.ipynb). Подготовка меток и обучение используют [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer). Входные веса закреплены в [репозитории Qwen](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17).

## Воспроизведение исходных прогонов

В свежем клоне коммита `47ee88cb827f179e6b2e645b6020c34e9a7ec295` с `core.autocrlf=false` установите [версии окружения](../experiments/baselines/baseline-python-lock.txt) в отдельное окружение Python 3.12. Для rule выполните `python -m bench.run_bench --csv data/check.csv --out rule.json` с `TUTOR_BACKEND=rule`.

Для Docker соберите контейнер с официальным digest и запустите HTTP-бенч из второго контейнера во внутренней сети. Пример для PowerShell в свежем клоне.

```powershell
docker build --build-arg BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base@sha256:4af6135594bb1882ff54876f0b6db93e9eb18933b731263d207011e195d61a15 -t ai-education-baseline .
docker network create --internal ai-education-eval
docker run -d --name ai-education-tutor --network ai-education-eval --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:size=512m ai-education-baseline
docker exec ai-education-tutor curl -fsS http://127.0.0.1:8000/health
$checkout = (Get-Location).Path
docker run --rm --network ai-education-eval --read-only -e PYTHONDONTWRITEBYTECODE=1 --mount "type=bind,source=$checkout,target=/work" -w /work --entrypoint python3 ai-education-baseline -m bench.run_bench --url http://ai-education-tutor:8000 --csv data/check.csv --out qwen.json
docker stop ai-education-tutor
```

## Применение ИИ при разработке

OpenAI Codex изучал шаблон, запускал исходные прогоны, анализировал открытые CSV и писал код подготовки данных, SFT, экспорта и независимые экспериментальные компоненты. Эталонные объяснения предоставлены организаторами. В inference предусмотрена только Qwen3.5-0.8B.

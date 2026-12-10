# Сдача решения Caliginous · чек-лист и черновик релиза

Код-фриз — **10.12.2026, 23:59**. Жюри собирает образ само: последний коммит до срока плюс `model.gguf` из релиза (`docs/TZ.md`, «Что сдаёт команда»). Работу без любого обязательного пункта не оценивают.

Push, merge в `main`, создание релиза и отправку формы делает или подтверждает Дамекер.

## Порядок

Каждый шаг опирается на предыдущий.

1. [ ] **`BENCH_REPORT.md`** — полный прогон бенча организаторов на `data/check.csv` против образа с `models/model.gguf` (SHA-256 ниже). Файл не правится руками; коммитится как есть. Проверить, что в отчёте SHA-256 модели = `e835e191…b6`.
2. [ ] **Ветка готова**: в `inference/optimization` закоммичены `BENCH_REPORT.md`, `kaggle/qwen35_tutor_release.ipynb` вместе с `.gitattributes`, `kaggle/README.md`, `INTEGRATION.md`, README, этот файл, `Dockerfile` без `ENV FEWSHOT_K=2` (для LoRA entrypoint выбирает K=0).
3. [ ] **Push** `inference/optimization`.
4. [ ] **Merge PR #1 в `main`** (https://github.com/GredesCerber/ai-hackathon-example/pull/1). Сейчас `main` = `887d161`, без сервиса V1/V1.1. Жюри соберёт `main`.
   - Коммит `887d161` должен остаться в истории: ноутбук релиза клонирует репозиторий именно на нём (`TEAM_COMMIT`). Merge без force push его сохраняет.
5. [ ] **Релиз** в репозитории с файлом **`model.gguf`** (черновик ниже). Kaggle отдаёт файл под именем `tutor-Q8_0.gguf` — при загрузке переименовать.
6. [ ] **Проверка релиза**: скачать `model.gguf` из релиза, сверить SHA-256 и размер.
7. [ ] **Kaggle**: ноутбук публичный, ссылка открывается без входа (проверить в приватном окне). В форме и README давать ссылку с версией: https://www.kaggle.com/code/punyzxc/qwen35-tutor-lora-run2?scriptVersionId=380728884. Без `?scriptVersionId` Kaggle показывает последнюю версию; если после #8 появятся новые, она уже не совпадёт с моделью в образе.
8. [ ] **Google-форма** (ниже) — до 23:59.

## Данные для формы

| Пункт | Значение |
| --- | --- |
| GitHub-репозиторий | https://github.com/GredesCerber/ai-hackathon-example (публичный, MIT) |
| Релиз с `model.gguf` | ссылка на релиз после шага 5 |
| Kaggle-ноутбук | https://www.kaggle.com/code/punyzxc/qwen35-tutor-lora-run2?scriptVersionId=380728884 — Version #8, `SHIP = "lora"` (ссылка закреплена на версии) |
| `BENCH_REPORT.md` | файл из корня репозитория после шага 1 (прикрепить к форме) |
| Отчёт об ИИ-инструментах | [AI_USAGE.md](../AI_USAGE.md) |

## Модель

| Поле | Значение |
| --- | --- |
| Файл | `model.gguf` (в Output Kaggle — `tutor-Q8_0.gguf`) |
| Модель | Qwen3.5-0.8B + LoRA r16, 0.5 эпохи, 98 шагов, 1557 записей `train` (без 48 отложенных записей и 40 их дублей), слита с базой; Q8_0, llama.cpp b13075 |
| Размер | 811 841 152 байт |
| SHA-256 | `e835e1914502a8bd05c89c83b1aaf629e3b994c99decd6709c104fe318cf95b6` (адаптер: `c7bc63d03324621ff2da32ee69c51dc38192165dc6486ca9a1c7a52a06c2265f`) |
| Kaggle | Version #8 (`scriptVersionId=380728884`, 1753 с, GPU T4 ×2), `RUN_NAME = qwen35-release-lora` |
| Ноутбук в репозитории | `kaggle/qwen35_tutor_release.ipynb`, SHA-256 `0f70bedb4f3552ec71e3eee7f8d768e677114201e3b68c5e8cd1f8a7201be3c0` (байты как загружены в Kaggle, с CRLF; в `.gitattributes` файл помечен `-text`, git их не меняет) |

Проверка SHA-256 в PowerShell:

```powershell
Get-FileHash models\model.gguf -Algorithm SHA256
```

## Черновик релиза

- **Тег:** `v1.0` (на коммите `main` после merge PR #1)
- **Название:** `Caliginous · Qwen3.5-0.8B Q8_0 (Kaggle Version #8)`
- **Файл:** `model.gguf`

Текст:

```markdown
Модель для образа решения: положите `model.gguf` в `models/` и соберите образ (`make docker-build`).

- Qwen3.5-0.8B, дообученная в Kaggle: LoRA r16, 0.5 эпохи, 98 шагов, 1557 записей `train` (без 48 отложенных записей и 40 их дублей). Адаптер слит с базой; GGUF Q8_0, llama.cpp b13075.
- Собрана Kaggle-ноутбуком https://www.kaggle.com/code/punyzxc/qwen35-tutor-lora-run2?scriptVersionId=380728884 (Version #8,
  `SHIP = "lora"`, код этого репозитория, коммит 887d161). Копия ноутбука — `kaggle/qwen35_tutor_release.ipynb`.
- Размер 811 841 152 байт, SHA-256 `e835e1914502a8bd05c89c83b1aaf629e3b994c99decd6709c104fe318cf95b6`.
- Сервис: ограниченная JSON Schema, защита от утечки ответа и от смены языка, без few-shot,
  потоковая генерация с дедлайном 22 с. Подробности — README, раздел «Решение команды Caliginous».
- Метрики на `data/check.csv` — `BENCH_REPORT.md` в корне репозитория.

Выбор между LoRA и исходной моделью — слепой попарный судья по рубрике ТЗ на темах из обучения и на новых темах;
таблицы и выводы — `experiments/JOURNAL_2026-12-10.md`.
```

Команда для создания релиза (запускать только после шагов 1–4; текст выше сохранить в `release-notes.md` вне репозитория; файл модели должен называться `model.gguf`):

```powershell
gh release create v1.0 models\model.gguf --target main --title "Caliginous · Qwen3.5-0.8B Q8_0 (Kaggle Version #8)" --notes-file release-notes.md
```

## Если в последний момент возвращаемся к исходной модели (Version #7)

- Вернуть `ENV FEWSHOT_K=2` в `Dockerfile` (коммит b1da887).
- Заново: `BENCH_REPORT.md`, SHA-256 `d7f3ba1f…` во всех местах этого файла, README и релиза, ссылка `?scriptVersionId=380727538`, копия ноутбука в `kaggle/` (SHA-256 `8b3aa11b…`).

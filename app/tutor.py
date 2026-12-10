"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
LOGGER = logging.getLogger(__name__)


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


def answer_schema(mode: str) -> dict | None:
    """JSON Schema для ограниченной генерации в llama-server (response_format).

    none    — без ограничений (как в шаблоне);
    schema  — только структура: три обязательных поля, 2–4 непустые подсказки;
    bounded — структура + верхние границы длины строк: модель не может «зациклиться»
              внутри строки, а объём ответа (и время) ограничен сверху.
    Порядок полей совпадает с обучающими ответами SFT (diagnosis, hint_steps, check_question).
    """
    if mode not in ("none", "schema", "bounded"):
        raise ValueError(f"TUTOR_SCHEMA={mode!r}: ожидается none, schema или bounded")
    if mode == "none":
        return None
    def text(lo: int, hi: int | None) -> dict:
        return {"type": "string", "minLength": lo, **({"maxLength": hi} if hi else {})}
    bounded = mode == "bounded"
    return {
        "type": "object",
        "properties": {
            "diagnosis": text(8, int(os.getenv("SCHEMA_DIAG_MAX", "140")) if bounded else None),
            "hint_steps": {"type": "array", "minItems": 2,
                           "maxItems": int(os.getenv("SCHEMA_HINTS_MAX", "3")) if bounded else 4,
                           "items": text(8, int(os.getenv("SCHEMA_HINT_MAX", "120"))
                                         if bounded else None)},
            "check_question": text(8, int(os.getenv("SCHEMA_CHECK_MAX", "120"))
                                   if bounded else None),
        },
        "required": ["diagnosis", "hint_steps", "check_question"],
        "additionalProperties": False,
    }


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions).

    TUTOR_SCHEMA   none | schema | bounded — ограниченная генерация (см. answer_schema)
    MAX_NEW_TOKENS лимит токенов ответа
    LLAMA_TIMEOUT  тайм-аут запроса, с: должен быть меньше 30 с лимита ТЗ
    """

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.session.trust_env = False  # без прокси: сервер всегда локальный
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))
        self.timeout = float(os.getenv("LLAMA_TIMEOUT", "25"))
        self.schema = answer_schema(os.getenv("TUTOR_SCHEMA", "none").strip().lower())
        self.last: dict = {}
        # бюджет среднего времени (см. deadline_for_next): сколько ответов отдано и за сколько
        self.served, self.spent = 0, 0.0

    def deadline_for_next(self) -> float:
        """Дедлайн очередного запроса так, чтобы среднее время по всем запросам процесса
        не превышало TUTOR_AVG_TARGET (ТЗ: в среднем ≤ 10 с) даже на медленном CPU.

        deadline = min(LLAMA_DEADLINE, max(LLAMA_DEADLINE_MIN, target·(n + window) − потрачено)). Отсюда среднее ≤ target + target·(window − 1)/n: для 8.5 с и окна 3 —
        не больше 9.4 с уже на 20 записях. На обычном железе бюджет не срабатывает: холодный
        первый запрос получает 25.5 с (выше 22), дальше запас только растёт.
        """
        deadline = float(os.getenv("LLAMA_DEADLINE", str(self.timeout - 3)))
        target = float(os.getenv("TUTOR_AVG_TARGET", "8.5"))
        if target <= 0:
            return deadline
        window = float(os.getenv("TUTOR_AVG_WINDOW", "3"))
        budget = target * (self.served + window) - self.spent
        return min(deadline, max(float(os.getenv("LLAMA_DEADLINE_MIN", "4")), budget))

    def warmup(self, fewshot: list[dict]) -> float:
        """Один короткий запрос при старте: llama-server кеширует общий префикс промпта
        (system + few-shot), и первый настоящий запрос не платит за его prefill (~4 с)."""
        import time

        row = {"language": "ru", "subject": "math", "task": "2 + 2", "correct_answer": "4",
               "student_answer": "5"}
        start = time.perf_counter()
        payload = {"messages": build_messages(row, fewshot), "temperature": 0, "max_tokens": 2,
                   "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        if self.schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"schema": self.schema}}
        self.session.post(self.url, timeout=(2, 10), json=payload).raise_for_status()
        return time.perf_counter() - start

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        self.last = {}  # метаданные прошлого запроса не должны пережить ошибку
        payload = {
            "messages": build_messages(row, fewshot),
            "temperature": 0, "max_tokens": self.max_tokens, "cache_prompt": True,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"schema": self.schema}}
        if os.getenv("LLAMA_STREAM", "1") == "1":
            import time

            start = time.perf_counter()
            try:
                return self._generate_stream(payload, self.deadline_for_next())
            finally:
                self.served += 1
                self.spent += time.perf_counter() - start
        resp = self.session.post(self.url, timeout=(2, self.timeout), json=payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        self.last = {"finish_reason": choice.get("finish_reason"),
                     "usage": data.get("usage", {}), "timings": data.get("timings", {})}
        return choice["message"]["content"]

    def _generate_stream(self, payload: dict, deadline: float) -> str:
        """Потоковая генерация с жёстким дедлайном LLAMA_DEADLINE (с).

        Поток читается в отдельной нити; основная ждёт её не дольше дедлайна и забирает то,
        что успело прийти, — даже если чтение сокета заблокировано (сервер замолчал).
        Нить по флагу закрывает соединение, llama-server отменяет задачу. Начатый, но не
        законченный JSON (дедлайн, `length`, обрыв потока) достраивается (app.salvage).
        """
        import threading
        import time

        from app.salvage import salvage_json

        start = time.perf_counter()
        parts: list[str] = []
        state: dict = {"finish": None, "tail": {}, "error": None, "resp": None}
        stop = threading.Event()
        payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}

        def read() -> None:
            try:
                resp = self.session.post(self.url, timeout=(2, deadline), json=payload,
                                         stream=True)
                state["resp"] = resp
                with resp:
                    resp.raise_for_status()
                    # chunk_size=1: без буфера, иначе обрыв теряет хвост ответа
                    for line in resp.iter_lines(chunk_size=1):
                        if stop.is_set():
                            break
                        if not line.startswith(b"data: ") or line == b"data: [DONE]":
                            continue
                        chunk = json.loads(line[6:])
                        for choice in chunk.get("choices") or []:
                            parts.append((choice.get("delta") or {}).get("content") or "")
                            state["finish"] = choice.get("finish_reason") or state["finish"]
                        for key in ("usage", "timings"):
                            if chunk.get(key):
                                state["tail"][key] = chunk[key]
            except Exception as exc:  # noqa: BLE001 — разбирается в основной нити
                state["error"] = exc

        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        worker.join(max(0.0, deadline - (time.perf_counter() - start)))
        expired = worker.is_alive()
        if expired:
            stop.set()
            _abort_socket(state["resp"])
        raw = "".join(list(parts))
        finish = state["finish"]
        if expired and finish is None:
            finish = "deadline"
        elif state["error"] is not None:
            if not raw.strip():
                raise state["error"]
            finish = finish or "error"
        self.last = {"finish_reason": finish, "usage": state["tail"].get("usage", {}),
                     "timings": state["tail"].get("timings", {}), "deadline": round(deadline, 2)}
        if finish != "stop":
            salvaged = salvage_json(raw)
            self.last["salvaged"] = salvaged is not None
            if salvaged is not None:
                return json.dumps(salvaged, ensure_ascii=False)
        return raw


def _abort_socket(resp) -> None:
    """Рвёт соединение, не дожидаясь нити, которая заблокирована в чтении: resp.close() из
    другой нити ждёт замок буфера (до read timeout), а shutdown сокета будит recv сразу,
    и llama-server видит разрыв и отменяет задачу."""
    import socket

    if resp is None:
        return
    sock = getattr(getattr(resp.raw, "connection", None), "sock", None)  # urllib3 2.x
    if sock is None:
        try:
            sock = resp.raw._fp.fp.raw._sock  # noqa: SLF001 — запасной путь (http.client)
        except AttributeError:
            return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        # FEWSHOT_MODE=static — первые примеры из train (шаблон), retrieval — похожие на запись
        self.retriever = None
        if os.getenv("FEWSHOT_MODE", "static") == "retrieval" and k > 0:
            from app.retrieval import ExampleRetriever
            self.retriever, self.k = ExampleRetriever(), k
            self.fewshot = []
        else:
            self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (разобранный ответ или None, сырой текст модели).

        При TUTOR_FALLBACK=1 (по умолчанию) ответ никогда не бывает пустым: если модель не
        уложилась во время, сломала формат или детектор утечек вырезал поле, недостающие
        части заполняются шаблоном на языке записи. Источник пишется в self.last["source"].
        """
        self.last = {"source": "model"}
        try:
            fewshot = (self.retriever.examples(row, self.k) if self.retriever is not None
                       else self.fewshot)
            raw = self.backend.generate(row, fewshot)
        except Exception as exc:  # noqa: BLE001 — тайм-аут/HTTP-ошибка: ответ всё равно нужен
            raw = f"ERROR: {type(exc).__name__}: {exc}"
        self.last.update(getattr(self.backend, "last", {}) or {})
        parsed = parse_answer(raw)
        if parsed is not None:
            guarded = None
            if os.getenv("TUTOR_GUARD", "v1") == "v2":
                try:
                    from app.guard import guard_answer
                    guarded, self.last["guard_touched"] = guard_answer(parsed, row)
                except Exception as exc:  # noqa: BLE001 — сбой guard не должен давать HTTP 500
                    self.last["guard_error"] = f"{type(exc).__name__}: {exc}"
            parsed = guarded if guarded is not None else remove_leaks(parsed, row)
        if parsed is None:
            self.last["source"] = "none"
        # rule-бэкенд — эталон шаблона, его ответы не дополняем
        if os.getenv("TUTOR_FALLBACK", "1") == "1" and not isinstance(self.backend, RuleBackend):
            if parsed is not None and os.getenv("TUTOR_REPEAT_GUARD", "0") == "1":
                repeated_fields = drop_repeated_fields(parsed)
                if repeated_fields:
                    self.last["repeat_fields"] = repeated_fields
                    LOGGER.warning("Removed repeated fields for request %s: %s", row.get("id"), repeated_fields)
            parsed, self.last["source"] = complete_answer(
                parsed, row, lang_guard=os.getenv("TUTOR_LANG_GUARD", "0") == "1")
        return parsed, raw


# ---------------------------------------------------------------- страховка формата

_FALLBACK = {
    ("kk", True): ("Жауабың дұрыс: шешу жолың есептің шартына сәйкес келеді.",
                   ["Қандай ереже немесе формула қолданғаныңды атап шық.",
                    "Әр қадамның неге дұрыс екенін өз сөзіңмен түсіндір."],
                   "Осы тәсіл басқа сандармен де жұмыс істей ме?"),
    ("kk", False): ("Жауабың дұрыс емес: шешудің бір қадамында қате кеткен.",
                    ["Тапсырманың шартын қайта оқып, не берілгенін және не табу керегін жаз.",
                     "Қолданған формуланы тексеріп, әр қадамды жеке есепте."],
                    "Қай қадамда қателескеніңді таба аласың ба?"),
    ("ru", True): ("Ответ верный: ход решения соответствует условию задачи.",
                   ["Назови правило или формулу, которые ты применил.",
                    "Объясни своими словами, почему верен каждый шаг."],
                   "Сработает ли твой способ с другими числами?"),
    ("ru", False): ("Ответ неверный: в одном из шагов решения допущена ошибка.",
                    ["Перечитай условие и выпиши, что дано и что нужно найти.",
                     "Проверь применённую формулу и пересчитай каждый шаг отдельно."],
                    "На каком шаге могла появиться ошибка?"),
}


_KK_LETTERS = set("әғқңөұүһі")  # то же правило, что в bench/run_bench.py: looks_kazakh


_FOREIGN_SCRIPT = re.compile(r"[　-ヿ㐀-鿿가-힯＀-￯]")  # CJK, кана, хангыль, полноширинные знаки


def wrong_language(text: str, lang: str) -> bool:
    """Правило бенча (казахские буквы есть ⇔ запись kk) + иероглифы, которые Qwen иногда
    вставляет посреди русского текста (судья считает это нарушением языка)."""
    if _FOREIGN_SCRIPT.search(text):
        return True
    return any(ch in _KK_LETTERS for ch in text.lower()) != (lang == "kk")


def _norm_hint(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


_REPEAT_TOKENS = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")


def has_repetition_loop(text: str) -> bool:
    """Detect consecutive repeated words or short phrases inside one response field."""
    tokens = _REPEAT_TOKENS.findall(text.casefold())
    for width, repetitions in ((1, 4), (2, 3), (3, 3), (4, 3)):
        span = width * repetitions
        for start in range(len(tokens) - span + 1):
            pattern = tokens[start:start + width]
            if all(len(word) > 1 and word.isalpha() for word in pattern):
                if tokens[start:start + span] == pattern * repetitions:
                    return True
    return False


def drop_repeated_fields(answer: TutorAnswer) -> list[str]:
    """Discard only looping fields so format recovery can keep the remaining text."""
    removed = []
    for field in ("diagnosis", "check_question"):
        if has_repetition_loop(getattr(answer, field)):
            setattr(answer, field, "")
            removed.append(field)
    clean_hints = []
    for index, hint in enumerate(answer.hint_steps):
        if has_repetition_loop(hint):
            removed.append(f"hint_steps[{index}]")
        else:
            clean_hints.append(hint)
    answer.hint_steps = clean_hints
    return removed


def dedupe_hints(hints: list[str], threshold: float = 0.9) -> list[str]:
    """Убирает повторы подсказок (исходная модель часто пишет один шаг 2–3 раза: судья
    оценивает такой путь в ~3 из 40 против ~12 у остальных). Порог 0.9: в 2 000 эталонов train
    максимальное сходство подсказок 0.81 (при 0.8 ложно срабатывало на 16 эталонах)."""
    from difflib import SequenceMatcher

    kept: list[str] = []
    for hint in hints:
        if all(SequenceMatcher(None, _norm_hint(hint), _norm_hint(k)).ratio() <= threshold
               for k in kept):
            kept.append(hint)
    return kept


def complete_answer(ans: TutorAnswer | None, row: dict,
                    lang_guard: bool = False) -> tuple[TutorAnswer, str]:
    """Дополняет пустые/недостающие поля шаблоном. Возвращает (ответ, источник).

    lang_guard: ответ модели не на языке записи (по правилу бенча) целиком заменяется
    шаблоном — за неверный язык запись получает 0, шаблон хотя бы не обнуляется.
    """
    lang = "kk" if row.get("language") == "kk" else "ru"
    diag, hints, check = _FALLBACK[(lang, is_same_answer(row["student_answer"],
                                                         row["correct_answer"]))]
    if ans is None:
        return TutorAnswer(diag, list(hints), check), "fallback"
    if lang_guard and wrong_language(ans.text(), lang):
        return TutorAnswer(diag, list(hints), check), "fallback_lang"
    patched = False
    if not ans.diagnosis:
        ans.diagnosis, patched = diag, True
    unique = dedupe_hints(ans.hint_steps)
    if len(unique) < len(ans.hint_steps):
        ans.hint_steps, patched = unique, True
    if len(ans.hint_steps) < 2:
        ans.hint_steps = (ans.hint_steps + [h for h in hints if h not in ans.hint_steps])[:2]
        patched = True
    if len(ans.hint_steps) > 4:
        ans.hint_steps, patched = ans.hint_steps[:4], True
    if not ans.check_question:
        ans.check_question, patched = check, True
    return ans, "patched" if patched else "model"

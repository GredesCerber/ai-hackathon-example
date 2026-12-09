"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


def model_info() -> dict:
    """Какая модель реально загружена: путь из entrypoint, размер и ответ llama-server."""
    path = os.getenv("MODEL_PATH", "")
    info = {"backend": os.getenv("TUTOR_BACKEND", "rule"), "model_path": path,
            "is_base_model": bool(path) and path == os.getenv("BASE_MODEL_PATH"),
            "tutor_schema": os.getenv("TUTOR_SCHEMA", "none"),
            "fewshot_k": len(tutor.fewshot),
            "lang_guard": os.getenv("TUTOR_LANG_GUARD", "0") == "1",
            "guard": os.getenv("TUTOR_GUARD", "v1")}
    if path and Path(path).exists():
        info["model_bytes"] = Path(path).stat().st_size
    if info["backend"] == "llamacpp":
        try:
            props = tutor.backend.session.get(os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/props",
                                              timeout=2).json()
            info["llama_model_path"] = props.get("model_path")
            info["llama_build"] = props.get("build_info")
        except Exception as exc:  # noqa: BLE001
            info["llama_error"] = str(exc)
    return info


# entrypoint запускает сервис после готовности llama-server, так что тут модель уже видна
print(f"[tutor] model: {model_info()}", file=sys.stderr, flush=True)
def _warmup() -> None:
    try:
        print(f"[tutor] warmup: {tutor.backend.warmup(tutor.fewshot):.2f}s", file=sys.stderr,
              flush=True)
    except Exception as exc:  # noqa: BLE001 — прогрев необязателен
        print(f"[tutor] warmup failed: {exc}", file=sys.stderr, flush=True)


# Прогрев в фоне: готовность сервиса не ждёт его, а первый запрос встанет за ним в очередь
# llama-server (один слот) и заплатит не больше, чем без прогрева.
if hasattr(tutor.backend, "warmup") and os.getenv("TUTOR_WARMUP", "1") == "1":
    import threading

    threading.Thread(target=_warmup, daemon=True).start()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    if os.getenv("TUTOR_BACKEND", "rule") == "llamacpp":
        try:
            tutor.backend.session.get(os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/health",
                                      timeout=2).raise_for_status()
        except Exception:  # noqa: BLE001 — модель ещё грузится
            return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok"}


@app.get("/info")
def info():
    return model_info()


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()

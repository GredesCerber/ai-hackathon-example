"""Optional strict decoding and llama.cpp HTTP transport for validation experiments."""

import json
import time

import requests

from app.tutor import TutorAnswer, build_messages

SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 1},
        "hint_steps": {"type": "array", "minItems": 2, "maxItems": 4,
                       "items": {"type": "string", "minLength": 1}},
        "check_question": {"type": "string", "minLength": 1},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return result


def strict_answer(raw):
    try:
        data = json.loads(raw, object_pairs_hook=_object)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.keys() != SCHEMA["properties"].keys():
        return None
    hints = data["hint_steps"]
    if not isinstance(hints, list) or not 2 <= len(hints) <= 4:
        return None
    if not all(isinstance(item, str) and item.strip()
               for item in (data["diagnosis"], *hints, data["check_question"])):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [hint.strip() for hint in hints],
                       data["check_question"].strip())


class ConstrainedLlama:
    def __init__(self, url, *, max_tokens=192, request_timeout=27, grammar=True):
        self.session = requests.Session()
        self.session.trust_env = False
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.max_tokens = max_tokens
        self.timeout = request_timeout
        self.grammar = grammar

    def generate(self, row, examples=()):
        payload = {
            "messages": build_messages(row, examples), "temperature": 0,
            "max_tokens": self.max_tokens, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.grammar:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
        started = time.perf_counter()
        response = self.session.post(self.url, timeout=(2, self.timeout), json=payload)
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        return {
            "raw": choice["message"]["content"], "finish_reason": choice["finish_reason"],
            "elapsed_s": time.perf_counter() - started, "usage": result.get("usage", {}),
        }

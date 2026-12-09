"""Потоковый режим: жёсткий дедлайн при зависшем сервере и достройка оборванного JSON."""

import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from app import tutor as T

PREFIX = ['{"diagnosis": "Ученик перепутал знак при переносе слагаемого.", ',
          '"hint_steps": ["Перенеси слагаемое в другую часть.", "Смени ег']


class _Stalling(BaseHTTPRequestHandler):
    stall = 5.0

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for piece in PREFIX:
                chunk = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
            time.sleep(self.stall)  # сервер замолчал посреди ответа
        except OSError:
            pass

    def log_message(self, *args):
        pass


class StreamDeadline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Stalling)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_stalled_stream_is_cut_and_salvaged(self):
        env = {"LLAMA_URL": f"http://127.0.0.1:{self.server.server_port}", "LLAMA_STREAM": "1",
               "LLAMA_DEADLINE": "1", "LLAMA_TIMEOUT": "25", "TUTOR_SCHEMA": "bounded"}
        with mock.patch.dict(os.environ, env):
            backend = T.LlamaCppBackend()
            row = {"language": "ru", "subject": "math", "task": "x + 2 = 5",
                   "correct_answer": "3", "student_answer": "7"}
            start = time.perf_counter()
            raw = backend.generate(row, [])
            elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 2.5)
        self.assertEqual(backend.last["finish_reason"], "deadline")
        data = json.loads(raw)
        self.assertEqual(data["hint_steps"], ["Перенеси слагаемое в другую часть."])
        self.assertTrue(data["diagnosis"].startswith("Ученик перепутал"))


if __name__ == "__main__":
    unittest.main()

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


class _Fake(BaseHTTPRequestHandler):
    """Режим — первый сегмент пути (LLAMA_URL=http://host:port/<режим>):
    stall — весь префикс и тишина; gap — второй кусок через 1.5 с, потом тишина (read timeout
    отсчитывается заново от последнего байта); length — обрыв по лимиту; error — HTTP 500."""

    def _send(self, piece, finish=None):
        chunk = {"choices": [{"delta": {"content": piece}, "finish_reason": finish}]}
        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        mode = self.path.strip("/").split("/")[0]
        if mode == "error":
            self.send_response(500)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if mode == "gap":
                self._send(PREFIX[0])
                time.sleep(1.5)
                self._send(PREFIX[1])
                time.sleep(10)
            elif mode == "length":
                self._send(PREFIX[0])
                self._send(PREFIX[1], finish="length")
            else:
                for piece in PREFIX:
                    self._send(piece)
                time.sleep(5)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class StreamDeadline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _run(self, mode, deadline):
        env = {"LLAMA_URL": f"http://127.0.0.1:{self.server.server_port}/{mode}",
               "LLAMA_STREAM": "1", "LLAMA_DEADLINE": deadline, "LLAMA_TIMEOUT": "25",
               "TUTOR_SCHEMA": "bounded"}
        row = {"language": "ru", "subject": "math", "task": "x + 2 = 5",
               "correct_answer": "3", "student_answer": "7"}
        with mock.patch.dict(os.environ, env):
            backend = T.LlamaCppBackend()
            start = time.perf_counter()
            raw = backend.generate(row, [])
        return raw, backend.last, time.perf_counter() - start

    def test_stalled_stream_is_cut_and_salvaged(self):
        raw, last, elapsed = self._run("stall", "1")
        self.assertLess(elapsed, 1.6)
        self.assertEqual(last["finish_reason"], "deadline")
        data = json.loads(raw)
        self.assertEqual(data["hint_steps"], ["Перенеси слагаемое в другую часть."])
        self.assertTrue(data["diagnosis"].startswith("Ученик перепутал"))

    def test_gap_then_silence_respects_deadline(self):
        # чтение сокета заблокировано, но ответ приходит по дедлайну, а не через read timeout
        raw, last, elapsed = self._run("gap", "2")
        self.assertLess(elapsed, 2.6)
        self.assertEqual(last["finish_reason"], "deadline")
        self.assertEqual(json.loads(raw)["hint_steps"], ["Перенеси слагаемое в другую часть."])

    def test_length_is_salvaged(self):
        raw, last, _ = self._run("length", "5")
        self.assertEqual(last["finish_reason"], "length")
        self.assertTrue(last["salvaged"])
        self.assertIn("diagnosis", json.loads(raw))

    def test_http_error_raises(self):
        with self.assertRaises(Exception):
            self._run("error", "5")


if __name__ == "__main__":
    unittest.main()

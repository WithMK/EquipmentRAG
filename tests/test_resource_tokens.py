"""Model-aware limits with a local llama.cpp protocol stub and no weights."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from app.api import ApiApplication, ApiRequestError
from app.config import LlmConfig
from app.llm.base import ChatMessage
from app.llm.llama_client import LlamaCppClient, TokenBudgetExceeded, TokenCounterUnavailable
from app.rag_service import RagService
from test_api import _config, _FakeService, _source
from test_llama_client import _response_body


class TokenTests(unittest.TestCase):
    def setUp(self):
        self.llm = LlmConfig("llama_cpp", "http://127.0.0.1:8000/v1", "Qwen3.8-27B", 120,
                             context_tokens=32768, output_tokens=4096, safety_tokens=1024)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = replace(_config(root), llm=self.llm)
        self.calls = []
        self.capacity = 65536
        self.count = 27648
        self.messages = [ChatMessage("user", "이력"), ChatMessage("assistant", "응답"), ChatMessage("user", "질문")]
        self.client = LlamaCppClient(self.llm, api_key="local", transport=self.transport)

    def transport(self, url, body, headers, timeout):
        self.assertEqual(headers.get("Authorization"), "Bearer local")
        path = url.removeprefix("http://127.0.0.1:8000")
        request = json.loads(body) if body else None
        self.calls.append((path, request))
        if path == "/props" and body is None:
            return json.dumps({"default_generation_settings": {"n_ctx": self.capacity}}).encode()
        if path == "/apply-template":
            return json.dumps({"prompt": str(request["messages"])}).encode()
        if path == "/tokenize":
            return json.dumps({"tokens": [10] * self.count}).encode()
        if path == "/v1/chat/completions":
            return _response_body()
        self.fail(path)

    def test_exact_boundary_clamps_output_and_rechecks_changed_slot(self):
        self.client.chat(self.messages, max_tokens=99999)
        self.assertEqual([p for p, _ in self.calls], ["/props", "/apply-template", "/tokenize", "/v1/chat/completions"])
        self.assertEqual(self.calls[1][1]["messages"], self.calls[-1][1]["messages"])
        self.assertTrue(self.calls[2][1]["add_special"])
        self.assertEqual(self.calls[-1][1]["max_tokens"], 4096)
        self.count += 1
        with self.assertRaises(TokenBudgetExceeded):
            self.client.chat(self.messages)
        self.capacity = 8192
        self.count = 3073
        with self.assertRaises(TokenBudgetExceeded):
            self.client.chat(self.messages)
        self.assertEqual(sum(p.endswith("/completions") for p, _ in self.calls), 1)
        self.client.chat(self.messages, max_tokens=512)
        self.assertEqual(self.calls[-1][1]["max_tokens"], 512)

    def test_protocol_methods_and_paths_on_loopback(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append((self.command, self.path))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":32768}}')

            def do_POST(self):
                calls.append((self.command, self.path))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write({"/apply-template": b'{"prompt":"abc"}', "/tokenize": b'{"tokens":[1]}',
                                  "/v1/chat/completions": _response_body()}[self.path])

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1/"
                response = LlamaCppClient(replace(self.llm, base_url=url)).chat(self.messages)
            finally:
                server.shutdown()
                thread.join(5)
        self.assertEqual(response.usage.total_tokens, 11)
        self.assertEqual(calls, [("GET", "/props"), ("POST", "/apply-template"), ("POST", "/tokenize"),
                                 ("POST", "/v1/chat/completions")])

    def test_invalid_token_metadata_never_generates(self):
        responses = [b'{"default_generation_settings":{"n_ctx":8192}}', b'{"prompt":"hi"}']
        for index, bad in [(0, b'{"n_ctx_train":32768}'), (0, b'{"default_generation_settings":{"n_ctx":true}}'),
                           (1, b'{"prompt":null}'), (2, b'{"tokens":[]}'), (2, b'{"tokens":[false]}'),
                           (2, b"invalid"), (2, TimeoutError())]:
            transport = Mock(side_effect=responses[:index] + [bad])
            with self.subTest(response=bad), self.assertRaises(TokenCounterUnavailable):
                LlamaCppClient(self.llm, transport=transport).chat(self.messages)
            self.assertEqual(len(transport.call_args_list), index + 1)

    def test_direct_answer_counts_history_and_sources_and_returns_specific_hold(self):
        service = RagService(self.cfg, source_type="code", llm_client=self.client)
        with patch.object(service, "retrieve", return_value=(_source(),)):
            self.count += 1
            result = service.ask("CheckVacuum", conversation=self.messages[:-1])
            self.assertEqual(result.finish_reason, "token_budget_exceeded")
            roles = [m["role"] for m in self.calls[1][1]["messages"]]
            self.assertEqual(roles, ["system", "user", "assistant", "user"])
            self.assertIn(_source().code, self.calls[2][1]["content"])
            self.assertEqual(self.calls[-1][0], "/tokenize")
            self.capacity = None
            self.assertEqual(service.ask("CheckVacuum").finish_reason, "token_counter_unavailable")

    def test_context_limits_preserve_whole_evidence_and_metadata(self):
        api = ApiApplication(self.cfg, service_factory=lambda *_: _FakeService())
        params = dict(query="CheckVacuum", max_tokens=4000, used_tokens=27000)
        self.count = 648
        with patch("app.api.create_llm_client", return_value=self.client):
            result = api.dispatch("POST", "/v1/context", params)[1]
            self.assertEqual(result["stats"]["evidence_limit"], 648)
            self.assertEqual(result["stats"]["model_tokens"], 648)
            self.assertEqual(json.loads(self.calls[-1][1]["content"]), result["sources"])
            self.assertFalse(self.calls[-1][1]["add_special"])
            self.assertEqual(result["status"], "SUCCESS")
            for change in (dict(max_tokens=647), dict(used_tokens=27001)):
                result = api.dispatch("POST", "/v1/context", {**params, **change})[1]
                self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
                self.assertEqual(result["stats"]["model_tokens"], 0)
                self.assertFalse(result["sources"] or result["retrieval_id"])
            self.capacity = 8192
            result = api.dispatch("POST", "/v1/context", {**params, "used_tokens": 0})[1]
            self.assertEqual(result["stats"]["evidence_limit"], 3072)
            self.assertEqual({p for p, _ in self.calls}, {"/props", "/tokenize"})

    def test_search_only_offline_and_counter_errors(self):
        api = ApiApplication(self.cfg, service_factory=lambda *_: _FakeService())
        params = dict(query="CheckVacuum")
        with patch("app.api.create_llm_client", return_value=self.client) as create:
            for route in ("/v1/context", "/v1/retrieve"):
                api.dispatch("POST", route, params)
            create.assert_not_called()
            self.capacity = 8192
            for used, status in [(True, 400), (None, 400), (-1, 400), (3072, 413), (5000, 413)]:
                with self.assertRaises(ApiRequestError) as caught:
                    api.dispatch("POST", "/v1/context", dict(params, used_tokens=used))
                self.assertEqual(caught.exception.status, status)
            self.capacity = None
            with self.assertRaises(ApiRequestError) as caught:
                api.dispatch("POST", "/v1/context", dict(params, used_tokens=0))
            self.assertEqual(caught.exception.status, 503)

    def test_index_change_during_tokenization_blocks_stale_evidence(self):
        api = ApiApplication(self.cfg, service_factory=lambda *_: _FakeService())

        def count(text):
            self.assertTrue(api._request_lock.lock.acquire(blocking=False))
            api._request_lock.lock.release()
            with api._request_lock:
                pass
            return 1

        with patch("app.api.create_llm_client", return_value=self.client), \
                patch.object(self.client, "count_tokens", side_effect=count), \
                patch.object(api._evidence, "save") as save, self.assertRaisesRegex(ApiRequestError, "Index changed"):
            api.dispatch("POST", "/v1/context", dict(query="CheckVacuum", used_tokens=0))
        save.assert_not_called()

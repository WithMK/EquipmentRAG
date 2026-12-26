"""Use a dedicated temporary runtime, real journal and FTS. No network models."""
import base64
import http.client
import json
from pathlib import Path
import shutil
import socket
import tempfile
import time
import threading
import unittest
from unittest.mock import patch

from app.api import ApiApplication, EquipmentRagHttpServer
from app.config import load_config
from app.document_indexer import IncrementalDocumentIndexer
from app.operations import ApiRequestError
from deploy import launcher
from deploy.management import Management, launch_url
from test_document_indexer import FakeEmbedding, FakeStore


class ManagementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.root / "documents").mkdir()
        (self.root / "config").mkdir()
        self.path = self.root / "config/runtime.yaml"
        shutil.copy(launcher.SOURCE / "config/qwen27b-32k.example.yaml", self.path)
        launcher.configure(self.root)
        self.store = FakeStore()
        self.embed = FakeEmbedding()
        index = IncrementalDocumentIndexer(launcher.CFG, embedding=self.embed, vector_store=self.store)
        self.app = ApiApplication(launcher.CFG, ingestion_root=self.root / "db/ingestion",
                                  ingestion_key="k" * 32, ingestion_indexer=index)
        self.app.ingestion.start()
        self.addCleanup(self.app.ingestion.close)
        self.console = Management(launcher, self.app)

    def job(self, action, expect_error=False, **payload):
        task = self.console.request(action, payload)
        self.assertTrue(task["busy"])
        self.assertTrue(self.console.process())
        status = self.console.status()
        self.assertEqual(task["id"], status["last_job"]["id"])
        self.assertEqual(bool(status["job"]["error"]), expect_error, status)
        return status

    def upload(self, text="유닛: AX12\n형번: T-A12\nprivate text", name="모터.md", **options):
        return self.job("upload", filename=name, domain="equipment",
                        content_base64=base64.b64encode(text.encode()).decode(), **options)

    def server(self, console):
        httpd = EquipmentRagHttpServer(("127.0.0.1", 0), self.app, console=console)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd.server_port

    def test_browser_authority_is_local_one_time_and_separate_from_ingestion(self):
        port = self.server(self.console)
        host = f"127.0.0.1:{port}"
        origin = "http://" + host

        def ask(action, key, *, address=host, site=origin, method="POST"):
            client = http.client.HTTPConnection(host, timeout=3)
            self.addCleanup(client.close)
            client.request(method, "/v1/manage/" + action, b"{}", {
                "Authorization": "Bearer " + key, "Content-Type": "application/json", "Host": address,
                "Origin": site})
            answer = client.getresponse()
            return answer.status, json.loads(answer.read())

        ticket = launch_url(origin, launcher.STATE).split("#launch=")[1]
        self.assertEqual(ask("open", ticket, site="http://other.invalid")[0], 403)
        self.assertEqual(ask("open", ticket, address="other.invalid")[0], 403)
        self.assertEqual(ask("open", ticket, method="GET")[0], 403)
        status, payload = ask("open", ticket)
        self.assertEqual(status, 200)
        self.assertEqual(ask("open", ticket)[0], 401)
        self.assertEqual(ask("status", self.app.ingestion_key)[0], 401)
        status, result = ask("status", payload["session"])
        self.assertEqual(status, 200)
        self.assertNotIn(self.app.ingestion_key, str(result))
        self.assertNotIn(self.console.key, str(result))
        with self.assertRaises(ApiRequestError):
            self.app.authorize_ingestion(launcher.ROUTE + "/documents", "Bearer " + payload["session"])
        with self.assertRaises(ValueError):
            EquipmentRagHttpServer(("0.0.0.0", 0), self.app, console=self.console)
        self.assertEqual(self.app.dispatch("GET", "/health")[1]["status"], "ok")
        with self.assertRaises(ApiRequestError):
            self.app.dispatch("POST", "/v1/manage/scan", {})

    def test_launcher_loop_starts_without_models_and_handles_console_request(self):
        # Use a second runtime so there is only one worker per database.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config").mkdir()
            (root / "documents").mkdir()
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            (root / "config/runtime.yaml").write_text(
                self.path.read_text("utf8").replace("port: 18765", f"port: {port}"), encoding="utf8")
            launcher.configure(root)
            server = threading.Thread(target=launcher.run_server, daemon=True)
            server.start()
            try:
                for _ in range(100):
                    if (root / "state/summary.json").exists():
                        break
                    time.sleep(.05)
                with patch.object(launcher, "online", return_value=True), patch.object(launcher.webbrowser, "open") as open_ui:
                    launcher.main("start")
                fragment = open_ui.call_args.args[0].split("#launch=")[1]

                def post(action, token):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        conn.request("POST", "/v1/manage/" + action, b"{}", {
                            "Authorization": "Bearer " + token, "Content-Type": "application/json",
                            "Origin": launcher.URL})
                        response = conn.getresponse()
                        self.assertEqual(response.status, 200)
                        return json.loads(response.read())
                    finally:
                        conn.close()

                key = post("open", fragment)["session"]
                task = post("preview", key)
                for _ in range(50):
                    result = post("status", key)
                    if result["last_job"]:
                        break
                    time.sleep(.05)
                self.assertEqual(result["last_job"]["id"], task["id"])
                self.assertEqual(result["preview"]["changes"], [])
                self.assertFalse(post("resources", key)["embedding"]["loaded"])
            finally:
                (root / "state/stop.request").touch()
                server.join(5)
                self.assertFalse(server.is_alive())

    def test_exclusion_survives_rescan_and_restore_uses_newest_file(self):
        state = self.upload()
        row = state["documents"][0]
        self.assertNotIn("private text", str(state))
        self.assertEqual(row["domain"], "equipment")
        self.assertEqual(row["status"], "ready")
        self.assertEqual(len(self.store.records), 1)
        self.job("document", id=row["id"], version=row["version"], operation="exclude")
        self.assertFalse(self.store.records)
        (self.root / "documents/02_Equipment/모터.md").write_text("new content")
        self.assertEqual(self.console.sync(True, True)["submitted"], 0)
        self.assertEqual(Management(launcher, self.app).status()["counts"], {"excluded": 1})
        self.job("document", id=row["id"], version=row["version"], operation="restore", expect_error=True)
        row = self.console.status()["documents"][0]
        self.job("document", id=row["id"], version=row["version"], operation="restore")
        self.assertIn("new content", next(iter(self.store.records.values())).document)
        before = len(self.embed.calls)
        row = self.console.status()["documents"][0]
        self.job("document", id=row["id"], version=row["version"], operation="reindex")
        self.assertGreater(len(self.embed.calls), before)
        self.assertEqual(self.console.sync()["submitted"], 0)

    def test_partial_replacement_shows_confirmed_count_and_search_block_until_retry(self):
        first = self.upload()["documents"][0]
        (self.root / "documents/02_Equipment/모터.md").write_text("replacement")
        with patch.object(self.store, "upsert", side_effect=RuntimeError("injected write failure")):
            with self.assertLogs(level="ERROR"):
                self.console.sync(True, True)
        failed = self.console.status()["documents"][0]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["chunks"], first["chunks"])
        self.assertFalse(failed["index_consistent"])
        self.assertTrue(failed["blocks_search"])
        self.assertNotIn("pending_ids", failed)
        status = self.job("document", id=failed["id"], version=failed["version"], operation="retry")
        ready = status["documents"][0]
        self.assertEqual(ready["status"], "ready")
        self.assertTrue(ready["index_consistent"])
        self.assertFalse(ready["blocks_search"])

    def test_upload_limits_and_no_overwrite(self):
        self.upload("good")
        self.upload("bad", expect_error=True)
        for name in ("../escape.txt", "x.exe", "aux.txt", "~$temp.md", "fake.docx"):
            self.upload("bad", name, expect_error=True)
        self.assertFalse((self.root / "documents/escape.txt").exists())
        self.assertEqual((self.root / "documents/02_Equipment/모터.md").read_text(), "good")
        self.assertEqual(self.console.sync()["submitted"], 0)

    def test_preview_and_queue_are_read_only_until_processed(self):
        (self.root / "documents/work.md").write_text("abc")
        self.console.request("preview", {})
        with self.assertRaises(ApiRequestError):
            self.console.request("scan", {})
        with self.assertRaises(ApiRequestError):
            self.console.request("scan", {"path": "elsewhere"})
        self.console.process()
        self.assertEqual(self.console.status()["preview"]["planned"], {"add": 1})
        self.assertEqual(self.console.status()["documents"], [])
        self.assertEqual(self.job("scan")["counts"], {"ready": 1})
        self.assertEqual(self.job("reindex")["job"]["total"], 1)

    def test_models_preserve_yaml_and_only_change_after_restart(self):
        before = self.path.read_bytes()
        self.job("profile", name="nano", device="cpu", expect_error=True)
        self.assertEqual(self.path.read_bytes(), before)
        folder = self.root / "models/KURE-Reranker-nano"
        folder.mkdir(parents=True)
        for item in ("config.json", "model.safetensors", "tokenizer.json"):
            (folder / item).write_bytes(b"fixture")
        self.job("profile", name="nano", device="cpu")
        resources = self.console.resources()
        self.assertEqual(resources["current"]["name"], "base")
        self.assertEqual(resources["saved"], {"name": "nano", "device": "cpu"})
        self.assertFalse(resources["embedding"]["loaded"] or resources["reranker"]["loaded"])
        self.assertEqual(load_config(self.path).search.reranker, "nano")
        self.assertEqual(self.path.read_bytes(), before.replace(b"reranker: base", b'reranker: "nano"')
                         .replace(b"reranker_device: cuda:0", b'reranker_device: "cpu"'))
        self.path.write_bytes(before + b"\n# external edit")
        self.job("profile", name="off", device="cpu", expect_error=True)
        self.assertTrue(self.path.read_bytes().endswith(b"external edit"))

    def test_demo_and_invalid_field_dataset(self):
        with patch("app.quality_run.create_llm_client") as client:
            state = self.job("evaluate", mode="demo", dataset="")
            client.assert_not_called()
        summary = state["quality"]["summary"]["profiles"]["lexical"]
        self.assertEqual((summary["cases"], summary["failed"]), (12, 0))
        self.assertEqual(state["job"]["done"], 12)
        self.assertNotIn("AX12", str(state["quality"]))
        self.job("evaluate", mode="configured", dataset="invalid", expect_error=True)
        self.assertFalse(list(launcher.STATE.glob("*/cases.jsonl")))
        self.assertFalse(self.embed.calls)

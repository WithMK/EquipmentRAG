"""Offline GPU profile, runtime configuration and local server tests."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from app.config import load_config
from deploy import launcher, profiles


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "config/runtime.yaml"
        self.path.parent.mkdir()
        (self.root / "documents").mkdir()
        for name in ("bge-m3", "KURE-Reranker-base", "KURE-Reranker-nano"):
            folder = self.root / "models" / name
            for file in ("config.json", "tokenizer.json", "model.safetensors", "modules.json",
                         "chat_template.jinja", "1_LogitScore/config.json"):
                (folder / file).parent.mkdir(parents=True, exist_ok=True)
                (folder / file).write_bytes(b"fixture")
        self.setup_file()

    def setup_file(self, example="qwen27b-32k"):
        raw = (launcher.SOURCE / "config" / (example + ".example.yaml")).read_text(encoding="utf8")
        self.path.write_bytes(b"\xef\xbb\xbf" + (raw + "# 로컬 설정\n").replace("\n", "\r\n").encode())
        self.reload()

    def reload(self):
        launcher.configure(self.root)
        self.manager = profiles.Profiles(self.path, launcher.CFG, launcher.RUNTIME_YAML)

    def save(self, values, gpu=None):
        with patch("deploy.profiles.detect_gpu", return_value=gpu):
            self.manager.save(values, self.manager.snapshot[2])

    def test_all_tiers_keep_one_device_and_share_the_configured_limit(self):
        original = launcher.CFG
        for n, limit, context, rank, device in [
                (8, 3072, 8192, "nano", "cpu"), (12, 4096, 8192, "nano", "cuda:0"),
                (16, 4096, 16384, "nano", "cuda:0"), (24, 6144, 32768, "base", "cuda:0"),
                (32, 6144, 32768, "base", "cuda:0")]:
            with self.subTest(tier=n):
                self.save(profiles.PRESETS[n].settings())
                self.assertEqual(self.manager.current["context"], launcher.CFG.llm.context_tokens)
                self.reload()
                cfg = launcher.CFG
                self.assertEqual((cfg.embedding.vram_limit_mib, cfg.llm.context_tokens), (limit, context))
                self.assertEqual((cfg.search.reranker, cfg.search.reranker_device), (rank, device))
                self.assertEqual(cfg.embedding.model_path, original.embedding.model_path)
                self.assertEqual(cfg.chromadb, original.chromadb)
                self.assertEqual(cfg.document, original.document)
                self.assertEqual(cfg.search.lexical_path, original.search.lexical_path)
                self.assertEqual(cfg.llm.base_url, original.llm.base_url)
                self.assertEqual(cfg.llm.provider, original.llm.provider)
                self.assertEqual(cfg.llm.model, profiles.PRESETS[n].alias)

    def test_driver_capacity_rounding_and_current_free_are_independent(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "GPU A"
        cuda.memory_reserved.return_value = 128 << 20
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            for total, tier in [(6096, None), (8192, 8), (12282, 12), (16368, 16),
                                (24564, 24), (32602, 32), (49152, 32)]:
                cuda.mem_get_info.return_value = (400 << 20, total << 20)
                self.assertEqual(profiles.detect_gpu(), dict(name="GPU A", total=total, free=400,
                                                             reserved=128, recommended=tier))
            cuda.mem_get_info.side_effect = RuntimeError("no driver")
            self.assertIsNone(profiles.detect_gpu())
            cuda.is_available.return_value = False
            self.assertIsNone(profiles.detect_gpu())
        with patch.dict(sys.modules, {"torch": None}):
            self.assertIsNone(profiles.detect_gpu())

    def test_reject_unknown_settings_invalid_budgets_and_missing_kure(self):
        before = self.path.read_bytes()
        for changes in [dict(name="other"), dict(device="gpu"), dict(embedding="cuda:1"), dict(limit=0),
                        dict(context=3072), dict(safety=-1), dict(output=True), dict(limit=2.5),
                        dict(model="bad\nalias"), dict(model=""), dict(base_url="http://other.invalid")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.save({**profiles.PRESETS[12].settings(), **changes})
        (self.root / "models/KURE-Reranker-nano/tokenizer.json").unlink()
        self.assertFalse(self.manager.files()["nano"])
        with self.assertRaises(ValueError):
            self.save(profiles.PRESETS[12].settings())
        self.assertEqual(self.path.read_bytes(), before)

    def test_empty_required_files_do_not_count_as_installed(self):
        nano = self.manager.models["nano"]
        (nano / "model.safetensors").write_bytes(b"")
        self.assertFalse(self.manager.files()["nano"])
        with self.assertRaisesRegex(ValueError, "리랭커"):
            self.save(profiles.PRESETS[12].settings())
        self.assertEqual(self.path.read_bytes(), launcher.RUNTIME_YAML)
        (nano / "pytorch_model.bin").write_bytes(b"weights")
        self.assertTrue(self.manager.files()["nano"])
        (nano / "tokenizer.json").write_bytes(b"")
        self.assertFalse(self.manager.files()["nano"])

    def test_edit_between_configuration_and_management_startup_is_preserved(self):
        external = launcher.RUNTIME_YAML.replace(b"32768", b"16384")
        self.path.write_bytes(external)
        manager = profiles.Profiles(self.path, launcher.CFG, launcher.RUNTIME_YAML)
        with patch("deploy.profiles.detect_gpu", return_value=None), patch("deploy.profiles._get", return_value={}):
            info = manager.describe()
        self.assertEqual(info["current"]["context"], 32768)
        self.assertTrue(info["stale"])
        with self.assertRaisesRegex(ValueError, "변경"):
            manager.save(dict(name="nano", device="cpu"), info["revision"], reranker_only=True)
        self.assertEqual(self.path.read_bytes(), external)

    def test_limit_over_physical_capacity_is_rejected(self):
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.save(dict(profiles.PRESETS[12].settings(), limit=16384), gpu={"total": 12282})
        self.assertEqual(self.path.read_bytes(), before)

    def test_config_conflicts_rollback_and_stale_browser(self):
        revision = self.manager.snapshot[2]
        values = profiles.PRESETS[12].settings()
        self.save(values)
        saved = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.manager.save(profiles.PRESETS[32].settings(), revision)
        with patch.object(Path, "replace", side_effect=OSError("busy")), self.assertRaises(OSError):
            self.save(profiles.PRESETS[32].settings())
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.path.write_bytes(saved + b"# external")
        with self.assertRaises(ValueError):
            self.save(values)
        self.assertTrue(self.path.read_bytes().endswith(b"# external"))

    def test_legacy_profile_removes_limit_when_last_gpu_user_stops(self):
        self.save(dict(profiles.PRESETS[12].settings(), embedding="cpu"))
        for name, device, limit in [("nano", "cpu", 0), ("base", "cuda:0", profiles.DEFAULT_GPU_MIB),
                                    ("off", "cuda:0", 0)]:
            with self.subTest(name=name):
                self.manager.save(dict(name=name, device=device), self.manager.snapshot[2], reranker_only=True)
                self.reload()
                self.assertEqual(self.manager.current["limit"], limit)
                self.assertEqual(launcher.CFG.embedding.device, "cpu")
                self.assertEqual(launcher.CFG.embedding.vram_limit_mib, limit or None)

    def test_cpu_roundtrip_and_mixed_device_budget(self):
        values = profiles.PRESETS[12].settings()
        self.save(dict(values, embedding="cpu", device="cpu", limit=0))
        self.reload()
        self.assertEqual(launcher.CFG.embedding.device, "cpu")
        self.assertIsNone(launcher.CFG.embedding.vram_limit_mib)
        self.save(dict(values, embedding="cpu"))
        self.reload()
        self.assertEqual(launcher.CFG.embedding.vram_limit_mib, 4096)
        self.assertEqual(launcher.CFG.search.reranker_device, "cuda:0")
        self.save(values)
        self.reload()
        self.assertTrue(launcher.CFG.embedding.cpu_fallback)
        self.assertEqual(launcher.CFG.embedding.precision, "float16")
        self.assertEqual(self.manager.current, values)
        raw = self.path.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        self.assertIn("# 로컬 설정\r\n".encode(), raw)
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))

    def test_ollama_rechecks_retained_tag_at_save_time(self):
        self.setup_file("runtime")
        values = profiles.PRESETS[12].settings(launcher.CFG.llm.model)
        with patch("deploy.profiles._get", return_value={"models": [{"name": "other:4b"}]}):
            with self.assertRaisesRegex(ValueError, "Ollama"):
                self.save(values)
        self.assertEqual(self.path.read_bytes(), launcher.RUNTIME_YAML)
        # If the service is offline, a RAG-only edit may retain the existing tag.
        with patch("deploy.profiles._get", return_value={}):
            self.save(values)
        self.assertEqual(load_config(self.path).llm.model, launcher.CFG.llm.model)

    def test_ollama_uses_installed_tags_and_own_context_only(self):
        self.setup_file("runtime")
        self.assertEqual(launcher.OLLAMA_CONTEXT, 8192)
        old = self.path.read_bytes()
        values = profiles.PRESETS[16].settings("local:8b")
        with patch("deploy.profiles._get", return_value={}):
            with self.assertRaises(ValueError):
                self.save(values)
        self.assertEqual(self.path.read_bytes(), old)
        with patch("deploy.profiles._get", return_value={"models": [{"name": "local:8b"}]}) as api:
            self.save(values)
            api.assert_called_once_with(11445, "/api/tags")
        self.reload()
        self.assertEqual(launcher.CFG.llm.model, "local:8b")
        self.assertEqual(launcher.OLLAMA_CONTEXT, 16384)
        self.assertIsNone(launcher.CFG.llm.context_tokens)
        self.assertEqual(self.manager.current, values)
        self.assertNotIn("output_tokens", yaml.safe_load(self.path.read_bytes())["llm"])
        self.assertEqual(load_config(self.path).llm.provider, "ollama")

    def test_probes_are_fixed_loopback_gets_and_reject_bad_responses(self):
        with patch("deploy.profiles.http.client.HTTPConnection") as http:
            conn = http.return_value
            resp = conn.getresponse.return_value.__enter__.return_value
            resp.status = 200
            resp.read.side_effect = [json.dumps({"data": [{"id": "local"}, {}, None]}).encode(),
                                     b'{"default_generation_settings":{"n_ctx":8192}}', b'bad']
            self.assertEqual(profiles.server_info("llama_cpp"), dict(models=["local"], context=8192))
            http.assert_called_with("127.0.0.1", 8000, timeout=.7)
            self.assertEqual([c.args for c in conn.request.call_args_list], [("GET", "/v1/models"), ("GET", "/props")])
            self.assertEqual(profiles.server_info("ollama"), dict(models=[], context=None))
            resp.status = 302
            self.assertEqual(profiles.server_info("ollama")["models"], [])
            conn.request.side_effect = TimeoutError()
            self.assertEqual(profiles.server_info("ollama")["models"], [])

    def test_preserve_paths_and_reject_ambiguous_yaml(self):
        original = self.path.read_bytes()
        for text in [b"  context_tokens: 1234\r\n", b"  token: &secret secret\r\n"]:
            raw = original.replace(b"llm:\r\n", b"llm:\r\n" + text)
            self.path.write_bytes(raw)
            self.reload()
            with self.assertRaises(ValueError):
                self.save(profiles.PRESETS[12].settings())
            self.assertEqual(self.path.read_bytes(), raw)

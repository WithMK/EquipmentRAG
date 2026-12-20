"""Verify approved input only. No network, production packages or installation."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from app import __version__
from deploy.install_offline import InstallError, install, verify
from deploy.prepare_offline_assets import prepare_assets
from deploy.reassemble_offline_assets import reassemble, ReassemblyError


class OfflineInstallTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = self.root / "source"
        self.assets = self.root / "assets"
        (self.project / "app").mkdir(parents=True)
        for name in ("app/__init__.py", "VERSION", "requirements.txt",
                     "requirements-offline.txt", "requirements-vision.txt"):
            shutil.copyfile(Path(__file__).resolve().parents[1] / name, self.project / name)
        (self.project / "models").mkdir()
        (self.project / "models/model.bin").write_bytes(b"test model")
        (self.project / "wheels").mkdir()

    def prepare(self, dependency="local-library"):
        with zipfile.ZipFile(self.project / "wheels/test-1-py3-none-any.whl", "w") as archive:
            archive.writestr("test-1.dist-info/METADATA", "Requires-Dist: " + dependency + "\n")
        bundle = self.root / "transfer"
        info = prepare_assets(self.project, bundle, part_size_bytes=1024)
        reassemble(bundle, extract_to=self.assets)
        digest = hashlib.sha256((bundle / "ASSET_CONTENTS.json").read_bytes()).hexdigest()
        self.assertEqual(info["manifest_sha256"], digest)
        return digest

    def test_existing_files_are_not_overwritten(self):
        self.assets.mkdir()
        existing = self.assets / "VERSION"
        existing.write_bytes(b"old")
        with self.assertRaisesRegex(ReassemblyError, "empty"):
            self.prepare()
        self.assertEqual(existing.read_bytes(), b"old")

    def test_verified_split_assets_and_fresh_install_only(self):
        digest = self.prepare()
        self.assertEqual(verify(self.project, self.assets, digest)["release_version"], __version__)
        with patch("venv.EnvBuilder"), patch("subprocess.run") as run:
            target = self.root / "env"
            install(self.project, self.assets, target)
            command = run.call_args_list[0].args[0]
            self.assertIn("--no-index", command)
            self.assertIn("--only-binary=:all:", command)
            self.assertEqual(run.call_args_list[1].args[0][-1], "check")
            with self.assertRaises(InstallError):
                install(self.project, self.assets, target)
        (self.assets / "wheels/extra.whl").write_bytes(b"unapproved")
        with self.assertRaises(InstallError):
            verify(self.project, self.assets, digest)

    def test_mismatch_and_modified_files(self):
        digest = self.prepare()
        with self.assertRaises(InstallError):
            verify(self.project, self.assets, "f"*64)
        (self.project / "app/__init__.py").write_text('__version__ = "other"')
        with self.assertRaisesRegex(InstallError, "versions"):
            verify(self.project, self.assets, digest)

    def test_reject_nonlocal_dependency(self):
        digest = self.prepare("package @ https://example.invalid/package.whl")
        with self.assertRaisesRegex(InstallError, "external"):
            verify(self.project, self.assets, digest)

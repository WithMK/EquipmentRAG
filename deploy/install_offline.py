"""Check an extracted EquipmentRAG transfer and optionally install a new offline venv."""
import argparse
import ast
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import venv
import zipfile


class InstallError(RuntimeError):
    pass


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(project, assets, manifest_sha256):
    """The expected digest must come from the original approved transfer record."""
    manifest = assets / "ASSET_CONTENTS.json"
    if _hash(manifest) != manifest_sha256:
        raise InstallError("Transfer manifest hash mismatch")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    version = (project / "VERSION").read_text(encoding="utf-8").strip()
    module = ast.parse((project / "app/__init__.py").read_text(encoding="utf-8"))
    versions = [ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)]
    if versions != [version] or data.get("bundle_version") != version:
        raise InstallError("Source and transfer versions differ")
    expected = {item["path"]: (item["bytes"], item["sha256"]) for item in data["files"]}
    if len(expected) != len(data["files"]):
        raise InstallError("Duplicate transfer entry")
    actual = {}
    for path in assets.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise InstallError("Links are not allowed in transfers")
        if path.is_file() and path != manifest:
            actual[path.relative_to(assets).as_posix()] = (path.stat().st_size, _hash(path))
    if actual != expected:
        raise InstallError("Missing, modified or unexpected asset")
    for name in ("VERSION", "requirements.txt", "requirements-offline.txt", "requirements-vision.txt"):
        if name not in actual or (assets / name).read_text(encoding="utf-8") != (project / name).read_text(encoding="utf-8"):
            raise InstallError("Source and transfer requirements differ")
        if name != "VERSION":
            for line in (project / name).read_text(encoding="utf-8").splitlines():
                line = line.partition("#")[0].strip()
                if line and line != "-r requirements.txt" and not re.fullmatch(r"[a-zA-Z0-9_.<>=!,~-]+", line):
                    raise InstallError("Only local index-style requirements are supported")
    wheels = sorted((assets / "wheels").glob("*.whl"))
    if not wheels or not any(name.startswith("models/") and size > 0 for name, (size, _) in actual.items()):
        raise InstallError("Models and wheels are required")
    for path in (assets / "wheels").iterdir():
        if not path.is_file() or path.suffix not in (".whl", ".json"):
            raise InstallError("Unexpected wheelhouse entry")
    for path in wheels:
        with zipfile.ZipFile(path) as archive:
            metadata = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                raise InstallError("Invalid wheel metadata")
            package = BytesParser().parsebytes(archive.read(metadata[0]), headersonly=True)
            if any("@" in dep for dep in package.get_all("Requires-Dist", ())):
                raise InstallError("Wheel references an external dependency")
    return {"release_version": version, "verified_files": len(actual), "wheel_count": len(wheels)}


def install(project, assets, target, *, vision=False):
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise InstallError("Use Python 3.12 x64")
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(assets.resolve()):
        raise InstallError("Choose a new venv path outside the transfer")
    target.mkdir(parents=True, exist_ok=False)
    venv.EnvBuilder(with_pip=True).create(target)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = dict(os.environ, PIP_CONFIG_FILE=os.devnull, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    pip = [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    requirements = "requirements-vision.txt" if vision else "requirements-offline.txt"
    subprocess.run([*pip, "install", "--no-index", "--no-cache-dir", "--only-binary=:all:",
                    "--find-links", str(assets / "wheels"), "-r", str(project / requirements)],
                   env=env, cwd=project, check=True)
    subprocess.run([*pip, "check"], env=env, cwd=project, check=True)
    subprocess.run([str(python), "-I", "-c",
                    "import sys;sys.path.insert(0,sys.argv[1]);import app.cli,chromadb,sentence_transformers",
                    str(project)], cwd=project, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--venv", type=Path, help="Install to a fresh venv after verification")
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    assets = args.assets.resolve(strict=True)
    report = verify(project, assets, args.manifest_sha256)
    if args.venv:
        install(project, assets, args.venv.absolute(), vision=args.vision)
    print(json.dumps(dict(report, installed=bool(args.venv))))


if __name__ == "__main__":
    main()

"""Cold backup and recovery of one verified R1 generation, never over a live store."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from app import __version__, generations
from app.config import ConfigError, load_config
from app.integrity import IntegrityError


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory(root):
    files = {}
    if not root.is_dir() or root.is_symlink() or root.is_junction():
        raise IntegrityError("Invalid snapshot directory")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.is_junction() or not (path.is_dir() or path.is_file()):
            raise IntegrityError("Snapshot requires regular files")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = _hash(path)
    return files


def _copy(source, destination, expected):
    if _inventory(source) != expected:
        raise IntegrityError("Snapshot data changed or is damaged")
    shutil.copytree(source, destination, symlinks=True)
    if _inventory(destination) != expected or _inventory(source) != expected:
        raise IntegrityError("Snapshot changed while copying")


def backup(config, destination):
    if config.generation_id or not config.generation_root:
        raise ConfigError("Load the deployment configuration without resolving the generation")
    root = generations._root(config)
    target = destination.resolve()
    # Reuse R1's source, model and storage exclusions for the backup path.
    generations._root(replace(config, generation_root=target))
    if destination.is_symlink() or target.exists() or target.is_relative_to(root):
        raise IntegrityError("Use a new backup folder outside the generation root")
    active = generations.active_config(config)
    identity = active.generation_id
    source = root / identity
    files = _inventory(source)
    if not generations.verify(active)["ok"]:
        raise IntegrityError("Source generation failed verification")
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "backup"
        stage.mkdir()
        _copy(source, stage / identity, files)
        metadata = dict(format=1, release=__version__, generation=identity, files=files)
        manifest = stage / "snapshot.json"
        manifest.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        digest = _hash(manifest)
        if target.exists() or generations.active_config(config).generation_id != identity:
            raise IntegrityError("Backup destination or active generation changed")
        stage.rename(target)
    return {"generation": identity, "manifest_sha256": digest, "files": len(files)}


def restore(config, source, digest):
    root = generations._root(config)
    if root.exists() or root.is_symlink() or config.generation_id:
        raise IntegrityError("Refusing to overwrite a generation root")
    manifest = source / "snapshot.json"
    if (not digest or source.is_symlink() or source.is_junction()
            or manifest.is_symlink() or _hash(manifest) != digest):
        raise IntegrityError("Snapshot manifest hash mismatch")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise IntegrityError("Invalid snapshot")
    identity = metadata.get("generation", "")
    if (metadata.get("format") != 1 or metadata.get("release") != __version__
            or not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{32}", identity)
            or not isinstance(metadata.get("files"), dict)):
        raise IntegrityError("Invalid snapshot or release mismatch")
    if any(grant.generation != identity for grant in config.read_access):
        raise IntegrityError("Read approvals do not match this snapshot")
    # The original absolute paths are part of the sealed settings. Only install
    # a pointer after revalidating there against the source files and both stores.
    with TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "restore"
        stage.mkdir()
        _copy(source / identity, stage / identity, metadata["files"])
        if root.exists():
            raise IntegrityError("Restore destination changed")
        stage.rename(root)
    generations.switch(config, identity)
    return {"generation": identity, "restored": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("backup", "restore"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    config = load_config(args.config, resolve_generation=False)
    result = (backup(config, args.folder) if args.operation == "backup"
              else restore(config, args.folder, args.manifest_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

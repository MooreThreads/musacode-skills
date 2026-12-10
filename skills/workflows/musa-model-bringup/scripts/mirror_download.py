#!/usr/bin/env python3
"""Download a model snapshot with bounded, sequential curl Range requests."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import urllib.parse
import urllib.request


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int | None
    url: str
    sha256: str | None = None


def http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "model-bringup-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def valid_hash(value: str | None, length: int) -> str | None:
    if isinstance(value, str) and re.fullmatch(f"[0-9a-fA-F]{{{length}}}", value):
        return value.lower()
    return None


def list_modelscope_files(repo_id: str) -> list[ModelFile]:
    base = "https://www.modelscope.cn"
    data = http_json(f"{base}/api/v1/models/{repo_id}/repo/files?Recursive=True")
    entries = (data.get("Data") or {}).get("Files") or []
    return [
        ModelFile(
            entry["Path"],
            int(entry["Size"]) if entry.get("Size") is not None else None,
            f"{base}/models/{repo_id}/resolve/master/{urllib.parse.quote(entry['Path'])}",
            valid_hash(entry.get("Sha256"), 64),
        )
        for entry in entries if entry.get("Type") == "blob" and entry.get("Path")
    ]


def list_hf_mirror_files(repo_id: str) -> list[ModelFile]:
    base = "https://hf-mirror.com"
    data = http_json(f"{base}/api/models/{repo_id}?blobs=true")
    revision = valid_hash(data.get("sha"), 40)
    if revision is None:
        raise RuntimeError("Mirror metadata is missing a Git revision")
    return [
        ModelFile(
            entry["rfilename"],
            entry.get("size"),
            f"{base}/{repo_id}/resolve/{revision}/{urllib.parse.quote(entry['rfilename'])}",
            valid_hash((entry.get("lfs") or {}).get("sha256"), 64),
        )
        for entry in data["siblings"] if entry.get("rfilename")
    ]


def select_files(entries: list[ModelFile]) -> list[ModelFile]:
    paths = [entry.path for entry in entries]
    if len(paths) != len(set(paths)) or any(
        any(part in ("", ".", "..") for part in path.split("/")) for path in paths
    ):
        raise ValueError("Source manifest contains invalid or duplicate file paths")
    has_safetensors = any(path.endswith(".safetensors") and not path.startswith("original/") for path in paths)
    selected = []
    for entry in entries:
        name = PurePosixPath(entry.path).name
        if entry.path.startswith((".git", "original/")) or name == "LICENSE" or name.endswith(".md"):
            continue
        if has_safetensors and (
            name.endswith((".bin", ".bin.index.json", ".h5", ".msgpack", ".ot"))
            or name.startswith(("flax_model", "tf_model", "rust_model"))
        ):
            continue
        selected.append(entry)
    if not selected:
        raise RuntimeError("Source manifest contains no downloadable files")
    return sorted(selected, key=lambda entry: entry.path)


def matches(path: Path, entry: ModelFile) -> bool:
    if not path.is_file():
        return False
    if entry.size is not None and path.stat().st_size != entry.size:
        return False
    if entry.sha256 is not None:
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == entry.sha256
    return True


def curl_resume_file(entry: ModelFile, destination: Path, part: Path, file_timeout: int) -> None:
    if matches(destination, entry):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if entry.sha256 and matches(part, entry):
            part.replace(destination)
            return
        if entry.size is not None and part.exists() and part.stat().st_size >= entry.size:
            part.unlink()
        resuming = part.exists() and part.stat().st_size > 0
        command = [
            "curl", "-fSL", "-sS",
            "--connect-timeout", "15", "--speed-time", "20", "--speed-limit", "65536",
            "--max-time", str(file_timeout), "-o", str(part),
        ]
        if resuming:
            command.extend(["-C", "-"])
        result = subprocess.run([*command, "--", entry.url], check=False)
        if result.returncode == 0 and matches(part, entry):
            part.replace(destination)
            return
        if result.returncode in (0, 33):
            # Restart on invalid content or an endpoint that does not honor Range.
            part.unlink(missing_ok=True)
        elif result.returncode == 22:
            break
    raise RuntimeError(f"Could not download {entry.path} (attempt {attempt}, curl rc={result.returncode})")


def download_snapshot(
    files: list[ModelFile], source_dir: Path, repo_id: str, file_timeout: int,
) -> str:
    # Staging is scoped to the source and complete manifest. A different source
    # or revision starts its own snapshot and never appends to these partials.
    manifest = json.dumps([repo_id, [asdict(entry) for entry in files]], sort_keys=True)
    snapshot_id = hashlib.sha256(manifest.encode()).hexdigest()
    snapshot = source_dir / snapshot_id
    partials = source_dir / f"{snapshot_id}.parts"
    source_dir.mkdir(parents=True, exist_ok=True)
    with (source_dir / f"{snapshot_id}.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in files:
            curl_resume_file(entry, snapshot / entry.path, partials / entry.path, file_timeout)
    return str(snapshot)


def download_repo(
    repo_id: str, out_dir: str, source: str = "auto", dry_run: bool = False,
    file_timeout: int = 180,
) -> str:
    """Return the usable snapshot path under the cache root."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id, flags=re.ASCII):
        raise ValueError("Use the public repository ID in OWNER/REPO form")
    if file_timeout <= 0:
        raise ValueError("file timeout must be positive")
    loaders = {"modelscope": list_modelscope_files, "hf-mirror": list_hf_mirror_files}
    sources = list(loaders) if source == "auto" else [source]
    out_path = Path(out_dir)
    errors = []
    for name in sources:
        try:
            files = select_files(loaders[name](repo_id))
            if dry_run:
                print(json.dumps({
                    "source": name,
                    "repo_id": repo_id,
                    "files": [{"path": entry.path, "size": entry.size} for entry in files],
                }, ensure_ascii=False, indent=2))
                return str(out_path)
            return download_snapshot(files, out_path / name, repo_id, file_timeout)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            errors.append(f"{name}: {exc}")

    if source == "auto" and not dry_run:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        try:
            from huggingface_hub import snapshot_download

            return snapshot_download(repo_id=repo_id, cache_dir=str(out_path / "hub"), max_workers=2)
        except Exception as exc:
            errors.append(f"huggingface_hub: {exc}")
    raise RuntimeError("All requested sources failed: " + " | ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True, help="Cache root; stdout prints the actual snapshot path")
    parser.add_argument("--source", choices=("auto", "modelscope", "hf-mirror"), default="auto")
    parser.add_argument("--file-timeout", type=int, default=180, help="Seconds per curl attempt")
    parser.add_argument("--dry-run", action="store_true", help="Request and print the source manifest only")
    args = parser.parse_args()
    try:
        result = download_repo(args.model, args.out_dir, args.source, args.dry_run, args.file_timeout)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"download failed: {exc}\n")
    if not args.dry_run:
        print(result)


if __name__ == "__main__":
    main()

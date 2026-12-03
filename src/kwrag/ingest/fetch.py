"""Download the documents listed in sources.yaml."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests

from kwrag.models import Source

USER_AGENT = "kwrag/0.1 (document fetcher for a personal research project)"


def raw_path(raw_dir: Path, source: Source) -> Path:
    return raw_dir / f"{source.id}.{source.type}"


def fetch_source(source: Source, raw_dir: Path, force: bool = False) -> Path:
    """Download one source. Skips files that already exist unless force is set."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(raw_dir, source)
    if path.exists() and not force:
        return path

    response = requests.get(source.url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    _record(raw_dir, source, response.content)
    return path


def _record(raw_dir: Path, source: Source, content: bytes) -> None:
    """Keep a manifest of when each file was fetched and its hash, for reproducibility."""
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    manifest[source.id] = {
        "url": source.url,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")

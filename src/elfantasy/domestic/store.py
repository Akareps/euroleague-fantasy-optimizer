"""Cached provider responses with provenance, revisions and a status log.

    domestic/raw/<provider>/<kind>/<key>/<UTC stamp>_<sha256[:12]>.<ext>.gz
    domestic/raw/index.jsonl       one line per retrieval: provider, kind, key,
                                   url, season, game id, retrieved_at, sha256,
                                   parser version, path, changed
    domestic/status.jsonl          one line per attempt: ok, empty, unfinished,
                                   unsupported, failed or wrong_season

A body is written again only when it differs from the last one kept for its
key (a corrected box score keeps both revisions); the index records every
retrieval. Everything here is third-party data: it stays out of Git.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from elfantasy.domestic.records import PARSER_VERSION


class Missing(LookupError):
    """Offline: a response that was never fetched."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResponseStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.index_path = self.root / "raw" / "index.jsonl"
        self.status_path = self.root / "status.jsonl"
        self._latest: dict[tuple[str, str, str], dict] | None = None

    # ----------------------------------------------------------- responses
    def _load(self) -> dict[tuple[str, str, str], dict]:
        if self._latest is None:
            self._latest = {}
            for rec in self._lines(self.index_path):
                k = (rec["provider"], rec["kind"], rec["key"])
                if rec.get("path"):
                    self._latest[k] = rec
        return self._latest

    def latest(self, provider: str, kind: str, key: str) -> tuple[dict, str] | None:
        """The last kept response for a key: (index record, body)."""
        rec = self._load().get((provider, kind, str(key)))
        if rec is None:
            return None
        with gzip.open(self.root / rec["path"], "rt", encoding="utf-8") as fh:
            return rec, fh.read()

    def save(self, provider: str, kind: str, key: str, url: str, body: str, *,
             season: int, game_id: str | None = None, ext: str = "json") -> tuple[dict, bool]:  # fmt: skip
        """Record a retrieval; keep the body if it changed. Returns (record, changed)."""
        key = str(key)
        sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        prev = self._load().get((provider, kind, key))
        changed = prev is None or prev["sha256"] != sha
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        rec = {"provider": provider, "kind": kind, "key": key, "url": url, "season": season,
               "game_id": game_id, "retrieved_at": now(), "sha256": sha,
               "parser_version": PARSER_VERSION, "changed": changed,
               "revision": (prev or {}).get("revision", 0) + (1 if changed else 0),
               "path": prev["path"] if prev and not changed else None}  # fmt: skip
        if changed:
            rel = Path("raw") / provider / kind / _safe(key) / f"{stamp}_{sha[:12]}.{ext}.gz"
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(self.root / rel, "wt", encoding="utf-8") as fh:
                fh.write(body)
            rec["path"] = rel.as_posix()
        self._append(self.index_path, rec)
        self._load()[(provider, kind, key)] = rec
        return rec, changed

    def records(self) -> list[dict]:
        return self._lines(self.index_path)

    # -------------------------------------------------------------- status
    def status(self, provider: str, kind: str, key: str, outcome: str, detail: str = "") -> dict:
        rec = {"at": now(), "provider": provider, "kind": kind, "key": str(key),
               "outcome": outcome, "detail": detail[:300]}  # fmt: skip
        self._append(self.status_path, rec)
        return rec

    def statuses(self) -> list[dict]:
        return self._lines(self.status_path)

    def last_status(self) -> dict[tuple[str, str, str], dict]:
        out = {}
        for rec in self.statuses():
            out[(rec["provider"], rec["kind"], rec["key"])] = rec
        return out

    # ---------------------------------------------------------------- util
    @staticmethod
    def _append(path: Path, rec: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def _lines(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


def _safe(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in key)

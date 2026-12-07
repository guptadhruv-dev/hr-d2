from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
from pathlib import Path

from ibot.analytics.report import Report
from ibot.models import Transcript

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionStore:
    def __init__(self, data_dir: Path) -> None:
        self._root = data_dir / "sessions"

    def save(self, transcript: Transcript, report: Report) -> Path:
        path = self._dir(transcript.session_id) / "session.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "transcript": dataclasses.asdict(transcript),
            "report": dataclasses.asdict(report),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def load(self, session_id: str) -> dict:
        return json.loads((self._dir(session_id) / "session.json").read_text(encoding="utf-8"))

    def delete(self, session_id: str) -> bool:
        d = self._dir(session_id)
        if not d.exists():
            return False
        shutil.rmtree(d)
        return True

    def session_ids(self) -> list[str]:
        if not self._root.exists():
            return []
        return sorted(p.name for p in self._root.iterdir() if (p / "session.json").exists())

    def _dir(self, session_id: str) -> Path:
        if not _SAFE_ID.match(session_id):
            raise ValueError(f"invalid session id {session_id!r}")
        return self._root / session_id

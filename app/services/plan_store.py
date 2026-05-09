from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


@dataclass
class PlanStore:
    file_path: Path

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._save({"plans": {}})

    def save_plan(self, plan_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            data = self._load()
            payload = dict(payload)
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            data.setdefault("plans", {})[plan_id] = payload
            self._save(data)

    def get_plan(self, plan_id: str) -> Dict[str, Any] | None:
        data = self._load()
        return data.get("plans", {}).get(plan_id)

    def _load(self) -> Dict[str, Any]:
        with self.file_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: Dict[str, Any]) -> None:
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

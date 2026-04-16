"""Process health reporting via JSON heartbeat files.

Each long-running process writes a status file to data/status/{name}.json
that the web UI reads to determine if processes are alive.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class Heartbeat:
    """Writes periodic JSON heartbeat files to disk."""

    def __init__(self, name: str, status_dir: Path):
        self.name = name
        self.status_dir = Path(status_dir)
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.status_dir / f"{name}.json"
        self._last_write = 0.0

    def update(self, status: str = "running", **details: Any) -> None:
        """Write a heartbeat file with current timestamp, pid, status, and details."""
        payload = {
            "name": self.name,
            "pid": os.getpid(),
            "status": status,
            "last_heartbeat": datetime.now().isoformat(),
            **details,
        }
        # Write atomically: write to temp then rename
        tmp_path = self.file_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2))
        tmp_path.replace(self.file_path)
        self._last_write = time.monotonic()

    def should_write(self, interval: float) -> bool:
        """Check if enough time has passed since last write."""
        return (time.monotonic() - self._last_write) >= interval

    def stop(self) -> None:
        """Write a final 'stopped' heartbeat."""
        self.update(status="stopped")

    @staticmethod
    def read(file_path: Path) -> dict[str, Any] | None:
        """Read a heartbeat file. Returns None if file doesn't exist or is invalid."""
        try:
            return json.loads(Path(file_path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    @staticmethod
    def is_stale(heartbeat: dict[str, Any], threshold_seconds: float = 30.0) -> bool:
        """Check if a heartbeat is stale (last_heartbeat too old)."""
        try:
            last = datetime.fromisoformat(heartbeat["last_heartbeat"])
            age = (datetime.now() - last).total_seconds()
            return age > threshold_seconds
        except (KeyError, ValueError):
            return True

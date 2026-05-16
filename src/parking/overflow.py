"""Disk-aware destination router for recorder segments.

When the primary recordings disk runs low on free space, ``OverflowRouter``
diverts new segments to a secondary "overflow" mountpoint. The decision is
re-evaluated every time the recorder rotates segments — never mid-file —
so a half-written file always finishes on the disk it started on.

Hysteresis (``min_free_gb`` to switch *out* of primary, ``min_free_gb +
hysteresis_gb`` to switch *back*) prevents flapping when free space hovers
near the threshold. Last-choice state persists to ``<status_dir>/
overflow_state.json`` so a process restart respects the hysteresis band.

If ``overflow`` is None or the path isn't writable we log a single critical
line and *keep returning the primary path* — silently dropping recordings
when overflow is misconfigured would be worse than filling the primary disk.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

GB = 1024**3

_STATE_FILENAME = "overflow_state.json"
_TARGET_PRIMARY = "primary"
_TARGET_OVERFLOW = "overflow"


class OverflowRouter:
    """Picks ``primary`` or ``overflow`` directory for the next segment."""

    def __init__(
        self,
        primary: Path,
        overflow: Path | None,
        min_free_gb: float,
        hysteresis_gb: float,
        state_dir: Path,
        notifier=None,
    ):
        self.primary = Path(primary)
        self.overflow = Path(overflow) if overflow is not None else None
        self.min_free_gb = float(min_free_gb)
        self.hysteresis_gb = float(hysteresis_gb)
        self.state_dir = Path(state_dir)
        self.notifier = notifier

        self._state_path = self.state_dir / _STATE_FILENAME
        self._current_target = self._load_state()
        self._unavailable_warned = False

    # ---- public API --------------------------------------------------

    def choose_destination(self) -> Path:
        """Return the directory the next segment should be written to."""
        free_gb = self.primary_free_gb()
        new_target = self._decide_target(free_gb)
        if new_target != self._current_target:
            self._on_transition(self._current_target, new_target, free_gb)
            self._current_target = new_target
            self._save_state()
        return self._resolve_target(new_target)

    def primary_free_gb(self) -> float:
        """Return free space on the primary disk in GB."""
        return shutil.disk_usage(self.primary).free / GB

    @property
    def current_target(self) -> str:
        """Last chosen target ('primary' or 'overflow') — for status output."""
        return self._current_target

    # ---- internals ---------------------------------------------------

    def _decide_target(self, free_gb: float) -> str:
        """Apply hysteresis to decide where the next segment should go."""
        # If overflow is unusable we always stay on primary.
        if not self._overflow_available():
            return _TARGET_PRIMARY

        if self._current_target == _TARGET_PRIMARY:
            # On primary now — switch to overflow once free drops below min_free.
            if free_gb < self.min_free_gb:
                return _TARGET_OVERFLOW
            return _TARGET_PRIMARY
        else:
            # On overflow now — only return to primary once we're clearly above
            # min_free + hysteresis_gb.
            if free_gb >= self.min_free_gb + self.hysteresis_gb:
                return _TARGET_PRIMARY
            return _TARGET_OVERFLOW

    def _overflow_available(self) -> bool:
        """Return True if overflow path looks usable as a recording target."""
        if self.overflow is None:
            self._warn_overflow_unavailable("not configured")
            return False
        try:
            self.overflow.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._warn_overflow_unavailable(f"mkdir failed: {e}")
            return False
        if not os.access(self.overflow, os.W_OK):
            self._warn_overflow_unavailable("not writable")
            return False
        return True

    def _warn_overflow_unavailable(self, reason: str) -> None:
        if self._unavailable_warned:
            return
        logger.critical(
            "overflow: secondary disk unavailable (%s) — staying on primary even if low on space",
            reason,
        )
        self._unavailable_warned = True

    def _resolve_target(self, target: str) -> Path:
        if target == _TARGET_OVERFLOW and self.overflow is not None:
            return self.overflow
        return self.primary

    def _on_transition(self, old: str, new: str, free_gb: float) -> None:
        if new == _TARGET_OVERFLOW:
            logger.warning(
                "overflow: switching primary->overflow (primary free: %.1f GB)",
                free_gb,
            )
            self._notify_transition(new, free_gb)
        else:
            logger.info(
                "overflow: switching overflow->primary (primary free: %.1f GB)",
                free_gb,
            )
            self._notify_transition(new, free_gb)

    def _notify_transition(self, new_target: str, free_gb: float) -> None:
        if self.notifier is None or not getattr(self.notifier, "is_configured", False):
            return
        if new_target == _TARGET_OVERFLOW:
            title = "Parking recorder: switched to overflow disk"
            body = (
                f"Parking recorder switched to overflow disk (HDD). "
                f"Primary SSD free: {free_gb:.1f} GB."
            )
        else:
            title = "Parking recorder: back on primary disk"
            body = (
                f"Parking recorder returned to primary SSD. "
                f"Primary SSD free: {free_gb:.1f} GB."
            )
        try:
            self.notifier.send(title, body)
        except Exception as e:  # noqa: BLE001 — never let notify break recording
            logger.warning("overflow: notifier raised, ignoring: %s", e)

    # ---- state persistence ------------------------------------------

    def _load_state(self) -> str:
        try:
            data = json.loads(self._state_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return _TARGET_PRIMARY
        target = data.get("target")
        if target in (_TARGET_PRIMARY, _TARGET_OVERFLOW):
            return target
        return _TARGET_PRIMARY

    def _save_state(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"target": self._current_target}))
            tmp.replace(self._state_path)
        except OSError as e:
            logger.warning("overflow: could not persist state: %s", e)

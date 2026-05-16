"""Push notification helpers.

Two backends:

* ``Notifier`` — Pushover (requires a $5 one-time license + token+user_key).
* ``NtfyNotifier`` — ntfy.sh (free, zero-account; pick a topic and subscribe
  on the mobile app).

``build_notifier`` picks one based on config; ``CompositeNotifier`` lets us
fan out to both. All notifiers share rate limiting so a stuck recorder
can't flood your phone.
"""

from __future__ import annotations

import logging
import time

import requests

logger = logging.getLogger(__name__)


class _RateLimitedSender:
    """Shared rate-limiting + enabled-check helper."""

    def __init__(self, enabled: bool, min_interval: float, name: str):
        self._enabled = enabled
        self.min_interval = min_interval
        self._name = name
        self._last_send_time = 0.0

    @property
    def is_configured(self) -> bool:
        return self._enabled

    def _allowed(self) -> bool:
        if not self._enabled:
            logger.debug("%s not configured", self._name)
            return False
        elapsed = time.monotonic() - self._last_send_time
        if elapsed < self.min_interval:
            logger.info(
                "%s rate-limited (%.0fs since last, min=%.0fs)",
                self._name, elapsed, self.min_interval,
            )
            return False
        return True

    def _mark_sent(self) -> None:
        self._last_send_time = time.monotonic()


class Notifier(_RateLimitedSender):
    """Sends push notifications via Pushover."""

    def __init__(self, token: str, user: str, min_interval: float = 300.0):
        super().__init__(bool(token and user), min_interval, "Pushover")
        self.token = token
        self.user = user

    def send(self, title: str, message: str, priority: int = 0) -> bool:
        """Send a push notification.

        Args:
            title: Notification title.
            message: Notification body.
            priority: Pushover priority (-2 to 2).
        """
        if not self._allowed():
            return False
        try:
            resp = requests.post(
                "https://api.pushover.net/1/messages.json",
                data={
                    "token": self.token,
                    "user": self.user,
                    "title": title,
                    "message": message,
                    "priority": priority,
                },
                timeout=10,
            )
        except requests.RequestException as e:
            logger.error("Pushover send failed: %s", e)
            return False
        self._mark_sent()
        if resp.status_code == 200:
            logger.info("Pushover sent: %s", title)
            return True
        logger.error("Pushover API error %d: %s", resp.status_code, resp.text)
        return False


class NtfyNotifier(_RateLimitedSender):
    """Sends push notifications via ntfy.sh.

    ntfy is account-free: pick any topic name (treat it as a shared secret
    since anyone who knows it can subscribe) and subscribe via the mobile
    app or the web UI at https://ntfy.sh/<topic>.
    """

    def __init__(
        self,
        topic: str,
        server: str = "https://ntfy.sh",
        min_interval: float = 300.0,
    ):
        super().__init__(bool(topic), min_interval, "ntfy")
        self.topic = topic
        self.server = server.rstrip("/")

    def send(self, title: str, message: str, priority: int = 0) -> bool:
        """Send a push notification.

        priority maps to ntfy priority (1=min, 2=low, 3=default, 4=high, 5=max).
        For interface parity with Pushover we accept -2..2 and re-map.
        """
        if not self._allowed():
            return False
        ntfy_priority = max(1, min(5, 3 + priority))
        try:
            resp = requests.post(
                f"{self.server}/{self.topic}",
                data=message.encode("utf-8"),
                headers={
                    "Title": title,
                    "Priority": str(ntfy_priority),
                    "Tags": "warning,camera",
                },
                timeout=10,
            )
        except requests.RequestException as e:
            logger.error("ntfy send failed: %s", e)
            return False
        self._mark_sent()
        if resp.status_code == 200:
            logger.info("ntfy sent (topic=%s): %s", self.topic, title)
            return True
        logger.error("ntfy HTTP %d: %s", resp.status_code, resp.text[:200])
        return False


class CompositeNotifier:
    """Fan out to every configured backend.

    ``send`` returns True iff at least one backend delivered the message.
    Each backend rate-limits independently, so a wedge can still alert via
    a fresh channel even if the other was recently used.
    """

    def __init__(self, *notifiers: _RateLimitedSender):
        self.notifiers = list(notifiers)

    @property
    def is_configured(self) -> bool:
        return any(n.is_configured for n in self.notifiers)

    def send(self, title: str, message: str, priority: int = 0) -> bool:
        if not self.notifiers:
            logger.warning("No notifier configured; would have sent: %s", title)
            return False
        results = [n.send(title, message, priority) for n in self.notifiers]
        return any(results)


def build_notifier(
    pushover_token: str = "",
    pushover_user: str = "",
    ntfy_topic: str = "",
    ntfy_server: str = "https://ntfy.sh",
    min_interval: float = 300.0,
) -> CompositeNotifier:
    """Build a CompositeNotifier from config; unconfigured backends are skipped."""
    backends: list[_RateLimitedSender] = []
    if pushover_token and pushover_user:
        backends.append(Notifier(pushover_token, pushover_user, min_interval))
    if ntfy_topic:
        backends.append(NtfyNotifier(ntfy_topic, ntfy_server, min_interval))
    return CompositeNotifier(*backends)

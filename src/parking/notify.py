"""Pushover notification helper.

Sends push notifications via the Pushover API for enforcement schedule changes.
"""

import logging
import time

import requests

logger = logging.getLogger(__name__)


class Notifier:
    """Sends push notifications via Pushover."""

    def __init__(self, token: str, user: str, min_interval: float = 300.0):
        """
        Args:
            token: Pushover application token.
            user: Pushover user key.
            min_interval: Minimum seconds between notifications (rate limit).
        """
        self.token = token
        self.user = user
        self.min_interval = min_interval
        self._last_send_time = 0.0
        self._enabled = bool(token and user)

    @property
    def is_configured(self) -> bool:
        return self._enabled

    def send(self, title: str, message: str, priority: int = 0) -> bool:
        """Send a push notification.

        Args:
            title: Notification title.
            message: Notification body.
            priority: Pushover priority (-2 to 2).

        Returns:
            True if sent successfully, False otherwise.
        """
        if not self._enabled:
            logger.warning("Pushover not configured (missing token or user key)")
            return False

        # Rate limiting
        elapsed = time.monotonic() - self._last_send_time
        if elapsed < self.min_interval:
            logger.info(
                "Notification rate-limited (%.0fs since last, min=%.0fs)",
                elapsed, self.min_interval,
            )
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
            self._last_send_time = time.monotonic()

            if resp.status_code == 200:
                logger.info("Notification sent: %s", title)
                return True
            else:
                logger.error("Pushover API error %d: %s", resp.status_code, resp.text)
                return False
        except requests.RequestException as e:
            logger.error("Failed to send notification: %s", e)
            return False

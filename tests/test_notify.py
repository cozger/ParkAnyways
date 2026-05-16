"""Tests for parking.notify — Pushover, ntfy, and composite notifiers."""

from unittest.mock import MagicMock, patch

from parking.notify import (
    CompositeNotifier,
    Notifier,
    NtfyNotifier,
    build_notifier,
)


class TestNotifierConfig:
    def test_configured_with_both_keys(self):
        n = Notifier(token="tok", user="usr")
        assert n.is_configured

    def test_not_configured_missing_token(self):
        n = Notifier(token="", user="usr")
        assert not n.is_configured

    def test_not_configured_missing_user(self):
        n = Notifier(token="tok", user="")
        assert not n.is_configured


class TestNotifierSend:
    @patch("parking.notify.requests.post")
    def test_sends_correct_payload(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = Notifier(token="test_token", user="test_user", min_interval=0)

        result = n.send("Test Title", "Test message body")

        assert result is True
        mock_post.assert_called_once()
        call_data = mock_post.call_args[1]["data"]
        assert call_data["token"] == "test_token"
        assert call_data["user"] == "test_user"
        assert call_data["title"] == "Test Title"
        assert call_data["message"] == "Test message body"

    @patch("parking.notify.requests.post")
    def test_api_error_returns_false(self, mock_post):
        mock_post.return_value = MagicMock(status_code=400, text="Bad request")
        n = Notifier(token="tok", user="usr", min_interval=0)

        result = n.send("Title", "Body")
        assert result is False

    def test_not_configured_returns_false(self):
        n = Notifier(token="", user="")
        result = n.send("Title", "Body")
        assert result is False


class TestNotifierRateLimit:
    @patch("parking.notify.requests.post")
    def test_rate_limited(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = Notifier(token="tok", user="usr", min_interval=300)

        assert n.send("First", "msg") is True
        assert n.send("Second", "msg") is False  # Rate limited

        assert mock_post.call_count == 1

    @patch("parking.notify.requests.post")
    def test_zero_interval_no_limit(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = Notifier(token="tok", user="usr", min_interval=0)

        assert n.send("First", "msg") is True
        assert n.send("Second", "msg") is True
        assert mock_post.call_count == 2


class TestNtfyNotifier:
    def test_configured_with_topic(self):
        n = NtfyNotifier(topic="my-topic")
        assert n.is_configured

    def test_not_configured_without_topic(self):
        n = NtfyNotifier(topic="")
        assert not n.is_configured

    @patch("parking.notify.requests.post")
    def test_sends_correct_payload(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = NtfyNotifier(topic="parking-can", min_interval=0)

        assert n.send("Wedged", "needs replug") is True
        mock_post.assert_called_once()
        url = mock_post.call_args[0][0]
        kwargs = mock_post.call_args[1]
        assert url == "https://ntfy.sh/parking-can"
        assert kwargs["data"] == b"needs replug"
        assert kwargs["headers"]["Title"] == "Wedged"
        # priority=0 (default Pushover-style) maps to ntfy priority 3
        assert kwargs["headers"]["Priority"] == "3"

    @patch("parking.notify.requests.post")
    def test_priority_mapping_clamped(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = NtfyNotifier(topic="t", min_interval=0)
        n.send("title", "body", priority=5)  # way over range
        assert mock_post.call_args[1]["headers"]["Priority"] == "5"
        n.send("title", "body", priority=-5)
        assert mock_post.call_args[1]["headers"]["Priority"] == "1"

    @patch("parking.notify.requests.post")
    def test_custom_server(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = NtfyNotifier(topic="t", server="https://ntfy.example.com/", min_interval=0)
        n.send("a", "b")
        assert mock_post.call_args[0][0] == "https://ntfy.example.com/t"


class TestBuildNotifier:
    def test_empty_config_returns_empty_composite(self):
        n = build_notifier()
        assert isinstance(n, CompositeNotifier)
        assert not n.is_configured
        assert n.send("t", "m") is False

    def test_picks_pushover_only(self):
        n = build_notifier(pushover_token="t", pushover_user="u")
        assert n.is_configured
        assert len(n.notifiers) == 1
        assert isinstance(n.notifiers[0], Notifier)

    def test_picks_ntfy_only(self):
        n = build_notifier(ntfy_topic="x")
        assert n.is_configured
        assert len(n.notifiers) == 1
        assert isinstance(n.notifiers[0], NtfyNotifier)

    def test_picks_both_when_both_configured(self):
        n = build_notifier(pushover_token="t", pushover_user="u", ntfy_topic="x")
        assert len(n.notifiers) == 2


class TestCompositeNotifier:
    @patch("parking.notify.requests.post")
    def test_fan_out_to_all_backends(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        n = build_notifier(
            pushover_token="t", pushover_user="u",
            ntfy_topic="x", min_interval=0,
        )
        assert n.send("title", "msg") is True
        # One call to Pushover, one to ntfy
        assert mock_post.call_count == 2

    @patch("parking.notify.requests.post")
    def test_returns_true_if_any_succeeds(self, mock_post):
        # First call (Pushover) fails, second (ntfy) succeeds
        mock_post.side_effect = [
            MagicMock(status_code=500, text="err"),
            MagicMock(status_code=200),
        ]
        n = build_notifier(
            pushover_token="t", pushover_user="u",
            ntfy_topic="x", min_interval=0,
        )
        assert n.send("title", "msg") is True

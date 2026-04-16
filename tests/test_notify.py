"""Tests for parking.notify — Pushover notifications."""

from unittest.mock import MagicMock, patch

from parking.notify import Notifier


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

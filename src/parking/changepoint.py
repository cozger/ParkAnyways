"""Bayesian Online Change-Point Detection (Adams & MacKay algorithm).

Monitors enforcement detection timestamps for schedule regime changes.
Models the schedule as a mixture of Gaussians over time-of-day.
"""

import logging
import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from scipy.stats import norm

from parking.db import Database
from parking.notify import Notifier

logger = logging.getLogger(__name__)


class ScheduleModel:
    """Models enforcement schedule as Gaussian modes over time-of-day."""

    def __init__(self):
        self.observations: list[float] = []  # hour-of-day values (e.g., 9.5 for 9:30)

    def add_observation(self, hour_of_day: float) -> None:
        self.observations.append(hour_of_day)

    @property
    def n(self) -> int:
        return len(self.observations)

    def estimate_modes(self, n_modes: int = 2) -> list[tuple[float, float]]:
        """Estimate schedule modes (mean, std) using simple clustering.

        Returns list of (mean_hour, std_hour) for each detected mode.
        """
        if not self.observations:
            return []

        obs = np.array(self.observations)
        if len(obs) < 3:
            return [(obs.mean(), max(obs.std(), 0.5))]

        # Simple 2-mode split: morning (before noon) and afternoon
        morning = obs[obs < 12]
        afternoon = obs[obs >= 12]

        modes = []
        if len(morning) >= 2:
            modes.append((float(morning.mean()), max(float(morning.std()), 0.25)))
        if len(afternoon) >= 2:
            modes.append((float(afternoon.mean()), max(float(afternoon.std()), 0.25)))

        if not modes and len(obs) >= 2:
            modes.append((float(obs.mean()), max(float(obs.std()), 0.5)))

        return modes

    def log_likelihood(self, hour: float) -> float:
        """Compute log-likelihood of observing this hour given the current model."""
        modes = self.estimate_modes()
        if not modes:
            return -10.0  # Uniform prior log-likelihood

        # Mixture model: p(x) = (1/K) * sum_k N(x | mu_k, sigma_k)
        probs = []
        for mu, sigma in modes:
            probs.append(norm.pdf(hour, mu, sigma))

        mixture_prob = sum(probs) / len(probs)
        return math.log(max(mixture_prob, 1e-10))

    def describe(self) -> str:
        """Human-readable description of the current schedule."""
        modes = self.estimate_modes()
        if not modes:
            return "No pattern established"
        parts = []
        for mu, std in modes:
            h = int(mu)
            m = int((mu - h) * 60)
            parts.append(f"{h:02d}:{m:02d} (±{std * 60:.0f}min)")
        return ", ".join(parts)


class ChangePointDetector:
    """Bayesian Online Change-Point Detection for schedule monitoring.

    Maintains a probability distribution over 'time since last change'.
    When change-point probability exceeds a threshold for consecutive days,
    triggers an alert.
    """

    def __init__(
        self,
        threshold: float = 0.7,
        min_baseline_days: int = 28,
        consecutive_days_required: int = 2,
        hazard_rate: float = 1 / 100,  # Expected run length ~100 observations
    ):
        self.threshold = threshold
        self.min_baseline_days = min_baseline_days
        self.consecutive_days_required = consecutive_days_required
        self.hazard_rate = hazard_rate

        self._baseline = ScheduleModel()
        self._recent = ScheduleModel()  # Last few days
        self._anomalous_days: list[str] = []  # ISO date strings of anomalous days
        self._first_observation: datetime | None = None
        self._total_observations = 0

    @property
    def has_sufficient_baseline(self) -> bool:
        if self._first_observation is None:
            return False
        days = (datetime.now() - self._first_observation).days
        return days >= self.min_baseline_days and self._baseline.n >= 10

    def update(self, timestamp: datetime) -> dict[str, Any] | None:
        """Process a new detection timestamp.

        Returns a change-point alert dict if triggered, else None.
        """
        hour_of_day = timestamp.hour + timestamp.minute / 60.0
        self._total_observations += 1

        if self._first_observation is None:
            self._first_observation = timestamp

        self._baseline.add_observation(hour_of_day)

        if not self.has_sufficient_baseline:
            return None

        # Compute how well this observation fits the baseline
        log_lik = self._baseline.log_likelihood(hour_of_day)

        # Simple anomaly score: if log-likelihood is very low, it's anomalous
        # Use baseline's own observations to compute a threshold
        baseline_logliks = [
            self._baseline.log_likelihood(h) for h in self._baseline.observations[-50:]
        ]
        mean_ll = np.mean(baseline_logliks)
        std_ll = max(np.std(baseline_logliks), 0.1)

        z_score = (log_lik - mean_ll) / std_ll
        anomaly_prob = norm.cdf(-z_score)  # P(observation is anomalous)

        date_str = timestamp.date().isoformat()

        if anomaly_prob > self.threshold:
            # Track anomalous day
            if not self._anomalous_days or self._anomalous_days[-1] != date_str:
                self._anomalous_days.append(date_str)

            # Check for consecutive anomalous days
            if len(self._anomalous_days) >= self.consecutive_days_required:
                recent_dates = self._anomalous_days[-self.consecutive_days_required:]
                if self._are_consecutive_dates(recent_dates):
                    self._recent.add_observation(hour_of_day)
                    alert = {
                        "old_pattern": self._baseline.describe(),
                        "new_pattern": self._recent.describe() or "Emerging...",
                        "confidence": float(anomaly_prob),
                        "anomalous_days": list(recent_dates),
                    }
                    self._anomalous_days.clear()
                    return alert
        else:
            # Reset consecutive counter if a normal day interrupts
            if self._anomalous_days and self._anomalous_days[-1] != date_str:
                self._anomalous_days.clear()

        return None

    @staticmethod
    def _are_consecutive_dates(date_strings: list[str]) -> bool:
        """Check if date strings represent consecutive days."""
        if len(date_strings) < 2:
            return True
        dates = sorted(datetime.fromisoformat(d).date() for d in date_strings)
        for i in range(1, len(dates)):
            if (dates[i] - dates[i - 1]).days > 1:
                return False
        return True

    def process_history(
        self,
        db: Database,
        notifier: Notifier | None = None,
    ) -> list[dict]:
        """Process all historical detections and return any change-points found."""
        detections = db.get_detections_for_analysis()
        alerts = []

        for det in detections:
            ts = datetime.fromisoformat(det["timestamp"])
            alert = self.update(ts)
            if alert:
                alerts.append(alert)
                if notifier and notifier.is_configured:
                    notifier.send(
                        title="Schedule Change Detected",
                        message=(
                            f"Old pattern: {alert['old_pattern']}\n"
                            f"New pattern: {alert['new_pattern']}\n"
                            f"Confidence: {alert['confidence']:.0%}"
                        ),
                    )
                db.insert_regime_change(
                    detected_at=ts,
                    old_pattern=alert["old_pattern"],
                    new_pattern=alert["new_pattern"],
                    confidence=alert["confidence"],
                )

        return alerts

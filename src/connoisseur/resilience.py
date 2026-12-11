"""Resilience primitives and circuit breaker guards for Pass 2 hardening."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a caller explicitly rejects execution during an open circuit."""


class CircuitBreakerSnapshot(BaseModel):
    """Serializable health snapshot of a CircuitBreaker instance."""

    state: CircuitState
    consecutive_failures: int
    failure_threshold: int
    recovery_timeout_seconds: float
    total_trips: int


class CircuitBreaker:
    """Three-state circuit breaker protecting external model and transport calls."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_seconds <= 0.0:
            raise ValueError("recovery_timeout_seconds must be > 0")

        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._clock_fn = clock_fn

        self._state: CircuitState = "closed"
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False
        self.total_trips = 0

    @property
    def state(self) -> CircuitState:
        """Return current circuit state, promoting open circuits after recovery timeout."""
        if self._state == "open" and self._opened_at is not None:
            elapsed = self._clock_fn() - self._opened_at
            if elapsed >= self.recovery_timeout_seconds:
                self._state = "half_open"
                self._half_open_probe_in_flight = False
        return self._state

    def allow_request(self) -> bool:
        """Return True if execution is permitted; short-circuits immediately when open."""
        current = self.state
        if current == "closed":
            return True
        if current == "half_open" and not self._half_open_probe_in_flight:
            self._half_open_probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit after a healthy execution."""
        self._state = "closed"
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        """Record an execution failure and open the circuit once threshold is crossed."""
        current = self.state
        self._consecutive_failures += 1
        self._half_open_probe_in_flight = False
        if current == "half_open" or self._consecutive_failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = self._clock_fn()
            self.total_trips += 1

    def reset(self) -> None:
        """Restore circuit breaker to initial closed state."""
        self._state = "closed"
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_probe_in_flight = False

    def snapshot(self) -> CircuitBreakerSnapshot:
        """Return a structured snapshot suitable for health endpoints and audit traces."""
        return CircuitBreakerSnapshot(
            state=self.state,
            consecutive_failures=self._consecutive_failures,
            failure_threshold=self.failure_threshold,
            recovery_timeout_seconds=self.recovery_timeout_seconds,
            total_trips=self.total_trips,
        )

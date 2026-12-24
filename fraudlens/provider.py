"""Conservative process-local pacing for the live Groq client.

This is not a provider token quota estimator or a multi-process rate limiter.
The same gate covers tool-bound calls and concurrent specialist stages.
"""
import math
import re
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

MIN_INTERVAL = 21.0  # at most three starts per rolling minute per process/model
MAX_RETRIES = 2
MAX_RETRY_WAIT = 90.0


class ProviderRateLimited(RuntimeError):
    def __init__(self, reason, retry_after=None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def is_rate_limit(exc):
    return (isinstance(exc, ProviderRateLimited)
            or type(exc).__name__ == "RateLimitError"
            or getattr(exc, "status_code", None) == 429
            or getattr(getattr(exc, "response", None), "status_code", None) == 429)


def rate_details(exc):
    """Expose only safe, structured diagnostics; never dump headers or API keys."""
    if isinstance(exc, ProviderRateLimited):
        return exc.reason, exc.retry_after
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    retry = headers.get("retry-after")
    try:
        seconds = float(retry)
    except (ValueError, TypeError):
        try:
            seconds = (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError, AttributeError):
            seconds = None
    if seconds is not None:
        seconds = max(0.0, seconds) if math.isfinite(seconds) else None
    message = str(exc).lower()
    daily = bool(re.search(r"\b(?:rpd|tpd)\b|per day|daily (?:quota|limit)", message))
    return ("daily_quota" if daily else "provider_rate_limit"), seconds


class RequestGate:
    def __init__(self, interval=MIN_INTERVAL, retries=MAX_RETRIES,
                 max_wait=MAX_RETRY_WAIT, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.retries, self.max_wait = interval, retries, max_wait
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self.next_start = 0.0
        self.blocked = None

    def invoke(self, call):
        # Hold the lock through each call AND retries: other specialists must
        # not consume more quota while one is cooling down.
        with self.lock:
            if self.blocked is not None:
                raise ProviderRateLimited(*self.blocked)
            for attempt in range(self.retries + 1):
                delay = max(0.0, self.next_start - self.clock())
                if delay:
                    self.sleep(delay)
                self.next_start = self.clock() + self.interval
                try:
                    return call()
                except Exception as exc:
                    if not is_rate_limit(exc):
                        raise
                    reason, seconds = rate_details(exc)
                    wait = max(2 ** attempt, seconds if seconds is not None else 65.0)
                    if reason == "daily_quota" or wait > self.max_wait or attempt == self.retries:
                        self.blocked = (reason, seconds)
                        raise ProviderRateLimited(reason, seconds) from exc
                    self.next_start = max(self.next_start, self.clock() + wait)
                    print(f"Groq rate limited; waiting at least {wait:.1f}s "
                          f"(retry {attempt + 1}/{self.retries}).", file=sys.stderr, flush=True)


class PacedModel:
    def __init__(self, model, gate):
        self.model, self.gate = model, gate

    def bind_tools(self, tools):
        return PacedModel(self.model.bind_tools(tools), self.gate)

    def invoke(self, messages):
        return self.gate.invoke(lambda: self.model.invoke(messages))


_GATES = {}
_GATES_LOCK = threading.Lock()


def paced_model(model_name, model):
    with _GATES_LOCK:
        if model_name not in _GATES:
            _GATES[model_name] = RequestGate()
        gate = _GATES[model_name]
    return PacedModel(model, gate)

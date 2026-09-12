"""Conservative generic HTTP acquisition utilities."""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from avm.acquisition.models import FetchOutcome


@dataclass(frozen=True, slots=True)
class FetcherConfig:
    """Runtime controls for the generic fetcher."""

    user_agent: str = "hanoi-apartment-avm/0.1"
    timeout_seconds: float = 20.0
    rate_delay_seconds: float = 1.0
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0
    crawler_version: str = "0.1.0"

    @classmethod
    def from_env(cls) -> FetcherConfig:
        """Build configuration from optional local environment variables."""

        defaults = cls()
        return cls(
            user_agent=os.getenv("AVM_USER_AGENT", defaults.user_agent),
            timeout_seconds=float(
                os.getenv(
                    "AVM_FETCH_TIMEOUT_SECONDS", str(defaults.timeout_seconds)
                )
            ),
            rate_delay_seconds=float(
                os.getenv(
                    "AVM_FETCH_RATE_DELAY_SECONDS",
                    str(defaults.rate_delay_seconds),
                )
            ),
            max_retries=int(
                os.getenv("AVM_FETCH_MAX_RETRIES", str(defaults.max_retries))
            ),
            retry_backoff_seconds=float(
                os.getenv(
                    "AVM_FETCH_RETRY_BACKOFF_SECONDS",
                    str(defaults.retry_backoff_seconds),
                )
            ),
            crawler_version=os.getenv(
                "AVM_CRAWLER_VERSION", defaults.crawler_version
            ),
        )


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Raw result of a fetch attempt, before source validation."""

    request_url: str
    final_url: str | None
    fetched_at_utc: datetime
    http_status: int | None
    content_type: str | None
    fetch_outcome: FetchOutcome
    error_type: str | None
    body: bytes | None
    response_metadata: dict[str, str] | None = None


class HttpFetcher:
    """A rate-limited, retry-limited fetcher using Python's standard library."""

    _TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        config: FetcherConfig | None = None,
        *,
        opener: Callable[..., Any] = urlopen,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or FetcherConfig.from_env()
        self._opener = opener
        self._sleep = sleep
        self._clock = clock or (lambda: datetime.now(UTC))
        self._last_request_at: float | None = None

    def fetch(self, request_url: str) -> FetchResult:
        """Fetch a URL and classify transient, HTTP, and transport outcomes."""

        last_result: FetchResult | None = None
        attempts = self.config.max_retries + 1

        for attempt in range(attempts):
            self._wait_for_rate_limit()
            request = Request(
                request_url,
                headers={"User-Agent": self.config.user_agent},
                method="GET",
            )
            try:
                with self._opener(
                    request, timeout=self.config.timeout_seconds
                ) as response:
                    status = int(getattr(response, "status", 200))
                    body = response.read()
                    result = FetchResult(
                        request_url=request_url,
                        final_url=response.geturl(),
                        fetched_at_utc=self._utc_now(),
                        http_status=status,
                        content_type=_content_type(response),
                        fetch_outcome=(
                            FetchOutcome.SUCCESS
                            if status < 400
                            else FetchOutcome.HTTP_ERROR
                        ),
                        error_type=None if status < 400 else f"http_{status}",
                        body=body,
                        response_metadata=_selected_response_metadata(response),
                    )
            except HTTPError as error:
                result = FetchResult(
                    request_url=request_url,
                    final_url=error.geturl(),
                    fetched_at_utc=self._utc_now(),
                    http_status=error.code,
                    content_type=_content_type(error),
                    fetch_outcome=FetchOutcome.HTTP_ERROR,
                    error_type=f"http_{error.code}",
                    body=_read_error_body(error),
                    response_metadata=_selected_response_metadata(error),
                )
                last_result = result
                if (
                    error.code in self._TRANSIENT_HTTP_STATUSES
                    and attempt < attempts - 1
                ):
                    self._sleep(self.config.retry_backoff_seconds * (attempt + 1))
                    continue
                return result
            except TimeoutError:
                result = FetchResult(
                    request_url=request_url,
                    final_url=None,
                    fetched_at_utc=self._utc_now(),
                    http_status=None,
                    content_type=None,
                    fetch_outcome=FetchOutcome.TIMEOUT,
                    error_type="timeout",
                    body=None,
                )
            except URLError as error:
                is_timeout = isinstance(error.reason, (TimeoutError, socket.timeout))
                result = FetchResult(
                    request_url=request_url,
                    final_url=None,
                    fetched_at_utc=self._utc_now(),
                    http_status=None,
                    content_type=None,
                    fetch_outcome=(
                        FetchOutcome.TIMEOUT
                        if is_timeout
                        else FetchOutcome.CONNECTION_ERROR
                    ),
                    error_type="timeout" if is_timeout else "url_error",
                    body=None,
                )
            except OSError:
                result = FetchResult(
                    request_url=request_url,
                    final_url=None,
                    fetched_at_utc=self._utc_now(),
                    http_status=None,
                    content_type=None,
                    fetch_outcome=FetchOutcome.CONNECTION_ERROR,
                    error_type="os_error",
                    body=None,
                )

            last_result = result
            if (
                result.fetch_outcome
                in {FetchOutcome.TIMEOUT, FetchOutcome.CONNECTION_ERROR}
                and attempt < attempts - 1
            ):
                self._sleep(self.config.retry_backoff_seconds * (attempt + 1))
                continue
            return result

        assert last_result is not None
        return last_result

    def _wait_for_rate_limit(self) -> None:
        now = time.monotonic()
        if self._last_request_at is not None:
            remaining = self.config.rate_delay_seconds - (now - self._last_request_at)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = time.monotonic()

    def _utc_now(self) -> datetime:
        current = self._clock()
        if current.tzinfo is None:
            return current.replace(tzinfo=UTC)
        return current.astimezone(UTC)


def _content_type(response: Any) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    get_content_type = getattr(headers, "get_content_type", None)
    if callable(get_content_type):
        return get_content_type()
    return headers.get("Content-Type")


def _read_error_body(error: HTTPError) -> bytes | None:
    try:
        return error.read()
    except OSError:
        return None


def _selected_response_metadata(response: Any) -> dict[str, str] | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    selected: dict[str, str] = {}
    for name in ("ETag", "Last-Modified", "Content-Length", "Retry-After"):
        value = headers.get(name)
        if value is not None:
            selected[name] = str(value)
    return selected or None

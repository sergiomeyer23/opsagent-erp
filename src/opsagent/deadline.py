"""Deadlines for blocking work, with a definite answer to "did it commit?"."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TypeVar

from .errors import ErrorCode, ToolError

T = TypeVar("T")


class CommitGuard:
    """Decides, exactly once, whether a call commits or is abandoned by its timed-out caller."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = "open"

    def claim_commit(self) -> None:
        with self._lock:
            if self._state == "abandoned":
                raise ToolError(ErrorCode.TIMEOUT, "deadline passed before commit; rolled back", retryable=True)
            self._state = "committing"

    def abandon(self) -> bool:
        with self._lock:
            if self._state == "open":
                self._state = "abandoned"
            return self._state == "abandoned"

    @property
    def abandoned(self) -> bool:
        return self._state == "abandoned"


def run_with_deadline(work: Callable[[CommitGuard], T], *, name: str, timeout_s: float) -> T:
    """Run ``work`` on its own thread and wait at most ``timeout_s`` for it.

    TIMEOUT means the work is certain never to commit. If its commit had already begun, the caller
    waits once more for the real result; failing that, it gets OUTCOME_UNKNOWN and must reconcile.
    """
    guard = CommitGuard()
    future: Future[T] = Future()
    context = contextvars.copy_context()  # keeps the OpenTelemetry parent span

    def target() -> None:
        try:
            future.set_result(context.run(work, guard))
        except BaseException as exc:  # noqa: BLE001 - handed over to the caller
            future.set_exception(exc)

    threading.Thread(target=target, name=f"tool-{name}", daemon=True).start()
    try:
        return future.result(timeout_s)
    except FutureTimeout:
        if guard.abandon():
            raise ToolError(ErrorCode.TIMEOUT, f"{name} exceeded {timeout_s:g}s", retryable=True) from None
    try:
        return future.result(timeout_s)
    except FutureTimeout:
        raise ToolError(
            ErrorCode.OUTCOME_UNKNOWN, f"{name} was still committing after {2 * timeout_s:g}s", retryable=True
        ) from None

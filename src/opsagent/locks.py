"""Short-lived mutual exclusion: Redis across processes, a plain lock within one.

Locks reduce contention; they are not the safety mechanism. The unique idempotency key written in
the same transaction as the effect guarantees exactly-once, and ``runs.epoch`` fences off a worker
whose lease was lost.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

logger = logging.getLogger("opsagent.locks")


class LockTimeout(Exception):
    pass


class LockManager(Protocol):
    def hold(self, name: str, *, wait_s: float = 10.0) -> Any: ...


class InProcessLocks:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def hold(self, name: str, *, wait_s: float = 10.0) -> Iterator[None]:
        with self._guard:
            lock, users = self._locks.get(name, (threading.Lock(), 0))
            self._locks[name] = (lock, users + 1)
        acquired = lock.acquire(timeout=wait_s)
        try:
            if not acquired:
                raise LockTimeout(name)
            yield
        finally:
            if acquired:
                lock.release()
            with self._guard:
                lock, users = self._locks[name]
                if users == 1:
                    del self._locks[name]
                else:
                    self._locks[name] = (lock, users - 1)


class RedisLocks:
    """SET NX PX with an owner token, renewed while held.

    redis-py's Lock renews and releases through scripts that first compare the token, so a holder that
    lost its lease can neither extend nor delete the next owner's.
    """

    def __init__(self, client: Any, *, ttl_s: float = 60.0) -> None:
        self._client = client
        self._ttl_s = ttl_s

    @contextmanager
    def hold(self, name: str, *, wait_s: float = 10.0) -> Iterator[None]:
        from redis.exceptions import LockNotOwnedError

        lock = self._client.lock(
            f"opsagent:lock:{name}", timeout=self._ttl_s, blocking_timeout=wait_s, sleep=0.02,
            thread_local=False,  # the renewal thread needs the owner token too
        )
        if not lock.acquire():
            raise LockTimeout(name)
        done = threading.Event()
        renewer = threading.Thread(target=self._renew, args=(lock, name, done), name="lock-renewal", daemon=True)
        renewer.start()
        try:
            yield
        finally:
            done.set()
            renewer.join()
            try:
                lock.release()
            except LockNotOwnedError:
                pass  # lease lost; database constraints and the run epoch still protect the effects

    def _renew(self, lock: Any, name: str, done: threading.Event) -> None:
        from redis.exceptions import LockNotOwnedError, RedisError

        while not done.wait(self._ttl_s / 3):
            try:
                lock.reacquire()  # resets the TTL, only if we still own the lock
            except LockNotOwnedError:
                logger.warning("lost the lease on %s", name)
                return
            except RedisError as exc:
                logger.warning("could not renew the lease on %s (%s)", name, type(exc).__name__)


def make_locks(redis_url: str | None) -> LockManager:
    if not redis_url:
        return InProcessLocks()
    import redis

    return RedisLocks(redis.Redis.from_url(redis_url))

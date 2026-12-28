"""How the agent reaches tools: directly (tests, simple deployments) or through MCP over stdio."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Protocol

from mcp import Client, ConnectionClosedError, StdioServerParameters
from pydantic import ValidationError

from .config import Settings
from .errors import ErrorCode
from .gateway import ToolGateway
from .schemas import ToolEnvelope, ToolFailure
from .tools import REGISTRY


class ToolClient(Protocol):
    def call(self, tool: str, arguments: dict[str, Any]) -> ToolEnvelope[Any]: ...

    def close(self) -> None: ...


class InProcessToolClient:
    def __init__(self, gateway: ToolGateway) -> None:
        self._gateway = gateway

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolEnvelope[Any]:
        return self._gateway.call(tool, arguments)

    def close(self) -> None:
        pass


class _McpSession:
    """One MCP connection with the thread and event loop it lives on. Never restarted, only replaced."""

    def __init__(self, server: Any) -> None:
        self._server = server
        self.client: Client | None = None  # None before the connection is up and after it is gone
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._serve, name="mcp-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(30):
            self.close()
            raise RuntimeError("MCP server did not start within 30s")
        if self._error:
            raise RuntimeError("could not start the MCP session") from self._error

    def _serve(self) -> None:
        try:
            asyncio.run(self._run())  # on the way out this cancels calls still waiting for an answer
        except BaseException as exc:  # noqa: BLE001 - surfaced by the constructor or by the next call
            self._error = exc
        finally:
            self.client = None
            self._ready.set()

    async def _run(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        async with Client(self._server) as client:
            self.client = client
            self._ready.set()
            await self._stop.wait()
            self.client = None

    def submit(self, call: Callable[[Client], Coroutine[Any, Any, Any]]) -> Future[Any]:
        client, loop = self.client, self._loop
        if client is None or loop is None:
            raise _NotConnected
        coroutine = call(client)
        try:
            return asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError:  # the loop was closed a moment ago
            coroutine.close()
            raise _NotConnected from None

    def close(self) -> None:
        if self._loop is not None and self._stop is not None and self._thread.is_alive():
            try:
                self._loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:  # the loop closed by itself in the meantime
                pass
            self._thread.join(10)


class _NotConnected(Exception):
    """There is no live session, so the request was certainly not sent."""


class McpToolClient:
    """Synchronous facade over one long-lived MCP session, which is replaced when it dies."""

    def __init__(self, server: Any, *, timeout_s: float = 5.0) -> None:
        self._server = server
        # The server enforces the tool timeout; the client waits longer so it hears the verdict.
        self._timeout_s = timeout_s * 2 + 2
        self._lifecycle = threading.Lock()
        self._closed = False
        self._session = _McpSession(server)

    def _reconnect(self, broken: _McpSession) -> None:
        """Replace a dead session (for example, the server process crashed) once, whoever notices first."""
        with self._lifecycle:
            if not self._closed and self._session is broken:
                broken.close()
                self._session = _McpSession(self._server)

    @classmethod
    def stdio(cls, settings: Settings) -> McpToolClient:
        env = {k: v for k, v in os.environ.items() if k.startswith(("OPSAGENT_", "OTEL_", "LANGFUSE_", "PATH"))}
        env |= {
            "OPSAGENT_DATABASE_URL": settings.database_url,
            "OPSAGENT_TOOL_TIMEOUT_S": str(settings.tool_timeout_s),
            "OPSAGENT_BUSINESS_DATE": settings.business_date.isoformat(),
            "OPSAGENT_TRACE_EXPORTER": settings.trace_exporter,
        }
        if settings.redis_url:
            env["OPSAGENT_REDIS_URL"] = settings.redis_url
        for name in ("OPSAGENT_APPROVER_TOKENS", "OPSAGENT_REQUESTER_TOKENS"):
            env.pop(name, None)  # the tool process has no business knowing them
        return cls(
            StdioServerParameters(command=sys.executable, args=["-m", "opsagent.mcp_server"], env=env),
            timeout_s=settings.tool_timeout_s,
        )

    def list_tools(self) -> list[Any]:
        return self._session.submit(lambda client: client.list_tools()).result(10).tools

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolEnvelope[Any]:
        session = self._session
        try:
            if session.client is None:  # an earlier restart failed: try again
                self._reconnect(session)
                session = self._session
            future = session.submit(lambda client: client.call_tool(tool, arguments))
        except (_NotConnected, RuntimeError) as exc:
            return _unavailable(str(exc) or "MCP session is closed")
        try:
            result = future.result(self._timeout_s)
        except FutureTimeout:
            future.cancel()
            return _lost(tool, "MCP server did not answer")
        except ConnectionClosedError:
            try:
                self._reconnect(session)
            except RuntimeError as exc:
                return _lost(tool, str(exc))
            return _lost(tool, "MCP session was lost and has been restarted")
        except Exception as exc:  # noqa: BLE001 - transport failures are retryable tool failures
            return _lost(tool, f"MCP call failed ({type(exc).__name__})")
        if result.is_error or result.structured_content is None:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            if text == f"Error executing tool {tool}":  # how the SDK reports a crash, as opposed to bad arguments
                return _lost(tool, "the tool crashed in the MCP server")
            return ToolEnvelope(ok=False, error=ToolFailure(code=ErrorCode.INVALID_ARGUMENT, message=text[:500]))
        try:
            return ToolEnvelope[Any].model_validate(result.structured_content)
        except ValidationError:
            return _lost(tool, "the MCP server sent a malformed answer")

    def close(self) -> None:
        with self._lifecycle:
            self._closed = True
            self._session.close()


def _unavailable(message: str, code: ErrorCode = ErrorCode.UNAVAILABLE) -> ToolEnvelope[Any]:
    return ToolEnvelope(ok=False, error=ToolFailure(code=code, message=message, retryable=True))


def _lost(tool: str, message: str) -> ToolEnvelope[Any]:
    """The request left but no answer came. A write may have committed: retrying is safe, because the
    idempotency key returns the original result, but giving up requires reconciliation.
    """
    spec = REGISTRY.get(tool)
    return _unavailable(message, ErrorCode.OUTCOME_UNKNOWN if spec and spec.is_write else ErrorCode.UNAVAILABLE)

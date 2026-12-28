"""OpenTelemetry setup, with Langfuse as an optional OTLP destination.

Spans carry identifiers, model names, token counts and outcomes. They never carry prompts, tool
arguments or results, so turning tracing on does not copy ERP data to a tracing backend.
"""

from __future__ import annotations

import base64
import os
import sys

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

from .config import Settings


def langfuse_exporter() -> OTLPSpanExporter | None:
    public, secret = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        return None
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    return OTLPSpanExporter(
        endpoint=f"{host}/api/public/otel/v1/traces", headers={"Authorization": f"Basic {token}"}
    )


def span_processors(settings: Settings) -> list[SpanProcessor]:
    processors: list[SpanProcessor] = []
    if settings.trace_exporter == "console":
        # stderr: stdout belongs to the protocol when running as an MCP stdio server.
        processors.append(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    elif settings.trace_exporter == "otlp":
        processors.append(BatchSpanProcessor(OTLPSpanExporter()))
    if exporter := langfuse_exporter():
        processors.append(BatchSpanProcessor(exporter))
    return processors


def configure_telemetry(settings: Settings, *, service_name: str = "opsagent-api") -> None:
    """Install a tracer provider if any exporter is enabled; otherwise spans stay no-ops."""
    processors = span_processors(settings)
    if not processors or isinstance(trace.get_tracer_provider(), TracerProvider):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    for processor in processors:
        provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)

import base64
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from conftest import PO_REQUEST, REQUESTER, decide
from opsagent.config import Settings
from opsagent.telemetry import langfuse_exporter, span_processors


@pytest.fixture(scope="module")
def exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


def test_spans_for_nodes_tools_and_models(exporter, service):
    exporter.clear()
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    decide(service, run.approval_id)
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {
        "agent.run", "node.triage", "node.planner", "node.propose", "node.executor", "node.verifier",
        "node.responder", "llm.plan", "tool.create_purchase_order_draft",
    } <= set(spans)
    assert spans["llm.plan"].attributes["gen_ai.request.model"] == "claude-opus-5-6"
    tool = spans["tool.create_purchase_order_draft"]
    assert tool.parent.span_id == spans["node.executor"].context.span_id
    # Telemetry must not copy business data.
    exported = " ".join(str(dict(s.attributes)) for s in exporter.get_finished_spans())
    assert "SKU-100" not in exported and PO_REQUEST not in exported


def test_langfuse_export_is_enabled_by_environment(monkeypatch):
    """Export a real span to a local HTTP server and look at what arrives."""
    assert langfuse_exporter() is None
    assert span_processors(Settings()) == []

    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers["Authorization"]))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_HOST", f"http://127.0.0.1:{server.server_port}/")
    [processor] = span_processors(Settings())
    provider = TracerProvider()
    provider.add_span_processor(processor)
    provider.get_tracer("test").start_span("probe").end()
    provider.shutdown()
    server.shutdown()
    server.server_close()
    assert received == [("/api/public/otel/v1/traces", "Basic " + base64.b64encode(b"pk:sk").decode())]

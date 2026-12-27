"""OpenTelemetry with the common names for AI. With OTEL_EXPORTER_OTLP_ENDPOINT the steps go to Jaeger, Langfuse or another tool.

No text of a customer is saved here, only names, numbers and times.
"""
import os
from contextlib import contextmanager

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

NAMES = {"operation": "gen_ai.operation.name", "model": "gen_ai.request.model", "tool": "gen_ai.tool.name", "tokens_in": "gen_ai.usage.input_tokens", "tokens_out": "gen_ai.usage.output_tokens", "refused": "shop.refused"}
memory, provider = InMemorySpanExporter(), TracerProvider(resource=Resource.create({"service.name": "service-agent"}))
provider.add_span_processor(SimpleSpanProcessor(memory))
if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
tracer = provider.get_tracer("service-agent")


@contextmanager
def span(name, **values):
    with tracer.start_as_current_span(name) as current:
        def note(**more):
            for key, value in more.items():
                current.set_attribute(NAMES[key], value)
        note(**values)
        yield note


def spans():
    return [{"name": s.name, **s.attributes} for s in memory.get_finished_spans()]

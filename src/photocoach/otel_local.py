"""Loopback-only OpenTelemetry / Arize Phoenix trace export for local PhotoCoach development."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from .telemetry import TraceStore, export_otel_spans

DEFAULT_PHOENIX_OTLP_ENDPOINT = "http://127.0.0.1:6006/v1/traces"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_otel_endpoint(endpoint: str) -> bool:
    """Allow only credential-free loopback HTTP(S) OTLP endpoints."""
    if not isinstance(endpoint, str) or not endpoint or len(endpoint) > 512:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in endpoint):
        return False
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return True


def configure_local_otel_exporter(
    endpoint: str = DEFAULT_PHOENIX_OTLP_ENDPOINT,
    *,
    service_name: str = "photocoach",
    console: bool = False,
) -> dict[str, Any]:
    """Configure a local-only OpenTelemetry TracerProvider (Arize Phoenix OTLP HTTP or console)."""
    if not console and not is_loopback_otel_endpoint(endpoint):
        raise ValueError(
            "Only loopback HTTP(S) OTLP endpoints (127.0.0.1, localhost, ::1) are allowed for local trace export."
        )
    try:
        from opentelemetry import trace as otel_trace  # type: ignore[import-not-found]
        from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import (  # type: ignore[import-not-found]
            ConsoleSpanExporter,
            SimpleSpanProcessor,
        )
    except ImportError:
        return {
            "configured": False,
            "mode": "missing_dependency",
            "endpoint": endpoint if not console else "console",
            "install_hint": "pip install .[otel] opentelemetry-exporter-otlp-proto-http",
        }
    if console:
        exporter: Any = ConsoleSpanExporter()
        mode = "console"
        target = "console"
    else:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
                OTLPSpanExporter,
            )
        except ImportError:
            return {
                "configured": False,
                "mode": "missing_dependency",
                "endpoint": endpoint,
                "install_hint": "pip install .[otel] opentelemetry-exporter-otlp-proto-http",
            }
        exporter = OTLPSpanExporter(endpoint=endpoint)
        mode = "otlp_http"
        target = endpoint
    provider = TracerProvider(resource=Resource.create({"service.name": str(service_name or "photocoach")[:64]}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)
    return {"configured": True, "mode": mode, "endpoint": target}


def export_run_record_to_otel(
    record: dict[str, Any],
    *,
    forbidden_literals: tuple[str, ...] = (),
) -> bool:
    """Replay one sanitized TraceStore run record into OpenTelemetry spans."""
    if not isinstance(record, dict):
        return False
    raw_spans = record.get("spans") or ()
    spans: list[SimpleNamespace] = []
    if isinstance(raw_spans, (list, tuple)):
        for item in raw_spans:
            if not isinstance(item, dict):
                continue
            spans.append(SimpleNamespace(
                node=str(item.get("node") or ""),
                name=str(item.get("name") or ""),
                status=str(item.get("status") or ""),
                duration_ms=item.get("duration_ms", 0.0),
                input_tokens=item.get("input_tokens"),
                output_tokens=item.get("output_tokens"),
                detail=item.get("detail") if isinstance(item.get("detail"), dict) else {},
            ))
    root_attrs: dict[str, Any] = {}
    for key in (
        "protocol", "model", "decision", "turns_used", "tool_calls",
        "total_input_tokens", "total_output_tokens",
    ):
        if key in record and record[key] is not None:
            root_attrs[key] = record[key]
    return export_otel_spans(
        str(record.get("run_id") or "replay"),
        tuple(spans),
        root_attrs,
        forbidden_literals=forbidden_literals,
    )


def export_trace_store_to_otel(
    path: Path | None = None,
    *,
    limit: int = 10,
    forbidden_literals: tuple[str, ...] = (),
) -> dict[str, int]:
    """Load recent sanitized runs from TraceStore and export them via OpenTelemetry."""
    safe_limit = max(1, min(100, int(limit)))
    runs = TraceStore(path).load_recent(limit=safe_limit)
    exported = 0
    for rec in runs:
        if export_run_record_to_otel(rec, forbidden_literals=forbidden_literals):
            exported += 1
    return {"loaded": len(runs), "exported": exported}

"""Replay local sanitized TraceStore runs to Arize Phoenix / OTLP loopback or console."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from photocoach.otel_local import (
    DEFAULT_PHOENIX_OTLP_ENDPOINT,
    configure_local_otel_exporter,
    export_trace_store_to_otel,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir",
        "--trace-file",
        dest="trace_dir",
        type=Path,
        default=None,
        help="Directory containing sanitized TraceStore trace-*.json files (defaults to PhotoCoach app data traces directory).",
    )
    parser.add_argument("--limit", type=int, default=10, help="Maximum recent runs to export (1..100).")
    parser.add_argument(
        "--endpoint",
        type=str,
        default=DEFAULT_PHOENIX_OTLP_ENDPOINT,
        help="Loopback OTLP HTTP traces endpoint (default: http://127.0.0.1:6006/v1/traces).",
    )
    parser.add_argument("--console", action="store_true", help="Print OTel spans to stdout instead of OTLP HTTP.")
    parser.add_argument("--service-name", type=str, default="photocoach", help="OpenTelemetry service.name.")
    args = parser.parse_args(argv)

    if args.trace_dir is not None and args.trace_dir.is_file():
        print(
            json.dumps(
                {"error": "TraceStore expects a directory containing trace-*.json files, not a single file."},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    try:
        setup = configure_local_otel_exporter(
            endpoint=args.endpoint,
            service_name=args.service_name,
            console=args.console,
        )
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

    if not setup.get("configured"):
        print(json.dumps(setup, indent=2, ensure_ascii=False))
        return 1

    counts = export_trace_store_to_otel(args.trace_dir, limit=args.limit)
    print(json.dumps({**setup, **counts}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

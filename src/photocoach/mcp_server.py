"""Read-only Model Context Protocol (MCP) server exposing PhotoCoach's validated tools."""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, TextIO

import numpy as np
from PIL import Image

from . import __version__
from .agent_memory import PlaybookRAG, _strict_json_load
from .agent_tools import (ToolCall, ToolContext, ToolRegistry, ToolSpec,
                          build_default_tool_registry, validate_tool_arguments)
from .coach import CoachRequest, build_request, selected_region_context
from .coach_agent import evidence_context
from .imaging import RawOptions
from .presets import EditPreset, builtin_presets, validate_presets
from .snapshots import EditSnapshot, validate_snapshots
from .state import EditState, EditValues, StateStore


MAX_RPC_LINE_BYTES = 1024 * 1024
MAX_RPC_ID_CHARS = 256
DEFAULT_MAX_TRIALS = 10
_UNSET = object()

_FORBIDDEN_MCP_KEYS = frozenset({
    "photo_id",
    "session_id",
    "request_id",
    "source_path",
    "source_file",
    "file_path",
    "raw_path",
    "path",
    "api_key",
    "apikey",
    "authorization",
    "x-goog-api-key",
    "token",
    "access_token",
    "auth_token",
    "secret",
    "secret_key",
    "credential",
    "password",
})
_SECRET_KV_PATTERN = re.compile(
    r"(?i)(\b(?:api_key|apikey|access_token|auth_token|token|secret|password|x-goog-api-key)\s*[:=]\s*|(?<=[?&])key=)[^\s\"'&,;)}\]]+"
)
_PATH_AND_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|\\\\[^\s\\/:\"'<>|]+[\\/])(?:[^\r\n\\/:\"'<>|]+[\\/])*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])~/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}(?=$|[\s\"'<>])"),
    re.compile(r"(?i)(?:^|(?<=[\s\"'(\[:=/\\]))[^\s/\\:\"'<>|]+\.(?:arw|nef|dng|cr2|cr3|raf|orf|rw2|photocoach)(?=$|[\s\"')\],;:])"),
    re.compile(r"(?i)\b[0-9a-f]{32,}\b"),
)


def _png_base64(pixels: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _default_synthetic_context() -> tuple[EditState, CoachRequest]:
    store = StateStore()
    state = store.activate(Path("photocoach-session.ARW"), "photocoach-mcp-session")
    preview = np.full((64, 96, 3), 96, dtype=np.uint8)
    request = build_request(state, state, [], preview, preview, source_size=(96, 64))
    return state, request


def _has_disallowed_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _is_valid_rpc_id(req_id: Any) -> bool:
    if isinstance(req_id, bool):
        return False
    if type(req_id) is int:
        return True
    if isinstance(req_id, str):
        return 1 <= len(req_id) <= MAX_RPC_ID_CHARS and not _has_disallowed_chars(req_id)
    return False


def _is_valid_method(method: Any) -> bool:
    return (
        isinstance(method, str)
        and 1 <= len(method.strip()) <= 128
        and method == method.strip()
        and not _has_disallowed_chars(method)
    )


def _validate_session_binding(state: Any, request: Any) -> None:
    if not isinstance(state, EditState):
        raise ValueError("MCP session requires a valid EditState.")
    if not isinstance(request, CoachRequest):
        raise ValueError("MCP session requires a valid CoachRequest.")
    if (state.photo_id, state.session_id, state.revision) != (
        request.photo_id,
        request.session_id,
        request.state_version,
    ):
        raise ValueError("MCP EditState and CoachRequest session binding mismatch.")
    if state.values.to_dict() != EditValues.from_dict(request.parameters).to_dict():
        raise ValueError("MCP EditState and CoachRequest parameters mismatch.")


def _sanitize_mcp_value(
    value: Any,
    *,
    forbidden_literals: tuple[str, ...] = (),
    depth: int = 0,
) -> Any:
    if depth > 24:
        return "[truncated]"
    if value is None or isinstance(value, (bool, np.bool_)):
        return None if value is None else bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if type(value) is int:
        return value
    if isinstance(value, (float, np.floating)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, Path):
        return "[redacted]"
    if isinstance(value, str):
        cleaned = re.sub(r"[\ud800-\udfff]", "\ufffd", value)
        for lit in forbidden_literals:
            if lit:
                cleaned = re.sub(re.escape(lit), "[redacted]", cleaned, flags=re.IGNORECASE)
        cleaned = _SECRET_KV_PATTERN.sub(lambda m: m.group(1) + "[redacted]", cleaned)
        for pattern in _PATH_AND_SECRET_PATTERNS:
            cleaned = pattern.sub("[redacted]", cleaned)
        return cleaned
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key_str = str(raw_key)
            if key_str.strip().lower() in _FORBIDDEN_MCP_KEYS:
                continue
            clean_key = _sanitize_mcp_value(key_str, forbidden_literals=forbidden_literals, depth=depth + 1)
            sanitized[str(clean_key)] = _sanitize_mcp_value(
                raw_val, forbidden_literals=forbidden_literals, depth=depth + 1
            )
        return sanitized
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_mcp_value(item, forbidden_literals=forbidden_literals, depth=depth + 1)
            for item in value
        ]
    return _sanitize_mcp_value(str(value), forbidden_literals=forbidden_literals, depth=depth + 1)


class PhotoCoachMCPServer:
    """Stdlib JSON-RPC 2.0 MCP server sharing ToolRegistry with AgentRuntime."""

    PROTOCOL_VERSION = "2025-06-18"

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        playbook: PlaybookRAG | None = None,
        state: EditState | None = None,
        request: CoachRequest | None = None,
        engine: Any | None = None,
        max_trials: int = DEFAULT_MAX_TRIALS,
        user_presets: tuple[EditPreset, ...] | list[EditPreset] = (),
        snapshots: tuple[EditSnapshot, ...] | list[EditSnapshot] = (),
    ) -> None:
        if type(max_trials) is not int or not 0 <= max_trials <= 50:
            raise ValueError("max_trials must be an integer between 0 and 50.")
        self.registry = registry if registry is not None else build_default_tool_registry()
        self.playbook = playbook if playbook is not None else PlaybookRAG()
        if state is None and request is None:
            state, request = _default_synthetic_context()
        elif state is None or request is None:
            raise ValueError("Both state and request must be supplied together.")
        else:
            _validate_session_binding(state, request)
        self.user_presets = validate_presets(tuple(user_presets or ()))
        self.snapshots = validate_snapshots(tuple(snapshots or ()))
        self.state = state
        self.request = request
        self.engine = engine
        self.max_trials = max_trials
        self._lock = threading.RLock()
        self._session_binding: tuple[str, str, int] | None = None
        self._session_engine: Any | None = None
        self._session_ctx: ToolContext | None = None

        self._evidence_spec = ToolSpec(
            name="inspect_photo_evidence",
            description="Return 3x3 linear luminance measurements and active editing parameters (read-only).",
            parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            read_only=True,
        )
        self._get_context()

    def bind_session(
        self,
        state: EditState,
        request: CoachRequest,
        *,
        engine: Any = _UNSET,
        user_presets: Any = _UNSET,
        snapshots: Any = _UNSET,
    ) -> None:
        """Atomically rebind the MCP server to a fresh EditState/CoachRequest and reset session state."""
        _validate_session_binding(state, request)
        next_presets = validate_presets(tuple(user_presets or ())) if user_presets is not _UNSET else _UNSET
        next_snapshots = validate_snapshots(tuple(snapshots or ())) if snapshots is not _UNSET else _UNSET
        with self._lock:
            self.state = state
            self.request = request
            if engine is not _UNSET:
                self.engine = engine
            if next_presets is not _UNSET:
                self.user_presets = next_presets
            if next_snapshots is not _UNSET:
                self.snapshots = next_snapshots
            self._session_ctx = None
            self._session_binding = None
            self._session_engine = None
            self._get_context()

    @property
    def session_status(self) -> dict[str, Any]:
        with self._lock:
            ctx = self._get_context()
            return {
                "state_version": int(ctx.state.revision) if ctx.state is not None else int(self.state.revision),
                "inspected_100pct": bool(ctx.inspected_100pct),
                "inspected_corner_100pct": bool(ctx.inspected_corner_100pct),
                "trial_count": int(ctx.trial_count),
                "max_trials": int(ctx.max_trials),
                "has_best_trial": ctx.best_trial is not None,
            }

    def _forbidden_literals(self, state: EditState | None = None, request: CoachRequest | None = None) -> tuple[str, ...]:
        st = self.state if state is None else state
        req = self.request if request is None else request
        literals: set[str] = set()
        src = getattr(st, "source_path", None)
        if isinstance(src, Path):
            for candidate in (src, src.parent if len(src.parent.parts) > 1 else None):
                if candidate is None:
                    continue
                raw_str = str(candidate)
                posix_str = candidate.as_posix()
                if len(raw_str) >= 4 and (
                    candidate.is_absolute()
                    or "/" in posix_str
                    or "\\" in raw_str
                    or ":" in raw_str
                    or candidate.suffix.lower() in (".arw", ".nef", ".photocoach")
                ):
                    literals.add(raw_str)
                    literals.add(posix_str)
            if len(src.name) >= 4 and src.suffix:
                literals.add(src.name)
            try:
                resolved = src.resolve(strict=False)
                literals.add(str(resolved))
                literals.add(resolved.as_posix())
                if len(resolved.parent.parts) > 1 and len(str(resolved.parent)) >= 4:
                    literals.add(str(resolved.parent))
                    literals.add(resolved.parent.as_posix())
            except (OSError, RuntimeError):
                pass
        for ident in (
            getattr(st, "photo_id", ""),
            getattr(st, "session_id", ""),
            getattr(req, "request_id", ""),
        ):
            if isinstance(ident, str) and (len(ident) >= 8 or ("-" in ident and len(ident) >= 6)):
                literals.add(ident)
        return tuple(sorted(literals, key=len, reverse=True))

    def _sanitize_payload(self, value: Any, *, state: EditState | None = None, request: CoachRequest | None = None) -> Any:
        return _sanitize_mcp_value(value, forbidden_literals=self._forbidden_literals(state, request))

    def tools(self) -> tuple[ToolSpec, ...]:
        return (self._evidence_spec, *self.registry.specs())

    def tool_manifests(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.parameters,
                "annotations": {"readOnlyHint": True, "destructiveHint": False},
            }
            for spec in self.tools()
        ]

    def _make_context(self) -> ToolContext:
        engine = self.engine
        state = self.state
        request = self.request
        can_trial = callable(getattr(engine, "render_trial_values", None))
        can_crop = callable(getattr(engine, "inspect_region_100pct", None))
        can_cfa = callable(getattr(engine, "inspect_raw_headroom", None))
        return ToolContext(
            request=request,
            state=state,
            render_trial=(
                (lambda values: engine.render_trial_values(state, values, source_size=request.source_size))
                if can_trial
                else None
            ),
            render_crop_100pct=(
                (lambda x, y, s, apply_current_edits=True:
                 engine.inspect_region_100pct(state, x, y, s, apply_current_edits=apply_current_edits))
                if can_crop
                else None
            ),
            inspect_cfa=(
                (lambda x, y, p: engine.inspect_raw_headroom(state, x, y, p))
                if can_cfa
                else None
            ),
            playbook=self.playbook,
            user_presets=self.user_presets,
            snapshots=self.snapshots,
            max_trials=self.max_trials,
        )

    def _get_context(self) -> ToolContext:
        with self._lock:
            _validate_session_binding(self.state, self.request)
            binding = (self.state.photo_id, self.state.session_id, self.state.revision)
            if (
                self._session_ctx is None
                or self._session_binding != binding
                or self._session_ctx.state is not self.state
                or self._session_ctx.request is not self.request
                or self._session_ctx.user_presets != self.user_presets
                or self._session_ctx.snapshots != self.snapshots
                or self._session_engine is not self.engine
            ):
                self._session_ctx = self._make_context()
                self._session_binding = binding
                self._session_engine = self.engine
            return self._session_ctx

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        method = message.get("method")
        has_id = "id" in message
        raw_id = message.get("id")
        if not _is_valid_method(method):
            err_id = raw_id if (has_id and _is_valid_rpc_id(raw_id)) else None
            return {"jsonrpc": "2.0", "id": err_id, "error": {"code": -32600, "message": "Invalid Request"}}
        if not has_id:
            return None
        if not _is_valid_rpc_id(raw_id):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        req_id = raw_id
        params = message["params"] if "params" in message else {}
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object."},
            }
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "photocoach-mcp", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tool_manifests()}}
        if method == "tools/call":
            extra_params = set(params.keys()) - {"name", "arguments", "_meta"}
            if extra_params:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tools/call received unsupported parameter fields."},
                }
            name = params.get("name")
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 128
                or _has_disallowed_chars(name)
            ):
                return {"jsonrpc": "2.0", "id": req_id,
                        "error": {"code": -32602, "message": "tools/call requires string tool name."}}
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return {"jsonrpc": "2.0", "id": req_id,
                        "error": {"code": -32602, "message": "Tool arguments must be an object."}}
            # Tools share inspection flags, the trial budget and the preview engine.
            # Keep the binding stable from validation through the session update.
            with self._lock:
                return self._call_tool_locked(req_id, name, arguments)
        safe_method = re.sub(r"[\x00-\x1f\x7f\ud800-\udfff]+", " ", method)[:64]
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {safe_method}"}}

    def _call_tool_locked(self, req_id: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            ctx = self._get_context()
        except ValueError:
            err_payload = self._sanitize_payload({"error": "Session state binding mismatch."})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False, allow_nan=False)}],
                    "isError": True,
                },
            }
        ctx_state = ctx.state
        ctx_request = ctx.request
        assert ctx_state is not None
        if name == self._evidence_spec.name:
            try:
                validate_tool_arguments(self._evidence_spec, arguments)
                payload = evidence_context(ctx_request, include_before=False)
                payload["state_version"] = int(ctx_state.revision)
                payload["pipeline_version"] = str(ctx_request.pipeline_version)
                if ctx_request.source_size is not None:
                    payload["source_size"] = [int(ctx_request.source_size[0]), int(ctx_request.source_size[1])]
                payload["parameters"] = EditValues.from_dict(ctx_request.parameters).to_dict()
                if getattr(ctx_request, "roi", None) is not None:
                    payload["selected_region"] = selected_region_context(ctx_request.roi)
                payload["session"] = {
                    "inspected_100pct": bool(ctx.inspected_100pct),
                    "inspected_corner_100pct": bool(ctx.inspected_corner_100pct),
                    "trial_count": int(ctx.trial_count),
                    "max_trials": int(ctx.max_trials),
                }
                payload["inventory"] = {
                    "builtin_presets_count": len(builtin_presets()),
                    "user_presets_count": len(ctx.user_presets),
                    "snapshots_count": len(ctx.snapshots),
                    "compare_snapshot_active": bool(
                        ctx_state.compare_snapshot_id
                        and any(s.id == ctx_state.compare_snapshot_id for s in ctx.snapshots)
                    ),
                }
                sanitized_payload = self._sanitize_payload(payload, state=ctx_state, request=ctx_request)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(sanitized_payload, ensure_ascii=False, allow_nan=False)}],
                        "isError": False,
                    },
                }
            except ValueError as exc:
                err_payload = self._sanitize_payload({"error": str(exc)}, state=ctx_state, request=ctx_request)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False, allow_nan=False)}],
                        "isError": True,
                    },
                }
        result = self.registry.execute(ToolCall(str(req_id), name, arguments), ctx)
        sanitized_payload = self._sanitize_payload(result.payload, state=ctx_state, request=ctx_request)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(sanitized_payload, ensure_ascii=False, allow_nan=False)}
        ]
        for img in result.images:
            content.append({
                "type": "image",
                "data": _png_base64(img.pixels),
                "mimeType": "image/png",
            })
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": content, "isError": not result.ok},
        }

    def serve_stdio(self, instream: TextIO = sys.stdin, outstream: TextIO = sys.stdout) -> None:
        while True:
            line = instream.readline(MAX_RPC_LINE_BYTES + 2)
            if not line:
                break
            too_long = False
            if not line.endswith("\n") and len(line) >= MAX_RPC_LINE_BYTES + 2:
                too_long = True
                while True:
                    rest = instream.readline(MAX_RPC_LINE_BYTES + 2)
                    if not rest or rest.endswith("\n"):
                        break
            elif len(line.rstrip("\r\n").encode("utf-8", "replace")) > MAX_RPC_LINE_BYTES:
                too_long = True
            if too_long:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Line too long"}}
                outstream.write(json.dumps(err) + "\n")
                outstream.flush()
                continue
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = _strict_json_load(stripped)
            except (ValueError, RecursionError):
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                outstream.write(json.dumps(err) + "\n")
                outstream.flush()
                continue
            reply = self.handle_request(msg)
            if reply is not None:
                encoded = json.dumps(reply, ensure_ascii=False, allow_nan=False)
                outstream.write(encoded.encode("utf-8", "replace").decode("utf-8") + "\n")
                outstream.flush()


def create_mcp_sdk_server(photo_server: PhotoCoachMCPServer | None = None):
    """Optional bridge into the official `mcp` Python SDK when `[mcp]` extra is installed."""
    import mcp.types as mcp_types  # type: ignore[import-not-found]
    from mcp.server.lowlevel import Server  # type: ignore[import-not-found]

    backend = photo_server if photo_server is not None else PhotoCoachMCPServer()
    server = Server("photocoach-mcp")

    @server.list_tools()
    async def _list_tools():
        tools = []
        annotations_cls = getattr(mcp_types, "ToolAnnotations", None)
        for t in backend.tool_manifests():
            kwargs: dict[str, Any] = {
                "name": t["name"],
                "description": t["description"],
                "inputSchema": t["inputSchema"],
            }
            if callable(annotations_cls) and isinstance(t.get("annotations"), dict):
                kwargs["annotations"] = annotations_cls(**t["annotations"])
            tools.append(mcp_types.Tool(**kwargs))
        return tools

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any] | None = None):
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object.")
        reply = backend.handle_request({
            "jsonrpc": "2.0", "id": "sdk", "method": "tools/call",
            "params": {"name": name, "arguments": {} if arguments is None else arguments},
        })
        if reply and "error" in reply:
            raise ValueError(reply["error"].get("message", "Invalid MCP tool call."))
        result = (reply or {}).get("result", {})
        if result.get("isError"):
            msg = next((b["text"] for b in result.get("content", []) if b.get("type") == "text"), "MCP tool failed.")
            raise ValueError(msg)
        items = []
        for block in result.get("content", []):
            if block["type"] == "text":
                items.append(mcp_types.TextContent(type="text", text=block["text"]))
            elif block["type"] == "image":
                items.append(mcp_types.ImageContent(type="image", data=block["data"], mimeType=block["mimeType"]))
        return items

    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PhotoCoach read-only MCP tool server")
    parser.add_argument("--photo", type=Path, default=None, help="Optional read-only RAW photo path")
    parser.add_argument("--self-check", action="store_true", help="Print MCP tool manifest JSON and exit")
    args = parser.parse_args(argv)

    engine = None
    state = None
    request = None
    if args.photo is not None:
        from .app import PreviewEngine
        from .preview import oriented_size
        engine = PreviewEngine()
        photo, small = engine.photo(args.photo, RawOptions())
        store = StateStore()
        state = store.activate(photo.source_path, photo.metadata["sha256"], base_rendering="natural_v1")
        preview = engine._render_small(photo, small, state.values, 768)
        if "visible_size" in photo.metadata:
            source_size = oriented_size(photo.metadata)
        elif "output_size" in photo.metadata:
            source_size = tuple(photo.metadata["output_size"])
        else:
            source_size = (int(photo.linear_rgb.shape[1]), int(photo.linear_rgb.shape[0]))
        request = build_request(state, state, [], preview, preview, source_size=source_size)

    server = PhotoCoachMCPServer(state=state, request=request, engine=engine)
    if args.self_check:
        print(json.dumps({
            "server": "photocoach-mcp",
            "version": __version__,
            "protocol": server.PROTOCOL_VERSION,
            "tools": [t["name"] for t in server.tool_manifests()],
        }, indent=2))
        return 0
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

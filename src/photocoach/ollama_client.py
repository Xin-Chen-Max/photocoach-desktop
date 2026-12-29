"""Bounded, cancellable native Ollama requests to a loopback instance (127.0.0.1)."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import math
import re
import socket
import struct
import threading
import time
from typing import Any
from urllib.parse import urlsplit

DEFAULT_PORT = 11435
EXISTING_DEFAULT_PORT = 11434
ENDPOINT = f"http://127.0.0.1:{DEFAULT_PORT}/api/chat"
MODEL = "qwen3.6:27b"
MODEL_BYTES = 19_000_000_000  # Advisory registry size, not an exact pull manifest.
DEFAULT_NUM_CTX = 16384
MAX_NUM_CTX = 65536
_NUM_CTX_STEPS = (16384, 24576, 32768, 49152, 65536)
OLLAMA_BASE_IMAGE_TOKENS = 2200
OLLAMA_MAX_IMAGE_TOKENS = 4096
_OLLAMA_OVERHEAD_TOKENS = 1024
_CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
_LOCK = threading.Lock()
MAX_JSON = 2 * 1024 * 1024

_MODEL_TAG_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._/-]{0,120}(?::[A-Za-z0-9._-]{1,64})?\Z")


@dataclass(frozen=True)
class CuratedLocalModel:
    """Verified multimodal Ollama model recommendation with hardware & version metadata."""

    id: str
    title_en: str
    title_zh: str
    tier: str
    approx_download_bytes: int
    kv_vision_headroom_bytes: int
    recommended_vram_gb: int
    min_ram_gb: int
    default_num_ctx: int = DEFAULT_NUM_CTX
    supports_agent_tools: bool = False
    has_thinking: bool = False
    min_ollama_version: str = "0.32.0"
    use_case_en: str = ""
    use_case_zh: str = ""


LOCAL_MODEL_CATALOG: tuple[CuratedLocalModel, ...] = (
    CuratedLocalModel(
        id="qwen3.5:4b",
        title_en="Qwen3.5 4B",
        title_zh="Qwen3.5 4B（超轻量）",
        tier="ultra_compact",
        approx_download_bytes=3_600_000_000,
        kv_vision_headroom_bytes=2_500_000_000,
        recommended_vram_gb=6,
        min_ram_gb=8,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=False,
        has_thinking=True,
        min_ollama_version="0.32.12",
        use_case_en="Fast single-turn exposure, histogram & crop Q&A on entry laptops / 6 GB GPUs.",
        use_case_zh="轻量单轮曝光、直方图与构图问答（适合入门笔记本 / 6 GB 显存）。",
    ),
    CuratedLocalModel(
        id="qwen3-vl:8b",
        title_en="Qwen3-VL 8B",
        title_zh="Qwen3-VL 8B（视觉紧凑）",
        tier="compact",
        approx_download_bytes=6_200_000_000,
        kv_vision_headroom_bytes=2_500_000_000,
        recommended_vram_gb=8,
        min_ram_gb=16,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=False,
        has_thinking=False,
        min_ollama_version="0.32.0",
        use_case_en="Single-turn regional observation & tonal/color review on 8 GB GPUs.",
        use_case_zh="单轮画面区域观察与影调色彩诊断（适合主流 8 GB 显存）。",
    ),
    CuratedLocalModel(
        id="qwen3.5:9b",
        title_en="Qwen3.5 9B",
        title_zh="Qwen3.5 9B（紧凑全能）",
        tier="compact",
        approx_download_bytes=6_800_000_000,
        kv_vision_headroom_bytes=2_500_000_000,
        recommended_vram_gb=10,
        min_ram_gb=16,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=True,
        has_thinking=True,
        min_ollama_version="0.32.12",
        use_case_en="Compact multimodal coach with multi-step tool support (10 GB VRAM / 16 GB RAM).",
        use_case_zh="支持多步诊断工具的紧凑多模态教练（建议 10 GB 显存 / 16 GB 内存）。",
    ),
    CuratedLocalModel(
        id="gemma4:12b",
        title_en="Gemma 4 12B",
        title_zh="Gemma 4 12B（均衡）",
        tier="balanced",
        approx_download_bytes=8_200_000_000,
        kv_vision_headroom_bytes=2_700_000_000,
        recommended_vram_gb=12,
        min_ram_gb=24,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=True,
        has_thinking=True,
        min_ollama_version="0.36.0",
        use_case_en="Balanced 3x3 regional diagnosis, 3-way Color Grading & HSL Color Mixer (12 GB VRAM).",
        use_case_zh="均衡九宫格区域诊断、三向色彩分级与 HSL 混色指导（建议 12 GB 显存）。",
    ),
    CuratedLocalModel(
        id="gemma4:26b",
        title_en="Gemma 4 26B MoE",
        title_zh="Gemma 4 26B MoE（发烧级）",
        tier="enthusiast",
        approx_download_bytes=17_000_000_000,
        kv_vision_headroom_bytes=3_000_000_000,
        recommended_vram_gb=20,
        min_ram_gb=32,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=True,
        has_thinking=True,
        min_ollama_version="0.36.0",
        use_case_en="High-capacity MoE visual reasoning & local lighting/mask diagnosis (20 GB VRAM).",
        use_case_zh="高容量 MoE 视觉推理与局部光效蒙版诊断（建议 20 GB 显存）。",
    ),
    CuratedLocalModel(
        id="qwen3.6:27b",
        title_en="Qwen3.6 27B",
        title_zh="Qwen3.6 27B（旗舰工作站）",
        tier="workstation",
        approx_download_bytes=MODEL_BYTES,
        kv_vision_headroom_bytes=3_000_000_000,
        recommended_vram_gb=24,
        min_ram_gb=48,
        default_num_ctx=DEFAULT_NUM_CTX,
        supports_agent_tools=True,
        has_thinking=True,
        min_ollama_version="0.40.0",
        use_case_en="Flagship reference coach for full Agent v2 multi-turn tool calling & trial checks (24+ GB VRAM).",
        use_case_zh="完整支持智能体 v2 多轮工具调用与试调核验的旗舰教练（建议 24+ GB 显存）。",
    ),
)

CATALOG_BY_ID: dict[str, CuratedLocalModel] = {item.id: item for item in LOCAL_MODEL_CATALOG}

# Observed capabilities from POST /api/show or restored LocalConfig.verified_models.
_OBSERVED_CAPABILITIES: dict[tuple[int, str], frozenset[str]] = {}


def get_curated_model(model: str) -> CuratedLocalModel | None:
    return CATALOG_BY_ID.get(str(model or "").strip())


def model_download_bytes(model: str) -> int:
    curated = get_curated_model(model)
    return curated.approx_download_bytes if curated is not None else MODEL_BYTES


def valid_loopback_port(port: Any) -> bool:
    return type(port) is int and 1024 <= port <= 65535


def endpoint_for_port(port: int = DEFAULT_PORT) -> str:
    if not valid_loopback_port(port):
        raise ValueError("Invalid local Ollama port.")
    return f"http://127.0.0.1:{port}/api/chat"


def parse_ollama_endpoint_port(address: str) -> int | None:
    """Validate a loopback-only Ollama /api/chat endpoint and return its port."""
    if not isinstance(address, str) or any(c.isspace() or ord(c) < 32 for c in address):
        return None
    try:
        parsed = urlsplit(address)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path != "/api/chat"
        or not valid_loopback_port(port)
    ):
        return None
    return int(port)


def is_cloud_proxied_model(model: Any, metadata: dict[str, Any] | None = None) -> bool:
    """Return True if a model tag or manifest indicates a cloud-proxied / remote model."""
    if not isinstance(model, str):
        return True
    lower = model.strip().lower()
    if (
        lower.endswith(":cloud")
        or "-cloud:" in lower
        or lower.endswith("-cloud")
        or "@cloud" in lower
        or "cloud/" in lower
    ):
        return True
    if isinstance(metadata, dict):
        if metadata.get("remote_host") or metadata.get("remote_model"):
            return True
    return False


def valid_local_model_tag(model: Any) -> bool:
    if not isinstance(model, str):
        return False
    cleaned = model.strip()
    if not cleaned or len(cleaned) > 160 or _MODEL_TAG_RE.fullmatch(cleaned) is None:
        return False
    return not is_cloud_proxied_model(cleaned)


def register_model_capabilities(
    model: str,
    *,
    has_vision: bool = True,
    supports_tools: bool = False,
    has_thinking: bool = False,
    port: int | None = None,
) -> None:
    """Cache verified model capabilities so payload construction and tool clamping stay accurate."""
    if not valid_local_model_tag(model):
        return
    caps = {"completion"}
    if has_vision:
        caps.add("vision")
    if supports_tools:
        caps.add("tools")
    if has_thinking:
        caps.add("thinking")
    frozen = frozenset(caps)
    _OBSERVED_CAPABILITIES[(-1, model)] = frozen
    if valid_loopback_port(port):
        _OBSERVED_CAPABILITIES[(int(port), model)] = frozen


def clear_observed_capabilities(port: int | None = None) -> None:
    if port is None:
        _OBSERVED_CAPABILITIES.clear()
        return
    for key in [k for k in _OBSERVED_CAPABILITIES if k[0] == port]:
        _OBSERVED_CAPABILITIES.pop(key, None)


def _lookup_observed_capabilities(model: str, port: int = DEFAULT_PORT) -> frozenset[str] | None:
    if (port, model) in _OBSERVED_CAPABILITIES:
        return _OBSERVED_CAPABILITIES[(port, model)]
    if (-1, model) in _OBSERVED_CAPABILITIES:
        return _OBSERVED_CAPABILITIES[(-1, model)]
    return None


def model_has_thinking(model: str, *, port: int = DEFAULT_PORT, has_thinking: bool | None = None) -> bool:
    """Return True only when /api/show capabilities (or catalog fallback before /api/show) report thinking."""
    if has_thinking is not None:
        return bool(has_thinking)
    observed = _lookup_observed_capabilities(model, port)
    if observed is not None:
        return "thinking" in observed
    curated = get_curated_model(model)
    return bool(curated.has_thinking) if curated is not None else False


def model_supports_tools(model: str, *, port: int = DEFAULT_PORT, supports_tools: bool | None = None) -> bool:
    """Return True when the local model supports Coach v2 multi-turn tool calling."""
    curated = get_curated_model(model)
    if curated is not None and not curated.supports_agent_tools:
        return False
    if supports_tools is not None:
        return bool(supports_tools)
    observed = _lookup_observed_capabilities(model, port)
    if observed is not None:
        return "tools" in observed
    return bool(curated.supports_agent_tools) if curated is not None else False


class PullProgressTracker:
    """Aggregate multi-layer /api/pull events monotonically across blob digests."""

    def __init__(self, expected_model_bytes: int = 0) -> None:
        self.expected_model_bytes = max(0, int(expected_model_bytes))
        self.layer_totals: dict[str, int] = {}
        self.layer_completed: dict[str, int] = {}
        self.high_water_completed: int = 0
        self.high_water_percent: int = 0
        self.started_at: float = time.monotonic()

    def update(self, event: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(event, dict):
            return {}
        status = str(event.get("status") or "")
        digest = str(event.get("digest") or "")
        total = event.get("total")
        completed = event.get("completed")
        if status == "success":
            known_total = sum(self.layer_totals.values())
            final_total = known_total or self.high_water_completed or self.expected_model_bytes
            self.high_water_completed = max(self.high_water_completed, final_total)
            self.high_water_percent = 100
            return {
                **event,
                "status": "success",
                "completed": self.high_water_completed,
                "total": final_total,
                "percent": 100,
                "layers": len(self.layer_totals),
            }
        if type(total) is int and total > 0:
            key = digest or "_default"
            prev_total = self.layer_totals.get(key, 0)
            self.layer_totals[key] = max(prev_total, total)
            if type(completed) is int and completed >= 0:
                prev_comp = self.layer_completed.get(key, 0)
                self.layer_completed[key] = min(self.layer_totals[key], max(prev_comp, completed))
            agg_completed = max(self.high_water_completed, sum(self.layer_completed.values()))
            self.high_water_completed = agg_completed
            known_total = sum(self.layer_totals.values())
            agg_total = max(known_total, self.expected_model_bytes, agg_completed, 1)
            raw_pct = min(99, max(0, int(100 * agg_completed / agg_total)))
            self.high_water_percent = max(self.high_water_percent, raw_pct)
            elapsed = max(0.001, time.monotonic() - self.started_at)
            return {
                **event,
                "completed": agg_completed,
                "total": agg_total,
                "layer_completed": completed if type(completed) is int else 0,
                "layer_total": total,
                "percent": self.high_water_percent,
                "layers": len(self.layer_totals),
                "speed_bps": agg_completed / elapsed,
            }
        return {
            **event,
            "percent": self.high_water_percent,
            "layers": len(self.layer_totals),
        }


def _sanitize_local_detail(detail: Any) -> str:
    if not isinstance(detail, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", detail).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned[:240]


class LocalError(RuntimeError):
    def __init__(self, code: str, *, http_status: int | None = None, detail: str = ""):
        messages = {
            "connection": "The local engine is unavailable. Prepare Local AI and try again.",
            "cancelled": "Local operation cancelled.",
            "timeout": "The local operation timed out. No retry was made.",
            "busy": "Another local model operation is still running.",
            "response": "The local engine returned an incomplete or invalid response.",
            "vision": "This model did not pass the image and structured-output check.",
            "model": "The selected local model is not installed or is not a valid local model.",
            "http": "The local engine rejected the operation. Check its version and model installation.",
            "version": "This model requires a newer Ollama version. Install or select an updated engine, then detect again.",
        }
        self.code = code if code in messages else "connection"
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.detail = _sanitize_local_detail(detail)
        message = messages[self.code]
        if self.http_status is not None:
            message = f"HTTP {self.http_status}: " + message
        if self.detail:
            message = f"{message} ({self.detail})"
        super().__init__(message)


def _decode(raw: bytes | str) -> Any:
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate field")
            result[k] = v
        return result

    return json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")),
    )


def _chat_stream_error(error_value: Any) -> LocalError:
    reason = str(error_value).lower()
    return LocalError(
        "version" if "newer version" in reason or "412" in reason else "response",
        detail=str(error_value),
    )


class _ChatStreamAccumulator:
    """Incrementally assemble Ollama /api/chat NDJSON events into a single response dict."""

    def __init__(self) -> None:
        self.role = ""
        self.content_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.final_fields: dict[str, Any] = {}
        self.done = False
        self.chunks = 0
        self.thinking_chars = 0
        self.content_chars = 0
        self.started_at = time.monotonic()
        self.ttft_ms: float | None = None

    def add_event(self, event: Any) -> dict[str, Any] | None:
        if not isinstance(event, dict):
            raise LocalError("response", detail="non-object stream event")
        if event.get("error"):
            raise _chat_stream_error(event["error"])
        self.chunks += 1
        stage = ""
        message = event.get("message")
        if message is not None:
            if not isinstance(message, dict):
                raise LocalError("response", detail="invalid stream message")
            role = message.get("role")
            if isinstance(role, str) and role:
                self.role = role
            elif not self.role:
                self.role = "assistant"
            content = message.get("content")
            if content is not None:
                if not isinstance(content, str):
                    raise LocalError("response", detail="non-string stream content")
                if content:
                    self.content_parts.append(content)
                    self.content_chars += len(content)
                    stage = "generating"
            thinking = message.get("thinking")
            if thinking is not None:
                if not isinstance(thinking, str):
                    raise LocalError("response", detail="non-string stream thinking")
                if thinking:
                    self.thinking_parts.append(thinking)
                    self.thinking_chars += len(thinking)
                    if not stage:
                        stage = "thinking"
            raw_tcs = message.get("tool_calls")
            if raw_tcs is not None:
                if not isinstance(raw_tcs, list):
                    raise LocalError("response", detail="invalid stream tool_calls")
                for tc in raw_tcs:
                    self.tool_calls.append(tc)
                if raw_tcs:
                    stage = "tool_calls"
        if stage and self.ttft_ms is None:
            self.ttft_ms = round(max(0.0, (time.monotonic() - self.started_at) * 1000.0), 2)
        if event.get("done") is True:
            self.done = True
            for key in (
                "done", "done_reason", "model", "created_at", "total_duration",
                "load_duration", "prompt_eval_count", "prompt_eval_duration",
                "eval_count", "eval_duration",
            ):
                if key in event:
                    self.final_fields[key] = event[key]
        if not stage:
            return None
        return {
            "stage": stage,
            "chunks": self.chunks,
            "thinking_chars": self.thinking_chars,
            "content_chars": self.content_chars,
            "tool_calls": len(self.tool_calls),
            "ttft_ms": self.ttft_ms or 0.0,
        }

    def finalize(self) -> dict[str, Any]:
        if not self.done:
            raise LocalError("response", detail="incomplete stream")
        msg: dict[str, Any] = {
            "role": self.role or "assistant",
            "content": "".join(self.content_parts),
        }
        if self.thinking_parts:
            msg["thinking"] = "".join(self.thinking_parts)
        if self.tool_calls:
            msg["tool_calls"] = list(self.tool_calls)
        doc = dict(self.final_fields)
        doc["done"] = True
        doc["message"] = msg
        return doc


def accumulate_chat_stream_chunks(events: Any) -> dict[str, Any]:
    """Assemble streamed Ollama /api/chat NDJSON events into an equivalent single document."""
    acc = _ChatStreamAccumulator()
    for event in events:
        acc.add_event(event)
    return acc.finalize()


def exchange(
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    cancel: threading.Event | None = None,
    timeout: float = 15,
    progress=None,
    port: int = DEFAULT_PORT,
    expected_bytes: int = 0,
):
    """No DNS, proxies, authentication, redirects, or provider-controlled URLs."""
    if path not in ("/api/version", "/api/tags", "/api/show", "/api/chat", "/api/pull", "/api/delete"):
        raise LocalError("http")
    if not valid_loopback_port(port):
        raise LocalError("connection")
    cancel = cancel if cancel is not None else threading.Event()
    if cancel.is_set():
        raise LocalError("cancelled")
    if not _LOCK.acquire(blocking=False):
        raise LocalError("busy")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    done, result = threading.Event(), []

    def run():
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            method = "DELETE" if path == "/api/delete" else ("GET" if payload is None else "POST")
            connection.request(method, path, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                err_detail = ""
                try:
                    raw_err = response.read(4096)
                    if raw_err:
                        try:
                            parsed_err = _decode(raw_err)
                            if isinstance(parsed_err, dict) and parsed_err.get("error"):
                                err_detail = _sanitize_local_detail(str(parsed_err["error"]))
                        except Exception:
                            err_detail = _sanitize_local_detail(raw_err.decode("utf-8", errors="replace"))
                except Exception:
                    pass
                if path == "/api/delete" and response.status == 404:
                    raise LocalError("model", http_status=404, detail=err_detail)
                is_ver = response.status == 412 or "newer version" in err_detail.lower()
                raise LocalError("version" if is_ver else "http", http_status=response.status, detail=err_detail)
            if path == "/api/pull":
                success = False
                tracker = PullProgressTracker(expected_model_bytes=expected_bytes)
                while True:
                    line = response.readline(65537)
                    if not line:
                        break
                    if cancel.is_set():
                        raise LocalError("cancelled")
                    if len(line) > 65536:
                        raise LocalError("response")
                    event = _decode(line)
                    if isinstance(event, dict) and event.get("error"):
                        reason = str(event["error"]).lower()
                        raise LocalError(
                            "version" if "newer version" in reason or "412" in reason else "response",
                            detail=str(event["error"]),
                        )
                    if not isinstance(event, dict):
                        raise LocalError("response")
                    tracked = tracker.update(event)
                    if progress:
                        progress(tracked)
                    if event.get("status") == "success":
                        success = True
                        break
                if not success:
                    raise LocalError("response")
                result.append({"status": "success", "percent": 100})
            elif path == "/api/chat" and isinstance(payload, dict) and payload.get("stream") is True:
                acc = _ChatStreamAccumulator()
                total_bytes = 0
                last_stage = ""
                last_emit = 0.0
                while True:
                    if cancel.is_set():
                        raise LocalError("cancelled")
                    line = response.readline(MAX_JSON + 1)
                    if not line:
                        break
                    total_bytes += len(line)
                    if total_bytes > MAX_JSON:
                        raise LocalError("response", detail="response exceeded 2 MiB limit")
                    if cancel.is_set():
                        raise LocalError("cancelled")
                    if not line.strip():
                        continue
                    event = _decode(line)
                    snap = acc.add_event(event)
                    if progress and snap is not None:
                        now = time.monotonic()
                        if snap["stage"] != last_stage or (now - last_emit) >= 0.15:
                            last_stage = snap["stage"]
                            last_emit = now
                            progress(snap)
                    if acc.done:
                        break
                if cancel.is_set():
                    raise LocalError("cancelled")
                result.append(acc.finalize())
            else:
                raw = response.read(MAX_JSON + 1)
                if len(raw) > MAX_JSON:
                    raise LocalError("response", detail="response exceeded 2 MiB limit")
                if path == "/api/delete" and not raw.strip():
                    result.append({"status": "deleted"})
                else:
                    value = _decode(raw)
                    if not isinstance(value, dict) or value.get("error"):
                        err_text = str(value.get("error")) if isinstance(value, dict) and value.get("error") else ""
                        raise LocalError("response", detail=err_text)
                    result.append(value)
        except LocalError as error:
            result.append(error)
        except Exception as exc:
            result.append(LocalError("connection", detail=f"127.0.0.1:{port} ({type(exc).__name__})"))
        finally:
            connection.close()
            _LOCK.release()
            done.set()

    threading.Thread(target=run, name="PhotoCoach-Ollama", daemon=True).start()
    deadline = time.monotonic() + timeout
    while not done.wait(0.05):
        code = "cancelled" if cancel.is_set() else "timeout" if time.monotonic() >= deadline else None
        if code:
            try:
                if connection.sock:
                    connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
            done.wait(2)
            raise LocalError(code)
    if cancel.is_set():
        raise LocalError("cancelled")
    if not result or isinstance(result[0], Exception):
        raise result[0] if result else LocalError("response")
    return result[0]


_PRODUCTION_EXCHANGE = exchange


def _call_exchange(path: str, payload: dict[str, Any] | None = None, *, port: int = DEFAULT_PORT, **kwargs):
    """Preserve single-port call signature for existing monkeypatched exchange tests when port == DEFAULT_PORT."""
    if port != DEFAULT_PORT:
        kwargs["port"] = port
    return exchange(path, payload, **kwargs)


def inspect_model_capabilities(
    model: str = MODEL,
    *,
    cancel: threading.Event | None = None,
    port: int = DEFAULT_PORT,
) -> dict[str, Any]:
    """Query POST /api/show for one installed model and cache its capabilities."""
    if not valid_local_model_tag(model):
        raise LocalError("model")
    details = _call_exchange("/api/show", {"model": model}, cancel=cancel, port=port)
    if not isinstance(details, dict) or is_cloud_proxied_model(model, details):
        raise LocalError("model")
    raw_caps = details.get("capabilities")
    if not isinstance(raw_caps, list):
        raw_caps = []
    caps = frozenset(str(c).strip().lower() for c in raw_caps if isinstance(c, str))
    _OBSERVED_CAPABILITIES[(port, model)] = caps
    _OBSERVED_CAPABILITIES[(-1, model)] = caps
    curated = get_curated_model(model)
    has_vision = "vision" in caps
    has_thinking = "thinking" in caps
    supports_tools = ("tools" in caps) and (curated.supports_agent_tools if curated is not None else True)
    return {
        "capabilities": tuple(sorted(caps)),
        "has_vision": has_vision,
        "supports_tools": supports_tools,
        "has_thinking": has_thinking,
    }


def model_identity(model: str = MODEL, *, cancel: threading.Event | None = None, port: int = DEFAULT_PORT) -> str:
    if not valid_local_model_tag(model):
        raise LocalError("model")
    tags = _call_exchange("/api/tags", cancel=cancel, port=port).get("models", [])
    matches = [
        item for item in tags
        if isinstance(item, dict)
        and (item.get("name") == model or item.get("model") == model)
        and not is_cloud_proxied_model(model, item)
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("digest"), str) or not matches[0]["digest"].strip():
        raise LocalError("model")
    cap_info = inspect_model_capabilities(model, cancel=cancel, port=port)
    if not cap_info["has_vision"]:
        raise LocalError("vision")
    return matches[0]["digest"]


def delete_installed_model(model: str, *, cancel: threading.Event | None = None, port: int = DEFAULT_PORT) -> dict[str, Any]:
    if not valid_local_model_tag(model):
        raise LocalError("model")
    res = _call_exchange("/api/delete", {"model": model}, cancel=cancel, port=port)
    _OBSERVED_CAPABILITIES.pop((port, model), None)
    _OBSERVED_CAPABILITIES.pop((-1, model), None)
    return res


def _ollama_text_tokens(text: Any) -> int:
    if not isinstance(text, str) or not text:
        return 0
    cjk = len(_CJK_CHAR_RE.findall(text))
    non_cjk = len(text) - cjk
    return (non_cjk // 3) + cjk + ((cjk + 3) // 4)


def _decode_png_b64_size(b64_data: Any) -> tuple[int, int] | None:
    if not isinstance(b64_data, str) or not b64_data:
        return None
    cleaned = "".join(b64_data.split())
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    prefix = cleaned[:36]
    if len(prefix) < 32:
        return None
    usable = prefix[: (len(prefix) // 4) * 4]
    try:
        header = base64.b64decode(usable, validate=True)
    except (ValueError, TypeError):
        return None
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", header[16:24])
    if 1 <= w <= 65536 and 1 <= h <= 65536:
        return int(w), int(h)
    return None


def _ollama_image_tokens(img_entry: Any) -> int:
    dims = _decode_png_b64_size(img_entry)
    if dims is None:
        return OLLAMA_BASE_IMAGE_TOKENS
    w, h = dims
    area = w * h
    if area <= 262_144:
        return OLLAMA_BASE_IMAGE_TOKENS
    extra = int(math.ceil((area - 262_144) / 327.68))
    return min(OLLAMA_MAX_IMAGE_TOKENS, OLLAMA_BASE_IMAGE_TOKENS + max(0, extra))


def estimate_ollama_context_budget(
    messages: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    tools: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    *,
    output_tokens: int = 0,
    base_ctx: int = DEFAULT_NUM_CTX,
    schema: dict[str, Any] | None = None,
    explicit_num_ctx: int | None = None,
) -> dict[str, Any]:
    """Compute a dynamic, prompt-content-free Ollama token budget split and num_ctx headroom."""
    system_tokens = 0
    text_tokens = 0
    image_tokens = 0
    image_count = 0
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str) and content:
            toks = _ollama_text_tokens(content)
            if role == "system":
                system_tokens += toks
            else:
                text_tokens += toks
        tool_name = msg.get("tool_name")
        if isinstance(tool_name, str) and tool_name:
            text_tokens += _ollama_text_tokens(tool_name)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            try:
                serialized_tc = json.dumps(tool_calls, ensure_ascii=False)
            except TypeError:
                serialized_tc = str(tool_calls)
            text_tokens += _ollama_text_tokens(serialized_tc)
        images = msg.get("images")
        if isinstance(images, (list, tuple)):
            for img in images:
                image_count += 1
                image_tokens += _ollama_image_tokens(img)

    tool_schema_tokens = 0
    if tools:
        try:
            serialized_tools = json.dumps(tools, ensure_ascii=False)
        except TypeError:
            serialized_tools = str(tools)
        tool_schema_tokens = _ollama_text_tokens(serialized_tools)

    format_schema_tokens = 0
    if schema is not None:
        try:
            serialized_schema = json.dumps(schema, ensure_ascii=False)
        except TypeError:
            serialized_schema = str(schema)
        format_schema_tokens = _ollama_text_tokens(serialized_schema)

    out_val = int(output_tokens or 0)
    reserved_output_tokens = min(8192, max(512, out_val if out_val > 0 else 4096))
    overhead_tokens = _OLLAMA_OVERHEAD_TOKENS
    estimated_prompt_tokens = (
        system_tokens
        + text_tokens
        + image_tokens
        + tool_schema_tokens
        + format_schema_tokens
        + overhead_tokens
    )
    estimated_total_tokens = estimated_prompt_tokens + reserved_output_tokens

    floor_ctx = max(DEFAULT_NUM_CTX, int(base_ctx or DEFAULT_NUM_CTX), estimated_total_tokens)
    selected_num_ctx = MAX_NUM_CTX
    ctx_step_index = len(_NUM_CTX_STEPS) - 1
    for idx, step in enumerate(_NUM_CTX_STEPS):
        if floor_ctx <= step:
            selected_num_ctx = step
            ctx_step_index = idx
            break

    if explicit_num_ctx is not None and type(explicit_num_ctx) is int and explicit_num_ctx > 0:
        selected_num_ctx = max(selected_num_ctx, explicit_num_ctx)
        matched_idx = None
        for idx, step in enumerate(_NUM_CTX_STEPS):
            if selected_num_ctx <= step:
                matched_idx = idx
                break
        ctx_step_index = matched_idx if matched_idx is not None else len(_NUM_CTX_STEPS) - 1

    next_step_num_ctx = (
        _NUM_CTX_STEPS[ctx_step_index + 1]
        if 0 <= ctx_step_index + 1 < len(_NUM_CTX_STEPS) and selected_num_ctx < MAX_NUM_CTX
        else None
    )
    headroom_tokens = max(0, selected_num_ctx - estimated_total_tokens)
    overflow_tokens = max(0, estimated_total_tokens - selected_num_ctx)
    capped_at_max_ctx = bool(estimated_total_tokens > MAX_NUM_CTX)
    utilization_pct = round(min(999.9, (100.0 * estimated_total_tokens) / max(1, selected_num_ctx)), 1)
    return {
        "system_tokens": int(system_tokens),
        "text_tokens": int(text_tokens),
        "image_tokens": int(image_tokens),
        "tool_schema_tokens": int(tool_schema_tokens),
        "format_schema_tokens": int(format_schema_tokens),
        "reserved_output_tokens": int(reserved_output_tokens),
        "overhead_tokens": int(overhead_tokens),
        "estimated_prompt_tokens": int(estimated_prompt_tokens),
        "estimated_total_tokens": int(estimated_total_tokens),
        "image_count": int(image_count),
        "selected_num_ctx": int(selected_num_ctx),
        "ctx_step_index": int(ctx_step_index),
        "next_step_num_ctx": next_step_num_ctx,
        "headroom_tokens": int(headroom_tokens),
        "overflow_tokens": int(overflow_tokens),
        "utilization_pct": float(utilization_pct),
        "capped_at_max_ctx": capped_at_max_ctx,
    }


def estimate_ollama_payload_budget(
    payload: dict[str, Any],
    *,
    output_tokens: int = 0,
    base_ctx: int | None = None,
) -> dict[str, Any]:
    """Estimate token budget splits and headroom directly from a built Ollama /api/chat payload."""
    if not isinstance(payload, dict):
        return estimate_ollama_context_budget((), output_tokens=output_tokens, base_ctx=base_ctx or DEFAULT_NUM_CTX)
    options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    raw_predict = options.get("num_predict")
    eff_output = int(output_tokens) if int(output_tokens or 0) > 0 else (
        int(raw_predict) if type(raw_predict) is int and raw_predict > 0 else 0
    )
    model_name = payload.get("model") if isinstance(payload.get("model"), str) else ""
    curated = get_curated_model(model_name) if model_name else None
    resolved_base_ctx = (
        int(base_ctx)
        if base_ctx is not None
        else (curated.default_num_ctx if curated is not None else DEFAULT_NUM_CTX)
    )
    explicit_ctx = options.get("num_ctx") if type(options.get("num_ctx")) is int else None
    raw_schema = payload.get("format") if isinstance(payload.get("format"), dict) else None
    return estimate_ollama_context_budget(
        payload.get("messages") if isinstance(payload.get("messages"), (list, tuple)) else (),
        payload.get("tools") if isinstance(payload.get("tools"), (list, tuple)) else None,
        output_tokens=eff_output,
        base_ctx=resolved_base_ctx,
        schema=raw_schema,
        explicit_num_ctx=explicit_ctx,
    )


def _estimate_required_num_ctx(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    output_tokens: int,
    base_ctx: int,
    schema: dict[str, Any] | None = None,
) -> int:
    return int(
        estimate_ollama_context_budget(
            messages,
            tools,
            output_tokens=output_tokens,
            base_ctx=base_ctx,
            schema=schema,
        )["selected_num_ctx"]
    )


def chat_payload(
    model: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None = None,
    *,
    output_tokens: int = 0,
    tools: list[dict[str, Any]] | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    has_thinking: bool | None = None,
    port: int = DEFAULT_PORT,
    stream: bool = False,
) -> dict[str, Any]:
    if not valid_local_model_tag(model):
        raise LocalError("model")
    curated = get_curated_model(model)
    base_ctx = int(num_ctx or (curated.default_num_ctx if curated else DEFAULT_NUM_CTX))
    effective_ctx = _estimate_required_num_ctx(messages, tools, output_tokens, base_ctx, schema=schema)
    thinking_model = model_has_thinking(model, port=port, has_thinking=has_thinking)
    thinking_active = bool(thinking_model and tools)
    num_predict = -1 if int(output_tokens) <= 0 else int(output_tokens)
    options: dict[str, Any] = {
        "num_ctx": effective_ctx,
        "num_predict": num_predict,
        "temperature": 0.6 if thinking_active else 0.2,
    }
    if thinking_active:
        options["top_p"] = 0.95
        options["repeat_penalty"] = 1.05
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(stream),
        "options": options,
        "keep_alive": "5m",
    }
    if thinking_model and not tools:
        payload["think"] = False
    if schema is not None:
        payload["format"] = schema
    if tools:
        payload["tools"] = tools
    return payload


def chat_result(document: dict[str, Any], *, allow_tool_calls: bool = False) -> dict[str, Any]:
    reasons = ("stop", "tool_calls") if allow_tool_calls else ("stop",)
    message = document.get("message")
    if not isinstance(message, dict):
        raise LocalError("response", detail="missing assistant message")
    tool_calls = message.get("tool_calls")
    done_reason = document.get("done_reason")
    if document.get("done") is not True or (
        done_reason not in reasons
        and not (allow_tool_calls and isinstance(tool_calls, list) and tool_calls and done_reason in (None, ""))
    ):
        raise LocalError(
            "response",
            detail=f"done={document.get('done')}, done_reason={done_reason!r}",
        )
    if message.get("role") != "assistant":
        raise LocalError("response", detail=f"unexpected role {message.get('role')!r}")
    content = message.get("content")
    if not allow_tool_calls:
        if not isinstance(content, str) or tool_calls:
            raise LocalError(
                "response",
                detail="unexpected tool_calls in single-shot reply" if tool_calls else "non-string assistant content",
            )
        return document
    if content is not None and not isinstance(content, str):
        raise LocalError("response", detail="non-string assistant content")
    if tool_calls:
        if not isinstance(tool_calls, list):
            raise LocalError("response", detail="invalid tool_calls payload")
        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if (
                not isinstance(fn, dict)
                or not isinstance(fn.get("name"), str)
                or not fn["name"].strip()
                or ("arguments" in fn and not isinstance(fn.get("arguments"), (dict, str)))
            ):
                raise LocalError("response", detail="invalid tool_calls payload")
    elif not isinstance(content, str) or not content.strip():
        raise LocalError("response", detail="empty assistant content")
    return document


def verify_vision(
    model: str = MODEL,
    *,
    cancel: threading.Event | None = None,
    port: int = DEFAULT_PORT,
    has_thinking: bool | None = None,
) -> dict[str, Any]:
    from PIL import Image
    from io import BytesIO
    import base64

    image = Image.new("RGB", (256, 128), "red")
    image.paste((0, 0, 255), (128, 0, 256, 128))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    schema = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": ["red", "blue"]} for name in ("left", "right")},
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    payload = chat_payload(
        model,
        [
            {
                "role": "user",
                "content": "Inspect the image. Return the color of its left half and right half as JSON. Use English red or blue.",
                "images": [base64.b64encode(buffer.getvalue()).decode()],
            }
        ],
        schema,
        output_tokens=128,
        has_thinking=has_thinking,
        port=port,
    )
    document = chat_result(_call_exchange("/api/chat", payload, cancel=cancel, timeout=300, port=port))
    try:
        if _decode(document["message"]["content"]) != {"left": "red", "right": "blue"}:
            raise ValueError
    except (ValueError, TypeError, KeyError):
        raise LocalError("vision") from None
    return document

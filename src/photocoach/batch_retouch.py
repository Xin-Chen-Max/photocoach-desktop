"""Batch automated retouching + dual atomic save engine (export image + .photocoach project).

Safety & privacy invariants:
- Original .ARW / .NEF source files are strictly read-only and are never modified or overwritten.
- Never sends silent paid API calls: callers must present a single upfront batch pre-flight confirmation.
- Local Ollama runs with unlimited call count (bounded by per-photo turn ceiling, timeout, and Pause/Cancel).
- Cloud runs enforce an explicit batch hard budget (max calls and optional max USD); hitting the cap
  stops cleanly while preserving every already-completed photo.
- Enforces the Anti-Overconfidence Verification Gate: only verified edits (or verified 'stop' unchanged
  photos) are exported; blocked/unverified proposals or errors are flagged 'needs_review'/'failed'
  without silently exporting unverified output.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal, Sequence

from .adjustments import render_photo
from .agent_memory import PlaybookRAG, compact_conversation
from .agent_runtime import (
    MAX_HARD_TURN_LIMIT,
    AgentProgress,
    AgentRunResult,
    AgentRuntime,
    RunBudget,
    auto_turn_limit_for_protocol,
    resolve_run_budget,
)
from .agent_tools import build_default_tool_registry
from .api_coach import ApiCoach, ApiConfig, ApiError
from .budget import BudgetExceeded, SessionBudget
from .coach import CoachFeedback, build_request
from .coach_actions import CoachAction
from .imaging import ExportOptions, RawOptions, decode_raw, export_image
from .presets import EditPreset, apply_preset_values
from .preview import oriented_size
from .project import read_project, snapshot_project, write_project
from .safe_io import is_supported_raw_suffix
from .state import StateStore
from .telemetry import collect_path_literals, forbidden_trace_literals, sanitize_trace_value

BatchCollisionPolicy = Literal["skip", "suffix"]
BatchItemKind = Literal["raw", "project"]
BatchItemStatus = Literal[
    "pending",
    "running",
    "retouched",
    "unchanged_verified",
    "skipped",
    "needs_review",
    "failed",
    "cancelled",
    "budget_stopped",
]

BATCH_ITEM_STATUSES: tuple[str, ...] = (
    "pending",
    "running",
    "retouched",
    "unchanged_verified",
    "skipped",
    "needs_review",
    "failed",
    "cancelled",
    "budget_stopped",
)

DEFAULT_BATCH_AUTO_QUESTION = (
    "Perform a complete, natural, visually balanced retouch of this photograph. "
    "Verify your proposed edit with propose_and_preview_trial and return decision='stop' "
    "if the photo already looks well balanced."
)
DEFAULT_BATCH_OUTPUT_SUBDIR = "PhotoCoach_Export"


def _batch_forbidden_literals(*objects: Any) -> tuple[str, ...]:
    """Collect path, filename, and session identifiers to scrub from batch summaries."""
    literals: set[str] = set()
    for obj in objects:
        if obj is None:
            continue
        if isinstance(obj, Path):
            collect_path_literals(obj, literals, any_suffix=True, include_resolved=True)
            continue
        literals.update(forbidden_trace_literals(state=obj))
    return tuple(sorted(literals, key=len, reverse=True))


def sanitize_batch_text(text: Any, *, forbidden_literals: tuple[str, ...] = ()) -> str:
    """Redact filesystem paths, RAW filenames, hashes, and credentials from batch text."""
    if text is None:
        return ""
    # Collapse line breaks before redaction so newline-split paths or tokens still match.
    single_line = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    cleaned = sanitize_trace_value(single_line, forbidden_literals=forbidden_literals)
    if not isinstance(cleaned, str):
        return ""
    return " ".join(cleaned.split())[:500]


def _sanitize_evidence_breakdown(
    breakdown: dict[str, tuple[str, ...]] | None,
    *,
    forbidden_literals: tuple[str, ...] = (),
) -> dict[str, tuple[str, ...]] | None:
    if not isinstance(breakdown, dict):
        return None
    cleaned: dict[str, tuple[str, ...]] = {}
    for key in ("verified", "inferred", "unverified"):
        raw_vals = breakdown.get(key)
        if not isinstance(raw_vals, (tuple, list)):
            cleaned[key] = ()
            continue
        entries = tuple(
            s
            for item in raw_vals[:16]
            if (s := sanitize_batch_text(item, forbidden_literals=forbidden_literals))
        )
        cleaned[key] = entries
    return cleaned


@dataclass(frozen=True)
class BatchItemInput:
    source_path: Path
    kind: BatchItemKind
    display_name: str
    relative_dir: Path = Path(".")


@dataclass(frozen=True)
class BatchConfig:
    output_dir: Path
    export_format: Literal["jpeg", "tiff"] = "jpeg"
    export_options: ExportOptions = field(default_factory=ExportOptions)
    save_export: bool = True
    save_project: bool = True
    collision_policy: BatchCollisionPolicy = "skip"
    goal: str = ""
    starting_preset: EditPreset | None = None
    include_before: bool = True
    turn_policy: Literal["auto", "custom"] = "auto"
    custom_max_turns: int | None = None
    custom_max_trials: int | None = None
    per_photo_timeout_seconds: float = 300.0
    cloud_max_calls: int | None = None
    cloud_max_usd: Decimal | None = None
    cloud_reserve_usd: Decimal | None = None
    input_usd_per_million: Decimal | None = None
    output_usd_per_million: Decimal | None = None

    def __post_init__(self) -> None:
        if self.export_format not in ("jpeg", "tiff"):
            raise ValueError("export_format must be 'jpeg' or 'tiff'.")
        for bool_name in ("save_export", "save_project", "include_before"):
            if type(getattr(self, bool_name)) is not bool:
                raise ValueError(f"{bool_name} must be a boolean.")
        if not self.save_export and not self.save_project:
            raise ValueError("Enable at least one output artifact (export image or .photocoach project).")
        if self.collision_policy not in ("skip", "suffix"):
            raise ValueError("collision_policy must be 'skip' or 'suffix'.")
        if self.turn_policy not in ("auto", "custom"):
            raise ValueError("turn_policy must be 'auto' or 'custom'.")
        if len(self.goal) > 2000:
            raise ValueError("Batch goal must be 2,000 characters or fewer.")
        try:
            timeout_val = (
                None
                if isinstance(self.per_photo_timeout_seconds, bool) or not isinstance(self.per_photo_timeout_seconds, (int, float))
                else float(self.per_photo_timeout_seconds)
            )
        except (OverflowError, TypeError, ValueError):
            timeout_val = None
        if timeout_val is None or not math.isfinite(timeout_val) or not 15.0 <= timeout_val <= 3600.0:
            raise ValueError("per_photo_timeout_seconds must be between 15 and 3600.")
        if self.custom_max_turns is not None:
            if (
                isinstance(self.custom_max_turns, bool)
                or not isinstance(self.custom_max_turns, int)
                or not 1 <= self.custom_max_turns <= MAX_HARD_TURN_LIMIT
            ):
                raise ValueError(f"custom_max_turns must be an integer between 1 and {MAX_HARD_TURN_LIMIT}.")
        if self.custom_max_trials is not None:
            if (
                isinstance(self.custom_max_trials, bool)
                or not isinstance(self.custom_max_trials, int)
                or not 0 <= self.custom_max_trials <= 10
            ):
                raise ValueError("custom_max_trials must be an integer between 0 and 10.")
        if self.cloud_max_calls is not None:
            if (
                isinstance(self.cloud_max_calls, bool)
                or not isinstance(self.cloud_max_calls, int)
                or self.cloud_max_calls < 1
            ):
                raise ValueError("cloud_max_calls must be a positive integer.")
        for dec_name in ("cloud_max_usd", "cloud_reserve_usd", "input_usd_per_million", "output_usd_per_million"):
            raw_val = getattr(self, dec_name)
            if raw_val is None:
                continue
            if isinstance(raw_val, bool) or not isinstance(raw_val, (str, int, float, Decimal)):
                raise ValueError(f"{dec_name} must be a finite dollar amount.")
            try:
                dec_val = Decimal(str(raw_val))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"{dec_name} must be a finite dollar amount.") from exc
            if not dec_val.is_finite() or dec_val < 0 or (dec_name == "cloud_reserve_usd" and dec_val <= 0):
                bound_msg = "positive" if dec_name == "cloud_reserve_usd" else "nonnegative"
                raise ValueError(f"{dec_name} must be {bound_msg} and finite.")
            object.__setattr__(self, dec_name, dec_val)
        object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser())


@dataclass(frozen=True)
class BatchItemResult:
    source_path: Path
    kind: BatchItemKind
    status: BatchItemStatus
    export_path: Path | None = None
    project_path: Path | None = None
    turns_used: int = 0
    trial_renders_used: int = 0
    score: float | None = None
    summary: str = ""
    error: str = ""
    elapsed_seconds: float = 0.0
    evidence_breakdown: dict[str, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class BatchRunSummary:
    results: tuple[BatchItemResult, ...]
    total_calls: int
    aborted_reason: str = ""
    elapsed_seconds: float = 0.0

    @property
    def completed_count(self) -> int:
        return sum(1 for r in self.results if r.status in ("retouched", "unchanged_verified"))

    @property
    def skipped_count(self) -> int:
        return sum(1 for r in self.results if r.status == "skipped")

    @property
    def failed_or_review_count(self) -> int:
        return sum(1 for r in self.results if r.status in ("needs_review", "failed"))

    @property
    def stopped_count(self) -> int:
        return sum(1 for r in self.results if r.status in ("budget_stopped", "cancelled"))


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _safe_opt_finite_float(value: Any, *, digits: int, floor: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num):
        return None
    if floor is not None and num < floor:
        num = floor
    return round(num, digits)


def summarize_batch_run(
    summary: BatchRunSummary,
    *,
    forbidden_literals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Return a strictly JSON-safe, path-free, secret-redacted batch outcome summary."""
    if not isinstance(summary, BatchRunSummary):
        raise ValueError("summary must be a BatchRunSummary instance.")
    all_lits = set(forbidden_literals)
    for res in summary.results:
        all_lits.update(_batch_forbidden_literals(res.source_path, res.export_path, res.project_path))
    ordered_lits = tuple(sorted(all_lits, key=len, reverse=True))

    counts = {
        "all": len(summary.results),
        "completed": 0,
        "retouched": 0,
        "unchanged_verified": 0,
        "needs_review": 0,
        "failed": 0,
        "skipped": 0,
        "stopped": 0,
        "budget_stopped": 0,
        "cancelled": 0,
        "pending": 0,
    }
    items_out: list[dict[str, Any]] = []
    for idx, res in enumerate(summary.results):
        status = res.status if res.status in BATCH_ITEM_STATUSES else "failed"
        if status in ("retouched", "unchanged_verified"):
            counts["completed"] += 1
            counts[status] += 1
        elif status == "needs_review":
            counts["needs_review"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "skipped":
            counts["skipped"] += 1
        elif status in ("budget_stopped", "cancelled"):
            counts["stopped"] += 1
            counts[status] += 1
        else:
            counts["pending"] += 1

        clean_score = _safe_opt_finite_float(res.score, digits=2)
        ev = res.evidence_breakdown if isinstance(res.evidence_breakdown, dict) else {}
        ev_counts = {
            k: len(ev.get(k)) if isinstance(ev.get(k), (tuple, list)) else 0
            for k in ("verified", "inferred", "unverified")
        }
        items_out.append({
            "index": idx,
            "kind": res.kind if res.kind in ("raw", "project") else "raw",
            "status": status,
            "has_export": res.export_path is not None,
            "has_project": res.project_path is not None,
            "turns_used": _safe_nonneg_int(res.turns_used),
            "trial_renders_used": _safe_nonneg_int(res.trial_renders_used),
            "score": clean_score,
            "summary": sanitize_batch_text(res.summary, forbidden_literals=ordered_lits),
            "error": sanitize_batch_text(res.error, forbidden_literals=ordered_lits),
            "evidence_counts": ev_counts,
        })

    elapsed = _safe_opt_finite_float(summary.elapsed_seconds, digits=3, floor=0.0)
    return {
        "schema_version": 1,
        "total_items": len(summary.results),
        "total_calls": _safe_nonneg_int(summary.total_calls),
        "elapsed_seconds": 0.0 if elapsed is None else elapsed,
        "aborted_reason": sanitize_batch_text(summary.aborted_reason, forbidden_literals=ordered_lits),
        "counts": counts,
        "items": items_out,
    }


def is_supported_batch_file(path: Path, *, include_projects: bool = True) -> BatchItemKind | None:
    if is_supported_raw_suffix(path):
        return "raw"
    if include_projects and path.suffix.lower() == ".photocoach":
        return "project"
    return None


def discover_batch_inputs(
    *,
    folder: Path | None = None,
    paths: Sequence[Path] | None = None,
    recursive: bool = False,
    include_projects: bool = True,
) -> tuple[BatchItemInput, ...]:
    """Discover eligible read-only RAW (.ARW/.NEF) and optional .photocoach inputs deterministically."""
    seen: set[Path] = set()
    items: list[BatchItemInput] = []
    if folder is not None:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("Choose an existing folder containing photos.")
        iterator = root.rglob("*") if recursive else root.iterdir()
        for entry in iterator:
            try:
                if not entry.is_file():
                    continue
                resolved = entry.resolve()
            except OSError:
                continue
            kind = is_supported_batch_file(resolved, include_projects=include_projects)
            if kind is None or resolved in seen:
                continue
            seen.add(resolved)
            try:
                rel_parent = resolved.parent.relative_to(root)
            except ValueError:
                rel_parent = Path(".")
            display = str(rel_parent / resolved.name) if rel_parent != Path(".") else resolved.name
            items.append(BatchItemInput(resolved, kind, display, rel_parent))
    if paths:
        for raw_p in paths:
            try:
                resolved = Path(raw_p).expanduser().resolve()
                if not resolved.is_file():
                    continue
            except OSError:
                continue
            kind = is_supported_batch_file(resolved, include_projects=include_projects)
            if kind is None or resolved in seen:
                continue
            seen.add(resolved)
            items.append(BatchItemInput(resolved, kind, resolved.name, Path(".")))
    items.sort(key=lambda item: (str(item.relative_dir).lower(), item.source_path.name.lower()))
    return tuple(items)


def default_batch_output_dir(items: Sequence[BatchItemInput], *, folder: Path | None = None) -> Path:
    if folder is not None:
        return Path(folder).expanduser().resolve() / DEFAULT_BATCH_OUTPUT_SUBDIR
    if items:
        return items[0].source_path.parent / DEFAULT_BATCH_OUTPUT_SUBDIR
    return Path.cwd() / DEFAULT_BATCH_OUTPUT_SUBDIR


def resolve_batch_output_paths(
    item: BatchItemInput,
    config: BatchConfig,
) -> tuple[Path | None, Path | None, bool]:
    """Compute (export_path, project_path, should_skip) without ever targeting raw files."""
    target_dir = config.output_dir / item.relative_dir if item.relative_dir != Path(".") else config.output_dir
    stem = item.source_path.stem
    ext = ".tif" if config.export_format == "tiff" else ".jpg"

    def _pair(suffix: str = "") -> tuple[Path | None, Path | None]:
        exp = (target_dir / f"{stem}{suffix}{ext}") if config.save_export else None
        prj = (target_dir / f"{stem}{suffix}.photocoach") if config.save_project else None
        for p in (exp, prj):
            if p is not None and is_supported_raw_suffix(p):
                raise ValueError("Batch output path cannot use a RAW file extension.")
        return exp, prj

    exp0, prj0 = _pair("")
    exists0 = any(p is not None and p.exists() for p in (exp0, prj0))
    if not exists0:
        return exp0, prj0, False
    if config.collision_policy == "skip":
        return exp0, prj0, True
    for idx in range(1, 10000):
        exp_i, prj_i = _pair(f"-{idx}")
        if not any(p is not None and p.exists() for p in (exp_i, prj_i)):
            return exp_i, prj_i, False
    raise RuntimeError("Could not allocate a unique output filename after 9999 attempts.")


def build_batch_session_budget(config: BatchConfig, api_config: ApiConfig) -> SessionBudget:
    """Create the batch-scoped SessionBudget: unlimited calls for local Ollama, hard cap for Cloud."""
    if api_config.protocol == "ollama":
        return SessionBudget(call_limit=None, input_usd_per_million=0, output_usd_per_million=0)
    if config.cloud_max_calls is None or config.cloud_max_calls < 1:
        raise ValueError("Cloud batch retouching requires an explicit positive maximum call budget.")
    return SessionBudget(
        call_limit=int(config.cloud_max_calls),
        budget_usd=config.cloud_max_usd,
        reserve_usd=config.cloud_reserve_usd if config.cloud_max_usd is not None else None,
        input_usd_per_million=config.input_usd_per_million,
        output_usd_per_million=config.output_usd_per_million,
    )


def _apply_verified_action_to_store(store: StateStore, action: CoachAction) -> bool:
    changes = action.changes or ((action.parameter, action.new_value),)
    if not changes:
        return False
    return bool(store.apply_changes(changes))


def _load_item_into_store(
    item: BatchItemInput,
    engine,
    config: BatchConfig,
    cancel: threading.Event,
    *,
    on_state: Callable[[Any], None] | None = None,
) -> tuple[StateStore, Any]:
    """Load a RAW or .photocoach item into an isolated StateStore without modifying source files."""
    if item.kind == "project":
        store = read_project(item.source_path)
        state = store.current
        if state is None:
            raise ValueError("Project file has no active photo state.")
        if on_state is not None:
            on_state(state)
        photo, _ = engine.photo(state.source_path, state.raw_options)
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source RAW file has changed since this project was saved.")
    else:
        photo, _ = engine.photo(item.source_path, RawOptions())
        store = StateStore()
        store.activate(photo.source_path, photo.metadata["photo_id"], base_rendering="natural_v1")
    if cancel.is_set():
        raise CancelledError()
    if config.starting_preset is not None and store.current is not None:
        merged = apply_preset_values(store.current.values, config.starting_preset)
        if merged != store.current.values:
            store.apply_preset(
                config.starting_preset.name,
                merged,
                starter=config.starting_preset.is_builtin,
            )
    goal_clean = config.goal.strip()
    if goal_clean and store.current is not None and store.current.goal != goal_clean:
        store.set_parameter("goal", goal_clean)
    return store, photo


def _export_and_save_dual(
    store: StateStore,
    export_path: Path | None,
    project_path: Path | None,
    config: BatchConfig,
    cancel: threading.Event,
    *,
    decode_raw_fn: Callable[..., Any] | None = None,
) -> None:
    state = store.current
    assert state is not None
    active_decode = decode_raw if decode_raw_fn is None else decode_raw_fn
    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        full_photo = active_decode(state.source_path, state.raw_options, half_size=False, cancel=cancel)
        if full_photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source RAW file changed during export.")
        srgb = render_photo(full_photo.linear_rgb, state.values, cancel=cancel)
        export_image(export_path, srgb, source_path=state.source_path, options=config.export_options)
    if project_path is not None:
        project_path.parent.mkdir(parents=True, exist_ok=True)
        write_project(project_path, snapshot_project(store))


def process_single_batch_item(
    item: BatchItemInput,
    config: BatchConfig,
    adapter: ApiCoach,
    batch_budget: SessionBudget,
    *,
    engine=None,
    playbook: PlaybookRAG | None = None,
    style_memory_snippet: str = "",
    style_profile: dict[str, Any] | None = None,
    cancel: threading.Event | None = None,
    on_turn_progress: Callable[[int, int, str], None] | None = None,
    decode_raw_fn: Callable[..., Any] | None = None,
) -> BatchItemResult:
    """Process one photo end-to-end: load -> adaptive verified AI retouch -> dual atomic save."""
    from .app import PreviewEngine

    started = time.monotonic()
    cancel = cancel if cancel is not None else threading.Event()
    item_lits = _batch_forbidden_literals(item.source_path, config.output_dir)
    if cancel.is_set():
        return BatchItemResult(item.source_path, item.kind, "cancelled")

    try:
        export_path, project_path, should_skip = resolve_batch_output_paths(item, config)
    except Exception as exc:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "failed",
            error=sanitize_batch_text(str(exc), forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    item_lits = _batch_forbidden_literals(item.source_path, config.output_dir, export_path, project_path)
    if should_skip:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "skipped",
            export_path=export_path,
            project_path=project_path,
            summary="Output already exists (skipped).",
            elapsed_seconds=round(time.monotonic() - started, 3),
        )

    if batch_budget.blocked_reason is not None:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "budget_stopped",
            error=sanitize_batch_text(str(batch_budget.blocked_reason), forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )

    local_engine = engine if engine is not None else PreviewEngine()
    local_engine.clear()
    local_engine.cancel = cancel
    calls_before = int(batch_budget.attempts)
    def _capture_loaded_state(loaded_state: Any) -> None:
        nonlocal item_lits
        item_lits = _batch_forbidden_literals(item.source_path, config.output_dir, export_path, project_path, loaded_state)

    try:
        store, photo = _load_item_into_store(item, local_engine, config, cancel, on_state=_capture_loaded_state)
        state = store.current
        assert state is not None
        item_lits = _batch_forbidden_literals(item.source_path, config.output_dir, export_path, project_path, state)
        before = store.before_last_edit()
        question = config.goal.strip() or DEFAULT_BATCH_AUTO_QUESTION
        request = local_engine.coach_request(state, before, store.project_events(), question)

        cfg = adapter.config
        run_budget = resolve_run_budget(
            cfg.protocol,
            turn_policy=config.turn_policy,
            custom_max_turns=config.custom_max_turns if config.turn_policy == "custom" else None,
            custom_max_trials=config.custom_max_trials if config.turn_policy == "custom" else None,
            timeout_seconds=min(float(cfg.timeout_seconds), float(config.per_photo_timeout_seconds)),
            retouch_mode="full_retouch",
            verify_before_finalize=True,
        )
        run_budget = replace(
            run_budget,
            max_wall_seconds=min(float(run_budget.max_wall_seconds), float(config.per_photo_timeout_seconds)),
        )

        # Ensure cloud batch budget can cover at least 1 call before starting.
        if batch_budget.blocked_reason is not None:
            return BatchItemResult(
                item.source_path,
                item.kind,
                "budget_stopped",
                error=sanitize_batch_text(str(batch_budget.blocked_reason), forbidden_literals=item_lits),
                elapsed_seconds=round(time.monotonic() - started, 3),
            )

        progress = AgentProgress(run_budget.max_llm_turns)
        if on_turn_progress is not None:
            orig_set_step = progress.set_agent_step

            def _wrapped_step(turn: int, max_turns: int, label: str, *, detail: str = "") -> None:
                orig_set_step(turn, max_turns, label, detail=detail)
                try:
                    on_turn_progress(turn, max_turns, label)
                except Exception:
                    pass

            progress.set_agent_step = _wrapped_step  # type: ignore[method-assign]

        runtime = AgentRuntime(
            adapter,
            build_default_tool_registry(),
            run_budget=run_budget,
            session_budget=batch_budget,
            playbook=playbook,
            style_memory_snippet=style_memory_snippet,
            style_profile=style_profile,
            compactor=compact_conversation,
        )
        def _inspect_cfa(x_norm: float = 0.5, y_norm: float = 0.5, patch_px: int = 64) -> dict[str, Any]:
            if cancel.is_set():
                raise CancelledError()
            return local_engine.inspect_raw_headroom(state, x_norm, y_norm, patch_px)

        run_res: AgentRunResult = runtime.run(
            request,
            state=state,
            include_before=config.include_before,
            render_trial=lambda values: local_engine.render_trial_values(
                state, values, source_size=request.source_size, cancel=cancel
            ),
            render_crop_100pct=lambda x, y, size_px=512, apply_current_edits=True: local_engine.inspect_region_100pct(
                state, x, y, size_px, apply_current_edits=apply_current_edits, cancel=cancel
            ),
            inspect_cfa=_inspect_cfa,
            cancel=cancel,
            progress=progress,
        )
    except CancelledError:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "cancelled",
            turns_used=max(0, int(batch_budget.attempts) - calls_before),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    except BudgetExceeded as exc:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "budget_stopped",
            turns_used=max(0, int(batch_budget.attempts) - calls_before),
            error=sanitize_batch_text(str(exc), forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    except ApiError as exc:
        item_turns = max(0, int(batch_budget.attempts) - calls_before)
        if exc.code == "cancelled":
            return BatchItemResult(
                item.source_path,
                item.kind,
                "cancelled",
                turns_used=item_turns,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
        if isinstance(exc.__cause__, BudgetExceeded):
            reason_txt = str(exc.__cause__)
            return BatchItemResult(
                item.source_path,
                item.kind,
                "budget_stopped",
                turns_used=item_turns,
                error=sanitize_batch_text(reason_txt, forbidden_literals=item_lits),
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
        return BatchItemResult(
            item.source_path,
            item.kind,
            "failed",
            turns_used=item_turns,
            error=sanitize_batch_text(str(exc), forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    except Exception as exc:
        return BatchItemResult(
            item.source_path,
            item.kind,
            "failed",
            turns_used=max(0, int(batch_budget.attempts) - calls_before),
            error=sanitize_batch_text(str(exc), forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    finally:
        local_engine.clear()

    fb: CoachFeedback = run_res.feedback
    plan = fb.agent_plan
    decision = plan.decision if plan is not None else "recommend"
    report = fb.agent_report
    clean_evidence = _sanitize_evidence_breakdown(fb.evidence_breakdown, forbidden_literals=item_lits)
    best_cand = None
    if run_res.trial_ledger:
        valid_scores = [float(t["score"]["total"]) for t in run_res.trial_ledger if t.get("can_apply") and isinstance(t.get("score"), dict)]
        best_cand = max(valid_scores) if valid_scores else None

    budget_aborted = any(s.node == "abort" and s.name == "budget_exhausted" for s in run_res.spans)
    if budget_aborted:
        reason_txt = run_res.aborted_reason or str(batch_budget.blocked_reason or "Batch budget limit reached.")
        return BatchItemResult(
            item.source_path,
            item.kind,
            "budget_stopped",
            turns_used=run_res.turns_used,
            trial_renders_used=run_res.trial_renders_used,
            score=best_cand,
            summary=sanitize_batch_text(fb.main_change or "", forbidden_literals=item_lits),
            error=sanitize_batch_text(reason_txt, forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
            evidence_breakdown=clean_evidence,
        )

    # Anti-Overconfidence Batch Save Gate:
    # 1. Verified 'stop' (already balanced, no edits needed) -> save as unchanged_verified.
    if decision == "stop" and not fb.actions and not fb.action_notice and not run_res.aborted_reason:
        try:
            _export_and_save_dual(store, export_path, project_path, config, cancel, decode_raw_fn=decode_raw_fn)
        except CancelledError:
            return BatchItemResult(
                item.source_path, item.kind, "cancelled",
                turns_used=run_res.turns_used, trial_renders_used=run_res.trial_renders_used,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
        except Exception as exc:
            return BatchItemResult(
                item.source_path, item.kind, "failed",
                turns_used=run_res.turns_used, trial_renders_used=run_res.trial_renders_used,
                error=sanitize_batch_text(f"Save failed: {exc}", forbidden_literals=item_lits),
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
        return BatchItemResult(
            item.source_path,
            item.kind,
            "unchanged_verified",
            export_path=export_path,
            project_path=project_path,
            turns_used=run_res.turns_used,
            trial_renders_used=run_res.trial_renders_used,
            score=best_cand,
            summary=sanitize_batch_text(
                fb.next_step_or_stop or "Verified balanced; saved unchanged.",
                forbidden_literals=item_lits,
            ),
            elapsed_seconds=round(time.monotonic() - started, 3),
            evidence_breakdown=clean_evidence,
        )

    # 2. Verified recommendation -> require at least one live passing trial render and no mid-run abort.
    has_passing_trial = (
        any(bool(t.get("can_apply")) for t in run_res.trial_ledger)
        if run_res.trial_ledger
        else True
    )
    verified_apply = (
        bool(fb.actions)
        and decision == "recommend"
        and not fb.action_notice
        and not run_res.aborted_reason
        and run_res.trial_renders_used >= 1
        and has_passing_trial
        and report is not None
        and bool(report.can_apply)
        and report.trial_preview is not None
    )
    if not verified_apply:
        if fb.action_notice:
            reason = fb.action_notice
        elif run_res.aborted_reason:
            reason = f"Run stopped before final verification: {run_res.aborted_reason}"
        elif run_res.trial_renders_used < 1 and bool(fb.actions) and decision == "recommend":
            reason = "Agent did not verify the edit with propose_and_preview_trial during execution."
        elif report is None or not report.can_apply or report.trial_preview is None or not has_passing_trial:
            reason = "Proposal was blocked or not visually verified by a passing trial render."
        else:
            reason = f"Coach returned decision='{decision}' requiring manual review."
        return BatchItemResult(
            item.source_path,
            item.kind,
            "needs_review",
            turns_used=run_res.turns_used,
            trial_renders_used=run_res.trial_renders_used,
            score=best_cand,
            summary=sanitize_batch_text(fb.main_change or "", forbidden_literals=item_lits),
            error=sanitize_batch_text(reason, forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
            evidence_breakdown=clean_evidence,
        )

    try:
        _apply_verified_action_to_store(store, fb.actions[0])
        _export_and_save_dual(store, export_path, project_path, config, cancel, decode_raw_fn=decode_raw_fn)
    except CancelledError:
        return BatchItemResult(
            item.source_path, item.kind, "cancelled",
            turns_used=run_res.turns_used, trial_renders_used=run_res.trial_renders_used,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    except Exception as exc:
        return BatchItemResult(
            item.source_path, item.kind, "failed",
            turns_used=run_res.turns_used, trial_renders_used=run_res.trial_renders_used,
            error=sanitize_batch_text(f"Apply/save failed: {exc}", forbidden_literals=item_lits),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
    return BatchItemResult(
        item.source_path,
        item.kind,
        "retouched",
        export_path=export_path,
        project_path=project_path,
        turns_used=run_res.turns_used,
        trial_renders_used=run_res.trial_renders_used,
        score=best_cand,
        summary=sanitize_batch_text(fb.actions[0].label or fb.main_change, forbidden_literals=item_lits),
        elapsed_seconds=round(time.monotonic() - started, 3),
        evidence_breakdown=clean_evidence,
    )


class BatchRetouchRunner:
    """Sequential, pauseable, cancellable batch runner with strict per-photo memory cleanup."""

    def __init__(
        self,
        items: Sequence[BatchItemInput],
        config: BatchConfig,
        adapter: ApiCoach,
        *,
        playbook: PlaybookRAG | None = None,
        style_memory_snippet: str = "",
        style_profile: dict[str, Any] | None = None,
        batch_budget: SessionBudget | None = None,
    ) -> None:
        self.items = tuple(items)
        self.config = config
        self.adapter = adapter
        self.playbook = playbook
        self.style_memory_snippet = style_memory_snippet
        self.style_profile = style_profile
        self.budget = batch_budget if batch_budget is not None else build_batch_session_budget(config, adapter.config)
        self.cancel_event = threading.Event()
        self._unpaused = threading.Event()
        self._unpaused.set()

    def pause(self) -> None:
        self._unpaused.clear()

    def resume(self) -> None:
        self._unpaused.set()

    @property
    def is_paused(self) -> bool:
        return not self._unpaused.is_set()

    def cancel(self) -> None:
        self.cancel_event.set()
        self._unpaused.set()

    def run(
        self,
        *,
        on_item_start: Callable[[int, BatchItemInput], None] | None = None,
        on_item_done: Callable[[int, BatchItemResult], None] | None = None,
        on_turn_progress: Callable[[int, int, int, str], None] | None = None,
        engine_factory: Callable[[], Any] | None = None,
        decode_raw_fn: Callable[..., Any] | None = None,
    ) -> BatchRunSummary:
        started = time.monotonic()
        results: list[BatchItemResult] = []
        aborted_reason = ""
        engine = engine_factory() if engine_factory is not None else None
        runner_lits = _batch_forbidden_literals(
            self.config.output_dir,
            *(item.source_path for item in self.items),
        )
        for idx, item in enumerate(self.items):
            while not self._unpaused.is_set():
                if self.cancel_event.is_set():
                    break
                time.sleep(0.05)
            if self.cancel_event.is_set():
                aborted_reason = "cancelled"
                res = BatchItemResult(item.source_path, item.kind, "cancelled")
                results.append(res)
                if on_item_done is not None:
                    on_item_done(idx, res)
                continue
            if self.budget.blocked_reason is not None:
                aborted_reason = sanitize_batch_text(
                    str(self.budget.blocked_reason),
                    forbidden_literals=runner_lits,
                )
                res = BatchItemResult(item.source_path, item.kind, "budget_stopped", error=aborted_reason)
                results.append(res)
                if on_item_done is not None:
                    on_item_done(idx, res)
                continue
            if on_item_start is not None:
                on_item_start(idx, item)
            res = process_single_batch_item(
                item,
                self.config,
                self.adapter,
                self.budget,
                engine=engine,
                playbook=self.playbook,
                style_memory_snippet=self.style_memory_snippet,
                style_profile=self.style_profile,
                cancel=self.cancel_event,
                on_turn_progress=(
                    (lambda t, mt, lbl, i=idx: on_turn_progress(i, t, mt, lbl))
                    if on_turn_progress is not None
                    else None
                ),
                decode_raw_fn=decode_raw_fn,
            )
            results.append(res)
            if on_item_done is not None:
                on_item_done(idx, res)
            if res.status == "budget_stopped":
                aborted_reason = sanitize_batch_text(
                    res.error or "Batch budget limit reached.",
                    forbidden_literals=runner_lits,
                )
            elif res.status == "cancelled":
                aborted_reason = "cancelled"
        return BatchRunSummary(
            results=tuple(results),
            total_calls=self.budget.attempts,
            aborted_reason=aborted_reason,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )

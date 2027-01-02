"""Single-photo editor. Serial image work, coalesced previews and protected user operations."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
from dataclasses import dataclass, field, replace
from functools import partial
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
import sys
import time
import threading
import weakref
from concurrent.futures import CancelledError
import numpy as np
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, QSignalBlocker
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QMainWindow, QMessageBox, QWidget, QDialog,
)

from . import __version__
from .imaging import (CameraPreviewResult, DecodedCache, ExportOptions, RawOptions,
                      align_preview_to_composition, decode_raw, export_image,
                      export_target_size, extract_camera_preview, probe_raw_oriented_size,
                      quantize_srgb, render_srgb)
from .models import ProbeState, ProbeStore
from .state import EditValues
from .lens import LensCorrections, apply_chromatic_aberration, apply_vignetting
from .detail import DetailControls
from .edit_controls import EditSlider
from .adjustments import render_edit, render_photo, required_halo
from .composition import Composition, output_size, sample_composition
from .composition_ui import CompositionDialog
from .histogram import histogram_from_pixels, sampled_histogram
from .project import capture_project, write_project, read_project, SourceMissing
from .snapshots import EditSnapshot
from .coach import MockCoach, CoachFeedback, build_request
from .coach_agent import check_trial, evaluate_trial_candidate
from .agent_memory import (PlaybookRAG, SessionWorkingMemory, StyleMemoryStore,
                           TurnSummary, classify_scene_tag, compact_conversation)
from .agent_runtime import (
    AgentProgress, AgentRunResult, AgentRuntime, RunBudget,
    agent_request_context, auto_turn_limit_for_protocol, resolve_run_budget,
)
from .agent_tools import build_default_tool_registry
from .telemetry import TraceStore, export_otel_spans, forbidden_trace_literals, sanitize_trace_value
from .devmode import dev_mode_enabled
from .auto_coach import AutoCoachSchedule
from .api_coach import ApiCoach, ApiError, ApiResult, TransportProgress, TRANSPORT_STAGES
from .budget import BudgetExceeded, SessionBudget
from .coach_ui import ApiSettingsDialog, SendReviewDialog, TextProbeReviewDialog, budget_text, transport_stage_label
from .coach_view import (
    _extract_abort_info,
    build_budget_shortfall_notice,
    build_single_photo_error_notice,
    format_live_agent_step,
    usage_summary,
)
from .i18n import localize_budget_reason
from .settings import (SettingsStore, SettingsError, DEFAULT_PANEL_STATES, DEFAULT_AGENT_PREFERENCES,
                       resolve_api_key, credential_target)
from .presets import (EditPreset, PresetError, PresetImportResult, PresetStore, apply_preset_values,
                      create_preset, delete_preset, export_preset_bundle, find_preset,
                      format_preset_error, is_builtin_preset_id, localize_preset_name,
                      merge_imported_presets, preset_display_name, read_preset_bundle, rename_preset)
from .connections import ConnectionStore, settings_for, ConnectionBook, infer_provider, connection_from_settings
from .model_catalog import (ModelCatalogStore, classify_model, capability_evidence, CatalogError,
                            DEFAULT_CURATED, KNOWN_VISION_MODELS, is_ui_selectable_model)
from .credentials import default_credential_store
from .local_ai_controller import LocalAIController, local_status_texts
from .platform_support import native_shortcut_text
from .shortcuts import register_window_shortcuts, show_shortcuts_help
from .text_probe import run_text_probe, TextProbeResult
from .white_balance import balance_coordinates, balance_gains, sample_white_balance, inspect_sensor_headroom
from .preview import (reduce_linear, oriented_size, DetailRequest, render_region,
                      LINEAR_CACHE_BYTES, SMALL_RESERVE_BYTES)
from .detail_cache import DetailGeometryCache
from .render_timing import StageTimer, timed
from .scratch import Scratch
from .gradients import RenderGeometry, OverlaySpec, overlay_pixels, perceptual_luma_guide
from .spots import apply_spots, prepare_spots
from .safe_io import atomic_write, is_supported_raw_suffix, sha256_file, validate_destination


class TaskSignals(QObject):
    done = Signal(object, object)


class Worker(QRunnable):
    def __init__(self, function: Callable) -> None:
        super().__init__()
        self.function = function
        self.signals = TaskSignals()

    def run(self) -> None:
        try:
            result = self.function()
        except Exception as error:
            self.signals.done.emit(None, error)
        else:
            self.signals.done.emit(result, None)


@dataclass
class Job:
    kind: str
    generation: int
    function: Callable
    snapshot: ProbeState | None = None
    coach_token: int = 0
    view_request: DetailRequest | None = None
    automatic: bool = False
    cancel: threading.Event | None = None
    # Local diagnostics only: intent creation -> worker start, and per-stage
    # worker totals for image jobs. Never part of a project or coach payload.
    queued_at: float = field(default_factory=time.perf_counter)
    timing: dict | None = None
    overlay: OverlaySpec | None = None
    overlay_generation: int = 0
    coach_request: object | None = None
    compare_key: tuple | None = None
    trial_feedback: weakref.ReferenceType | None = None
    trial_subset_ids: tuple[str, ...] = ()
    trial_index: int | None = None
    trial_source: str = ""
    project_snapshots: tuple[EditSnapshot, ...] | None = None


TIMED_JOB_KINDS = ("preview", "detail", "adjusting")
ADJUSTING_MAX_EDGE = 960
PREVIEW_CACHE_MAX_ENTRIES = 3
PREVIEW_CACHE_MAX_BYTES = 16 * 1024 * 1024
HISTOGRAM_CACHE_MAX_ENTRIES = 4
HISTORY_ROW_LIMIT = 100
_DEFAULT_SAMPLED_HISTOGRAM = sampled_histogram


DEFAULT_BASELINE_RENDERING = "natural_v1"
COMPARE_REFERENCE_MODES = ("camera_as_shot", "raw_baseline")


def baseline_render_spec(state: ProbeState, *, uncropped: bool = False) -> tuple[RawOptions, EditValues]:
    """Return strictly isolated RAW initial development (never polluted by live edits).

    - Uses camera white balance and fixed DEFAULT_BASELINE_RENDERING ('natural_v1') with neutral edits.
    - When uncropped is False (default), keeps current crop/angle/distortion for aligned comparison.
    - When uncropped is True, restores full uncropped framing and zero distortion.
    """
    return (
        RawOptions(),
        EditValues(
            base_rendering=DEFAULT_BASELINE_RENDERING,
            composition=Composition() if uncropped else state.composition,
            lens_corrections=LensCorrections() if uncropped else LensCorrections(state.lens_corrections.distortion),
        ),
    )


def snapshot_render_spec(state: ProbeState, snapshot) -> tuple[RawOptions, EditValues]:
    """Return aligned EditSnapshot (RawOptions, EditValues) keeping current crop, angle, and distortion."""
    snap = snapshot.values
    if (
        snap.composition != state.composition
        or snap.lens_corrections.distortion != state.lens_corrections.distortion
    ):
        snap = replace(
            snap,
            composition=state.composition,
            lens_corrections=replace(
                snap.lens_corrections,
                distortion=state.lens_corrections.distortion,
            ),
        )
    return snap.raw_options, snap


def comparison_reference_spec(
    state: ProbeState, snapshot=None, *, uncropped: bool = False
) -> tuple[RawOptions, EditValues]:
    """Return aligned reference (RawOptions, EditValues) for Baseline or a saved snapshot."""
    if snapshot is not None:
        return snapshot_render_spec(state, snapshot)
    return baseline_render_spec(state, uncropped=uncropped)


def display_render_spec(state: ProbeState, *, uncropped: bool = False) -> tuple[RawOptions, EditValues]:
    """Return the (RawOptions, EditValues) pair to render on canvas without altering state.values.

    - Baseline comparison uses isolated RAW initial development (never inheriting edited base_rendering),
      aligning crop/angle/distortion unless uncropped=True.
    - Snapshot A/B comparison keeps the snapshot's tone/color/detail/local masks while
      aligning crop/angle and distortion to the active viewport geometry so pan/zoom stay intact.
    """
    if state.compare_baseline:
        return baseline_render_spec(state, uncropped=uncropped)
    if state.compare_snapshot is not None:
        return snapshot_render_spec(state, state.compare_snapshot)
    return state.raw_options, state.values


def _estimate_flat_patch_noise(luma: np.ndarray) -> float:
    """Estimate local high-frequency noise std on flat interior pixels via Immerkaer's 3x3 stencil."""
    if luma.ndim != 2 or luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    kernel = (
        luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2] + 4.0 * luma[1:-1, 1:-1] - 2.0 * luma[1:-1, 2:]
        + luma[2:, :-2] - 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
    )
    col_avg = (luma[:-2, :] + luma[1:-1, :] + luma[2:, :]) / 3.0
    dx = np.maximum(
        np.abs(col_avg[:, 2:] - col_avg[:, 1:-1]),
        np.abs(col_avg[:, 1:-1] - col_avg[:, :-2]),
    )
    row_avg = (luma[:, :-2] + luma[:, 1:-1] + luma[:, 2:]) / 3.0
    dy = np.maximum(
        np.abs(row_avg[2:, :] - row_avg[1:-1, :]),
        np.abs(row_avg[1:-1, :] - row_avg[:-2, :]),
    )
    grad = dx + dy
    flat_mask = grad <= np.percentile(grad, 10)
    abs_k = np.abs(kernel[flat_mask]) if np.any(flat_mask) else np.abs(kernel)
    return float(math.sqrt(math.pi * 0.5) * float(np.mean(abs_k, dtype=np.float64)) / 6.0)


class PreviewEngine:
    """Used exclusively by the serial worker; never decode for an EV change."""
    def __init__(self) -> None:
        self.cancel = None
        self.timer = None
        self.overlay_spec = None
        self.cache = DecodedCache(max_entries=3, max_bytes=LINEAR_CACHE_BYTES - SMALL_RESERVE_BYTES)
        self._geometry = DetailGeometryCache()
        self._small_key = None
        self._small = None
        self._histogram_key = None
        self._histogram = None
        self._histogram_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._preview_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._detail_provenance: dict[
            tuple, tuple[tuple[int, int], int, weakref.ReferenceType, weakref.ReferenceType]
        ] = {}
        self.preview_cache_hits = 0
        self.histogram_reuse_hits = 0
        self._adjusting_key = None
        self._adjusting_pixels = None
        self._camera_preview_key = None
        self._camera_preview: CameraPreviewResult | None = None

    def clear(self) -> None:
        self._adjusting_key = None
        self._adjusting_pixels = None
        self._camera_preview_key = None
        self._camera_preview = None
        self._geometry.clear()
        self.cache.clear()
        self._small_key = None
        self._small = None
        self._histogram_key = None
        self._histogram = None
        self._histogram_cache.clear()
        self._preview_cache.clear()
        self._detail_provenance.clear()

    @property
    def retained_bytes(self) -> int:
        """All retained linear buffers; excludes temporary render allocations."""
        return (self.cache.retained_bytes + self._geometry.retained_bytes
                + (0 if self._small is None else self._small.nbytes)
                + (0 if self._adjusting_pixels is None else self._adjusting_pixels.nbytes))

    @property
    def preview_cache_bytes(self) -> int:
        """Total bytes retained in the bounded display-preview reuse cache."""
        return sum(arr.nbytes for arr in self._preview_cache.values())

    def _clear_derived(self):
        self._geometry.clear()
        self._adjusting_pixels = None
        self._adjusting_key = None

    def _check_cancel(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise CancelledError()

    def _cache_get(self, path: Path, options: RawOptions, *, half_size: bool = True,
                   expected_bytes: int = 0, before_decode=None):
        self._check_cancel()
        kwargs: dict = {"half_size": half_size, "before_decode": before_decode}
        if expected_bytes or isinstance(expected_bytes, bool):
            kwargs["expected_bytes"] = expected_bytes
        if (
            self.cancel is not None
            and isinstance(self.cache, DecodedCache)
            and "get" not in self.cache.__dict__
        ):
            kwargs["cancel"] = self.cancel
        return self.cache.get(path, options, **kwargs)

    @staticmethod
    def _photo_source_size(photo) -> tuple[int, int]:
        meta = photo.metadata
        if meta.get("half_size") is False and "output_size" in meta:
            out = meta["output_size"]
            return int(out[0]), int(out[1])
        if "visible_size" in meta:
            return oriented_size(meta)
        return int(photo.linear_rgb.shape[1]), int(photo.linear_rgb.shape[0])

    def _preview_cache_key(self, photo, values: EditValues) -> tuple:
        return (
            photo.metadata["sha256"],
            photo.options,
            self._photo_source_size(photo),
            replace(values, goal=""),
        )

    def _remember_preview(self, photo, values: EditValues, pixels: np.ndarray, *, prefer_larger: bool = True) -> None:
        if (
            not isinstance(pixels, np.ndarray)
            or pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[2] != 3
        ):
            return
        photo_id = photo.metadata["sha256"]
        for old_key in list(self._preview_cache):
            if old_key[0] != photo_id:
                del self._preview_cache[old_key]
                self._detail_provenance.pop(old_key, None)
        if pixels.nbytes > PREVIEW_CACHE_MAX_BYTES:
            return
        key = self._preview_cache_key(photo, values)
        if prefer_larger and key in self._preview_cache:
            existing = self._preview_cache[key]
            if existing.shape[0] >= pixels.shape[0] and existing.shape[1] >= pixels.shape[1]:
                self._preview_cache.move_to_end(key)
                return
        stored = pixels if not pixels.flags.writeable else pixels.copy()
        stored.setflags(write=False)
        self._preview_cache[key] = stored
        self._detail_provenance.pop(key, None)
        self._preview_cache.move_to_end(key)
        while self._preview_cache and (
            len(self._preview_cache) > PREVIEW_CACHE_MAX_ENTRIES
            or self.preview_cache_bytes > PREVIEW_CACHE_MAX_BYTES
        ):
            evicted_key, _ = self._preview_cache.popitem(last=False)
            self._detail_provenance.pop(evicted_key, None)

    def _cached_detail_frame(self, photo, values: EditValues, request: DetailRequest) -> np.ndarray | None:
        if (
            photo.half_size
            or type(request.step) is not int
            or request.step < 1
            or request.rect != (0, 0, *request.full_size)
            or output_size((photo.linear_rgb.shape[1], photo.linear_rgb.shape[0]), values.composition) != request.full_size
        ):
            return None
        key = self._preview_cache_key(photo, values)
        prov = self._detail_provenance.get(key)
        cached = self._preview_cache.get(key)
        if prov is None or cached is None:
            return None
        full_size, step, src_ref, px_ref = prov
        if (
            full_size != request.full_size
            or step != request.step
            or src_ref() is not photo.linear_rgb
            or px_ref() is not cached
            or cached.dtype != np.uint8
            or cached.flags.writeable
            or cached.shape != (math.ceil(request.full_size[1] / step), math.ceil(request.full_size[0] / step), 3)
        ):
            return None
        self._preview_cache.move_to_end(key)
        return cached

    def _record_detail_provenance(
        self, photo, values: EditValues, request: DetailRequest, pixels: np.ndarray
    ) -> None:
        if photo.half_size or type(request.step) is not int or request.step < 1:
            return
        key = self._preview_cache_key(photo, values)
        if self._preview_cache.get(key) is pixels:
            self._detail_provenance[key] = (
                request.full_size,
                request.step,
                weakref.ref(photo.linear_rgb),
                weakref.ref(pixels),
            )

    def _histogram_cache_key(
        self,
        photo_id: str,
        options: RawOptions,
        half_size: bool,
        values: EditValues,
        histogram_source: str = "pipeline",
    ) -> tuple:
        if histogram_source == "pipeline":
            return (photo_id, options, half_size, replace(values, goal=""), histogram_source)
        return (photo_id, values.composition, values.lens_corrections.distortion, histogram_source)

    def _display_metadata(
        self,
        photo,
        values,
        *,
        full_pixels: np.ndarray | None = None,
        full_pixels_supplier: Callable[[], np.ndarray | None] | None = None,
        histogram_source: str = "pipeline",
    ):
        self._check_cancel()
        photo_id = photo.metadata["sha256"]
        key = self._histogram_cache_key(photo_id, photo.options, photo.half_size, values, histogram_source)
        if key in self._histogram_cache:
            self._histogram_cache.move_to_end(key)
            self._histogram = self._histogram_cache[key]
            self._histogram_key = key
            self.histogram_reuse_hits += 1
            return dict(photo.metadata, display_histogram=self._histogram)
        if full_pixels is None and full_pixels_supplier is not None:
            full_pixels = full_pixels_supplier()
        if full_pixels is not None:
            hist = histogram_from_pixels(full_pixels, max_edge=512, timer=self.timer)
            self.histogram_reuse_hits += 1
        elif histogram_source != "pipeline":
            return dict(photo.metadata)
        else:
            with timed(self.timer, "histogram"):
                options: dict = {} if not (
                    any(g.active for g in values.local_gradients)
                    or any(s.active for s in values.spots)
                    or values.lens_corrections != LensCorrections()
                ) else {
                    "source_size": (photo.linear_rgb.shape[1], photo.linear_rgb.shape[0])
                    if not photo.half_size else oriented_size(photo.metadata)
                }
                if self.cancel is not None and sampled_histogram is _DEFAULT_SAMPLED_HISTOGRAM:
                    options["cancel"] = self.cancel
                hist = sampled_histogram(photo.linear_rgb, values, **options)
        for old_key in list(self._histogram_cache):
            if old_key[0] != photo_id:
                del self._histogram_cache[old_key]
        self._histogram_cache[key] = hist
        self._histogram_cache.move_to_end(key)
        while len(self._histogram_cache) > HISTOGRAM_CACHE_MAX_ENTRIES:
            self._histogram_cache.popitem(last=False)
        self._histogram = hist
        self._histogram_key = key
        return dict(photo.metadata, display_histogram=self._histogram)

    def photo(self, path: Path, options: RawOptions):
        self._check_cancel()
        self._geometry.clear()
        photo = self._cache_get(path, options, half_size=True, before_decode=self._clear_derived)
        self._check_cancel()
        if self._adjusting_key and self._adjusting_key[:2] != (photo.metadata["sha256"], options):
            self._clear_derived()
        key = (photo.metadata["sha256"], options)
        if key != self._small_key:
            self._small = reduce_linear(photo.linear_rgb)
            if self._small is photo.linear_rgb:
                self._small = self._small.copy()
                self._small.setflags(write=False)
            self._small_key = key
        if self.retained_bytes > LINEAR_CACHE_BYTES and self._adjusting_pixels is not None:
            self._adjusting_pixels = None
            self._adjusting_key = None
        self.cache.trim_to(max(0, LINEAR_CACHE_BYTES - self._small.nbytes -
                          (0 if self._adjusting_pixels is None else self._adjusting_pixels.nbytes)))
        return photo, self._small

    def load(self, path: Path):
        self._check_cancel()
        self.clear()
        photo, small = self.photo(path, RawOptions())
        values = EditValues(base_rendering="natural_v1")
        pixels = quantize_srgb(render_edit(small, values, cancel=self.cancel))
        pixels.setflags(write=False)
        self._remember_preview(photo, values, pixels)
        return replace(photo, metadata=self._display_metadata(photo, values, full_pixels=pixels)), pixels

    def camera_preview(self, state: ProbeState, *, photo=None) -> CameraPreviewResult:
        """Extract and cache the read-only camera embedded JPEG/bitmap preview for state."""
        self._check_cancel()
        key = (state.photo_id, state.source_path)
        if self._camera_preview_key == key and self._camera_preview is not None:
            return self._camera_preview
        expected_size = None
        orientation_flip = None
        loaded = photo or self.cache.peek_loaded(state.photo_id, RawOptions())
        if loaded is not None:
            meta = loaded.metadata
            if "visible_size" in meta:
                expected_size = oriented_size(meta)
            if "orientation_flip" in meta:
                orientation_flip = int(meta["orientation_flip"])
        result = extract_camera_preview(
            state.source_path,
            expected_photo_id=state.photo_id,
            expected_size=expected_size,
            orientation_flip=orientation_flip,
            cancel=self.cancel,
        )
        self._camera_preview_key = key
        self._camera_preview = result
        return result

    def _render_camera_as_shot(
        self,
        state: ProbeState,
        *,
        uncropped: bool = False,
        request: DetailRequest | None = None,
        photo=None,
    ) -> tuple[np.ndarray, float, dict] | None:
        started = time.perf_counter()
        cam = self.camera_preview(state, photo=photo)
        if cam.pixels is None:
            return None
        comp = Composition() if uncropped else state.composition
        dist = 0.0 if uncropped else state.lens_corrections.distortion
        if request is not None and not uncropped:
            l, t, r, b = request.rect
            step = max(1, int(request.step))
            tw = max(1, int(math.ceil((r - l) / step)))
            th = max(1, int(math.ceil((b - t) / step)))
            src_size = request.source_size or request.full_size
            pixels = align_preview_to_composition(
                cam.pixels,
                comp,
                source_size=src_size,
                rect=request.rect,
                target_size=(tw, th),
                distortion=dist,
            )
        else:
            src_size = None
            loaded = photo or self.cache.peek_loaded(state.photo_id, RawOptions())
            if loaded is not None and "visible_size" in loaded.metadata:
                src_size = oriented_size(loaded.metadata)
            if comp == Composition() and not dist:
                pixels = cam.pixels
            else:
                out_w, out_h = output_size((cam.pixels.shape[1], cam.pixels.shape[0]), comp)
                pixels = align_preview_to_composition(
                    cam.pixels,
                    comp,
                    source_size=src_size or (cam.pixels.shape[1], cam.pixels.shape[0]),
                    target_size=(out_w, out_h),
                    distortion=dist,
                )
        info = {
            "compare_source": cam.source_kind,
            "compare_fallback_reason": "",
            "compare_uncropped": bool(uncropped),
        }
        return pixels, time.perf_counter() - started, info

    def render(self, state: ProbeState, *, compare_ref_mode: str = "raw_baseline", compare_uncropped: bool = False):
        self._check_cancel()
        options, values = display_render_spec(state, uncropped=compare_uncropped)
        compare_info: dict | None = None
        if state.compare_baseline and compare_ref_mode == "camera_as_shot":
            photo = self._cache_get(
                state.source_path, RawOptions(), half_size=True, before_decode=self._clear_derived
            )
            if photo.metadata["sha256"] != state.photo_id:
                raise RuntimeError("The source file has changed. Reopen the photo.")
            cam_rendered = self._render_camera_as_shot(state, uncropped=compare_uncropped, photo=photo)
            if cam_rendered is not None:
                pixels, elapsed, info = cam_rendered
                metadata = self._display_metadata(
                    photo, values, full_pixels=pixels, histogram_source=info["compare_source"]
                )
                metadata.update(info)
                return pixels, elapsed, metadata
            cam = self.camera_preview(state, photo=photo)
            compare_info = {
                "compare_source": "raw_baseline_fallback",
                "compare_fallback_reason": cam.fallback_reason or "missing_thumbnail",
                "compare_uncropped": bool(compare_uncropped),
            }
        elif state.compare_baseline:
            compare_info = {
                "compare_source": "raw_baseline",
                "compare_fallback_reason": "",
                "compare_uncropped": bool(compare_uncropped),
            }
        if values.detail.active:
            # A half-size decode changes the radius/noise represented by detail
            # controls. Restored projects must use the same native filters too.
            size = self._source_size(state, for_detail=True)
            full = output_size(size, values.composition)
            request = DetailRequest(0, full, (0, 0, *full),
                                    max(1, int(np.ceil(max(full) / 1600))), size)
            return self.detail(
                state, request,
                compare_ref_mode=compare_ref_mode, compare_uncropped=compare_uncropped,
            )
        photo, small = self.photo(state.source_path, options)
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source file has changed. Reopen the photo.")
        started = time.perf_counter()
        is_identity_comp = values.composition == Composition() and not values.lens_corrections.distortion
        needs_guide = self._needs_overlay_guide()
        if needs_guide and is_identity_comp:
            with timed(self.timer, "reduction"):
                small_in = reduce_linear(small, 1600)
        else:
            small_in = small
        pixels = self._render_small(photo, small_in, values, cancel=self.cancel, timer=self.timer)
        pixels.setflags(write=False)
        if not state.compare_baseline and state.compare_snapshot is None:
            self._remember_preview(photo, values, pixels)
        small_out = output_size((photo.linear_rgb.shape[1], photo.linear_rgb.shape[0]), values.composition)
        usable_for_hist = max(pixels.shape[0], pixels.shape[1]) >= min(512, max(small_out))
        metadata = self._display_metadata(photo, values, full_pixels=pixels if usable_for_hist else None)
        if compare_info is not None:
            metadata.update(compare_info)
        if self.overlay_spec is not None:
            ov_geom = RenderGeometry.full(
                oriented_size(photo.metadata),
                values.composition,
                (pixels.shape[1], pixels.shape[0]),
                values.lens_corrections.distortion,
            )
            guide_provider = (
                self._make_overlay_guide_provider(
                    values, ov_geom, small_in, is_identity_full=is_identity_comp,
                )
                if needs_guide else None
            )
            self._overlay(metadata, pixels, ov_geom, guide_provider=guide_provider)
        return pixels, time.perf_counter() - started, metadata

    def backdrop(self, state: ProbeState):
        """Render a viewport-independent full-frame backdrop strictly from already-decoded RAM cache."""
        self._check_cancel()
        options, values = display_render_spec(state)
        photo = self.cache.peek_loaded(state.photo_id, options)
        if photo is None:
            return None
        small = (
            self._small
            if self._small is not None and self._small_key == (state.photo_id, options)
            else reduce_linear(photo.linear_rgb)
        )
        if values.detail.active:
            values = replace(values, detail=DetailControls())
        pixels = self._render_small(photo, small, values, cancel=self.cancel, timer=None)
        return pixels, output_size(oriented_size(photo.metadata), values.composition)

    def render_reference(
        self,
        state: ProbeState,
        ref_snapshot=None,
        request: DetailRequest | None = None,
        *,
        ref_mode: str = "raw_baseline",
        uncropped: bool = False,
    ):
        """Render aligned Camera As-Shot, RAW Baseline, or snapshot pixels without updating histogram."""
        self._check_cancel()
        ref_state = replace(
            state,
            compare_baseline=(ref_snapshot is None),
            compare_snapshot=ref_snapshot,
        )
        prev_overlay = self.overlay_spec
        self.overlay_spec = None
        try:
            if ref_snapshot is None and "render" not in self.__dict__ and "detail" not in self.__dict__:
                if ref_mode == "camera_as_shot":
                    cam_rendered = self._render_camera_as_shot(
                        state, uncropped=uncropped, request=request
                    )
                    if cam_rendered is not None:
                        return cam_rendered
                    cam = self.camera_preview(state)
                    fallback_info = {
                        "compare_source": "raw_baseline_fallback",
                        "compare_fallback_reason": cam.fallback_reason or "missing_thumbnail",
                        "compare_uncropped": bool(uncropped),
                    }
                else:
                    fallback_info = {
                        "compare_source": "raw_baseline",
                        "compare_fallback_reason": "",
                        "compare_uncropped": bool(uncropped),
                    }
            else:
                fallback_info = (
                    {"compare_source": "raw_baseline_fallback", "compare_fallback_reason": "mocked_renderer"}
                    if ref_snapshot is None and ref_mode == "camera_as_shot"
                    else None
                )
            if request is not None:
                if "detail" in self.__dict__:
                    pixels, elapsed, _ = self.detail(ref_state, request)
                else:
                    pixels, elapsed, _ = self.detail(
                        ref_state,
                        request,
                        include_metadata=False,
                        compare_ref_mode="raw_baseline",
                        compare_uncropped=uncropped,
                    )
                return pixels, elapsed, fallback_info
            if "render" in self.__dict__:
                pixels, elapsed, _ = self.render(ref_state)
                return pixels, elapsed, fallback_info
            options, values = comparison_reference_spec(state, ref_snapshot, uncropped=uncropped)
            if values.detail.active:
                size = self._source_size(ref_state, for_detail=True)
                full = output_size(size, values.composition)
                req = DetailRequest(
                    0,
                    full,
                    (0, 0, *full),
                    max(1, int(np.ceil(max(full) / 1600))),
                    size,
                )
                pixels, elapsed, _ = self.detail(
                    ref_state,
                    req,
                    include_metadata=False,
                    compare_ref_mode="raw_baseline",
                    compare_uncropped=uncropped,
                )
                return pixels, elapsed, fallback_info
            photo = self._cache_get(
                ref_state.source_path,
                options,
                half_size=True,
                before_decode=self._clear_derived,
            )
            if photo.metadata["sha256"] != ref_state.photo_id:
                raise RuntimeError("The source file has changed. Reopen the photo.")
            if self.retained_bytes > LINEAR_CACHE_BYTES:
                self._geometry.clear()
                if self._adjusting_pixels is not None:
                    self._adjusting_pixels = None
                    self._adjusting_key = None
                small_bytes = 0 if self._small is None else self._small.nbytes
                self.cache.trim_to(max(0, LINEAR_CACHE_BYTES - small_bytes))
            small = (
                self._small
                if self._small is not None and self._small_key == (photo.metadata["sha256"], options)
                else reduce_linear(photo.linear_rgb)
            )
            started = time.perf_counter()
            pixels = self._render_small(photo, small, values, cancel=self.cancel, timer=None)
            return pixels, time.perf_counter() - started, fallback_info
        finally:
            self.overlay_spec = prev_overlay

    def render_trial_reference(
        self,
        state: ProbeState,
        *,
        ref_mode: str = "camera_as_shot",
        max_edge: int = 768,
        cancel=None,
    ) -> tuple[np.ndarray, dict]:
        """Render a bounded reference preview (Camera As-Shot or RAW initial development) for Trial Compare."""
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        prev_cancel = self.cancel
        if cancel is not None:
            self.cancel = cancel
        try:
            if ref_mode == "camera_as_shot":
                cam_rendered = self._render_camera_as_shot(state, uncropped=False)
                if cam_rendered is not None:
                    pixels, _, info = cam_rendered
                    h, w = pixels.shape[:2]
                    if max(h, w) > max_edge:
                        scale = max_edge / float(max(h, w))
                        tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                        pixels = align_preview_to_composition(
                            pixels, Composition(), target_size=(tw, th)
                        )
                    return pixels, info
                cam = self.camera_preview(state)
                info = {
                    "compare_source": "raw_baseline_fallback",
                    "compare_fallback_reason": cam.fallback_reason or "missing_thumbnail",
                }
            else:
                info = {"compare_source": "raw_baseline", "compare_fallback_reason": ""}
            _, base_values = baseline_render_spec(state, uncropped=False)
            pixels = self.render_trial_values(state, base_values, cancel=cancel)
            return pixels, info
        finally:
            self.cancel = prev_cancel

    def _source_size(self, state, *, for_detail: bool = False):
        self._check_cancel()
        options, _ = display_render_spec(state)
        peek = getattr(self.cache, "peek_loaded", None)
        if peek is not None:
            cached = peek(state.photo_id, options)
            if cached is None:
                cached = peek(state.photo_id, None)
            if cached is not None:
                meta = cached.metadata
                if (
                    (meta.get("half_size") is False and "output_size" in meta)
                    or (meta.get("half_size") is not False and "visible_size" in meta)
                ):
                    return oriented_size(meta)
        if for_detail:
            probed = probe_raw_oriented_size(state.source_path, cancel=self.cancel)
            if probed is not None:
                return probed
            photo = self._cache_get(
                state.source_path, options, half_size=False, before_decode=self._clear_derived
            )
            if photo.metadata["sha256"] != state.photo_id:
                raise RuntimeError("The source file has changed. Reopen the photo.")
            return oriented_size(photo.metadata)
        warm = self.cache.full_identity == (state.photo_id, options)
        photo = self._cache_get(state.source_path, options, half_size=not warm, before_decode=self._clear_derived)
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source file has changed. Reopen the photo.")
        return oriented_size(photo.metadata)

    def detail(
        self,
        state: ProbeState,
        request: DetailRequest,
        *,
        include_metadata=True,
        compare_ref_mode: str = "raw_baseline",
        compare_uncropped: bool = False,
    ):
        self._check_cancel()
        options, values = display_render_spec(state, uncropped=compare_uncropped)
        compare_info: dict | None = None
        if state.compare_baseline and compare_ref_mode == "camera_as_shot":
            cam_rendered = self._render_camera_as_shot(
                state, uncropped=compare_uncropped, request=None if compare_uncropped else request
            )
            if cam_rendered is not None:
                pixels, elapsed, info = cam_rendered
                metadata = {}
                if include_metadata:
                    loaded = self.cache.peek_loaded(state.photo_id, RawOptions())
                    if loaded is not None:
                        hist_source = info["compare_source"]
                        if compare_uncropped:
                            metadata = self._display_metadata(
                                loaded, values, full_pixels=pixels, histogram_source=hist_source
                            )
                        else:
                            # Reuse the canonical whole aligned camera frame on cache miss,
                            # including reduced full-rect viewports (request.step > 1).
                            def _canonical_camera_pixels() -> np.ndarray | None:
                                full_cam = self._render_camera_as_shot(
                                    state, uncropped=False, request=None, photo=loaded
                                )
                                return None if full_cam is None else full_cam[0]

                            metadata = self._display_metadata(
                                loaded,
                                values,
                                full_pixels_supplier=_canonical_camera_pixels,
                                histogram_source=hist_source,
                            )
                metadata.update(info)
                return pixels, elapsed, metadata
            cam = self.camera_preview(state)
            compare_info = {
                "compare_source": "raw_baseline_fallback",
                "compare_fallback_reason": cam.fallback_reason or "missing_thumbnail",
                "compare_uncropped": bool(compare_uncropped),
            }
        elif state.compare_baseline:
            compare_info = {
                "compare_source": "raw_baseline",
                "compare_fallback_reason": "",
                "compare_uncropped": bool(compare_uncropped),
            }
        started = time.perf_counter()
        size = request.source_size or request.full_size
        try:
            photo = self._cache_get(state.source_path, options, half_size=False,
                                    expected_bytes=size[0] * size[1] * 12,
                                    before_decode=self._clear_derived)
        except MemoryError:
            try:
                changed = sha256_file(state.source_path) != state.photo_id
            except OSError:
                changed = False
            if changed:
                raise RuntimeError("The source file has changed. Reopen the photo.") from None
            raise
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source file has changed. Reopen the photo.")
        small_bytes = 0 if self._small is None else self._small.nbytes
        halo = required_halo(values)
        if halo > 0:
            l, t, r, b = request.rect
            geom_rect = (
                max(0, l - halo),
                max(0, t - halo),
                min(request.full_size[0], r + halo),
                min(request.full_size[1], b + halo),
            )
        else:
            geom_rect = request.rect
        if (
            self._adjusting_key is not None
            and (
                self._adjusting_key[:6] != (
                    state.photo_id, options, photo.half_size, id(photo.linear_rgb),
                    values.composition, request.full_size,
                )
                or len(self._adjusting_key) < 9
                or self._adjusting_key[8] != values.lens_corrections.distortion
            )
        ):
            self._adjusting_pixels = None
            self._adjusting_key = None
        temporary_bytes = 0 if self._adjusting_pixels is None else self._adjusting_pixels.nbytes
        geom_needed = (geom_rect[2] - geom_rect[0]) * (geom_rect[3] - geom_rect[1]) * 12
        existing_geom = self._geometry.retained_bytes
        avail_with_temp = LINEAR_CACHE_BYTES - small_bytes - photo.linear_rgb.nbytes - temporary_bytes
        if temporary_bytes and max(geom_needed, existing_geom) > avail_with_temp:
            self._adjusting_pixels = None
            self._adjusting_key = None
            temporary_bytes = 0
        cache_retained = getattr(self.cache, "retained_bytes", None)
        transient_headroom = (
            max(0, LINEAR_CACHE_BYTES - cache_retained - small_bytes - temporary_bytes)
            if isinstance(cache_retained, int) and not isinstance(cache_retained, bool)
            else None
        )
        with timed(self.timer, "geometry"):
            region = self._geometry.region(
                photo.linear_rgb, (state.photo_id, photo.options, photo.half_size),
                values.composition, geom_rect, distortion=values.lens_corrections.distortion,
                max_bytes=max(0, LINEAR_CACHE_BYTES - small_bytes - photo.linear_rgb.nbytes - temporary_bytes),
                reserve=lambda needed: self.cache.trim_to(max(0, LINEAR_CACHE_BYTES - small_bytes - needed - temporary_bytes)),
                cancel=self.cancel,
                max_transient_bytes=transient_headroom)
        if self.retained_bytes > LINEAR_CACHE_BYTES:
            if self._adjusting_pixels is not None:
                self._adjusting_pixels = None
                self._adjusting_key = None
            self.cache.trim_to(max(0, LINEAR_CACHE_BYTES - small_bytes - self._geometry.retained_bytes))
        is_full_frame = request.rect == (0, 0, *request.full_size)
        can_reuse = (
            is_full_frame
            and not state.compare_baseline
            and state.compare_snapshot is None
            and photo.options == options
        )
        pixels = self._cached_detail_frame(photo, values, request) if can_reuse else None
        if pixels is not None:
            self._check_cancel()
        else:
            pixels = render_region(
                photo.linear_rgb, values, request,
                composed_region=region,
                composed_rect=geom_rect if region is not None else None,
                cancel=self.cancel, timer=self.timer,
            )
            if can_reuse:
                self._remember_preview(photo, values, pixels)
                self._record_detail_provenance(photo, values, request, pixels)
        usable_for_hist = (
            is_full_frame
            and max(pixels.shape[0], pixels.shape[1]) >= min(512, max(request.full_size))
        )
        metadata = (
            self._display_metadata(photo, values, full_pixels=pixels if usable_for_hist else None)
            if include_metadata else {}
        )
        if compare_info is not None:
            metadata.update(compare_info)
        if self.overlay_spec is not None:
            ov_geom = RenderGeometry(
                (photo.linear_rgb.shape[1], photo.linear_rgb.shape[0]),
                values.composition,
                request.rect,
                (pixels.shape[1], pixels.shape[0]),
                values.lens_corrections.distortion,
            )
            guide_provider = self._make_overlay_guide_provider(
                values,
                ov_geom,
                photo.linear_rgb,
                composed_base=region,
                composed_rect=geom_rect if region is not None else None,
            )
            self._overlay(
                metadata,
                pixels,
                ov_geom,
                guide_provider=guide_provider,
                pad_full_rect=(request.step == 1),
            )
        return pixels, time.perf_counter() - started, metadata

    def adjusting(self, state, request):
        """Fast tonal approximation; native spatial filters before reduction."""
        self._check_cancel()
        started = time.perf_counter()
        options, values = display_render_spec(state)
        edge = ADJUSTING_MAX_EDGE if request.adjusting_edge is None else request.adjusting_edge
        if type(edge) is not int or not 160 <= edge <= 1280:
            raise ValueError("Invalid adjustment preview resolution.")
        if values.detail.active or request.native_detail:
            # Sharpening/NR operate in output-source pixels, never the reduced
            # preview grid. Coalescing and per-strip cancellation still apply.
            l, t, r, b = request.rect
            native_request = replace(request, step=max(request.step, int(np.ceil(max(r-l, b-t) / edge))))
            return self.detail(state, native_request, include_metadata=False)
        warm = self.cache.full_identity == (state.photo_id, options)
        photo = self._cache_get(state.source_path, options, half_size=not warm,
                                before_decode=self._clear_derived)
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source file has changed. Reopen the photo.")
        key = (state.photo_id, options, photo.half_size, id(photo.linear_rgb),
               values.composition, request.full_size, request.rect, edge, values.lens_corrections.distortion)
        adj_scratch = Scratch()
        if self._adjusting_key != key:
            self._adjusting_pixels = None
            self._adjusting_key = None
            l, t, r, b = request.rect
            factor = min(1., edge / max(r-l, b-t))
            width, height = max(1, round((r-l)*factor)), max(1, round((b-t)*factor))
            needed = width * height * 12
            assert needed <= 32 * 1024 * 1024
            small = 0 if self._small is None else self._small.nbytes
            if photo.linear_rgb.nbytes + small + needed > LINEAR_CACHE_BYTES:
                raise MemoryError("Adjustment preview exceeds the linear cache budget. Release the control for the final preview.")
            if photo.linear_rgb.nbytes + small + self._geometry.retained_bytes + needed > LINEAR_CACHE_BYTES:
                self._geometry.clear()
            self.cache.trim_to(LINEAR_CACHE_BYTES - small - self._geometry.retained_bytes - needed)
            pixels = np.empty((height, width, 3), np.float32)
            # Sample directly into a bounded ROI; never form a full-size temporary.
            with timed(self.timer, "geometry"):
                for top in range(0, height, 128):
                    self._check_cancel()
                    bottom = min(top+128, height)
                    rect = ((l, t+top, r, t+bottom) if factor == 1 else
                            (l, t+(b-t)*top/height, r, t+(b-t)*bottom/height))
                    pixels[top:bottom] = sample_composition(photo.linear_rgb, state.composition,
                        source_size=request.source_size, rect=rect,
                        target_size=(width, bottom-top), scratch=adj_scratch, distortion=values.lens_corrections.distortion)
            pixels.setflags(write=False)
            self._adjusting_pixels, self._adjusting_key = pixels, key
        geometry=RenderGeometry(tuple(request.source_size or request.full_size),values.composition,
                                request.rect,(self._adjusting_pixels.shape[1],self._adjusting_pixels.shape[0]),values.lens_corrections.distortion)
        rendered = render_edit(self._adjusting_pixels, values, cancel=self.cancel, timer=self.timer,
                               scratch=adj_scratch, geometry=geometry, source_linear=photo.linear_rgb)
        with timed(self.timer, "quantize"):
            pixels = quantize_srgb(rendered, scratch=adj_scratch)
        metadata={}
        guide_provider = self._make_overlay_guide_provider(
            values,
            geometry,
            photo.linear_rgb,
            composed_base=self._adjusting_pixels,
        )
        self._overlay(metadata, pixels, geometry, guide_provider=guide_provider)
        return pixels, time.perf_counter()-started, metadata

    def _needs_overlay_guide(self) -> bool:
        spec = self.overlay_spec
        return bool(
            spec is not None
            and spec.mode == "mask"
            and spec.gradient is not None
            and spec.gradient.uses_image_guide
        )

    def _make_overlay_guide_provider(
        self,
        values: EditValues,
        geometry: RenderGeometry,
        source_linear: np.ndarray,
        *,
        composed_base: np.ndarray | None = None,
        composed_rect: tuple[int, int, int, int] | None = None,
        is_identity_full: bool = False,
    ):
        """Return a strip-bounded pre-mask perceptual_luma_guide provider matching render_edit."""
        if not self._needs_overlay_guide():
            return None
        active_ca = values.lens_corrections.has_ca
        active_spots = any(s.active for s in values.spots)
        vig_ev = values.lens_corrections.vignetting_ev
        prepared_spots = (
            prepare_spots(
                values.spots,
                source_linear,
                geometry.source_size,
                ca_red=values.lens_corrections.ca_red,
                ca_blue=values.lens_corrections.ca_blue,
            )
            if active_spots else ()
        )
        scratch = Scratch()

        def _norm_rect(rect: tuple[float, float, float, float]) -> tuple:
            ints = tuple(round(v) for v in rect)
            if all(abs(v - iv) <= 1e-6 for v, iv in zip(rect, ints)):
                return ints
            return rect

        def provider(p_top: int, p_bottom: int, p_geom: RenderGeometry, p_grid):
            self._check_cancel()
            if composed_base is not None and composed_rect is None:
                sampled = composed_base[p_top:p_bottom]
            elif composed_base is not None and composed_rect is not None:
                cl, ct, cr, cb = composed_rect
                rl, rt, rr, rb = p_geom.rect
                irl, irt, irr, irb = round(rl), round(rt), round(rr), round(rb)
                if (
                    abs(rl - irl) <= 1e-6
                    and abs(rt - irt) <= 1e-6
                    and abs(rr - irr) <= 1e-6
                    and abs(rb - irb) <= 1e-6
                    and (irr - irl, irb - irt) == p_geom.target_size
                    and cl <= irl
                    and ct <= irt
                    and cr >= irr
                    and cb >= irb
                ):
                    sampled = composed_base[irt - ct : irb - ct, irl - cl : irr - cl]
                else:
                    sampled = sample_composition(
                        source_linear,
                        values.composition,
                        source_size=geometry.source_size,
                        rect=_norm_rect(p_geom.rect),
                        target_size=p_geom.target_size,
                        scratch=scratch,
                        distortion=values.lens_corrections.distortion,
                        cancel=self.cancel,
                    )
            elif is_identity_full:
                sampled = source_linear[p_top:p_bottom]
            else:
                sampled = sample_composition(
                    source_linear,
                    values.composition,
                    source_size=geometry.source_size,
                    rect=_norm_rect(p_geom.rect),
                    target_size=p_geom.target_size,
                    scratch=scratch,
                    distortion=values.lens_corrections.distortion,
                    cancel=self.cancel,
                )
            strip = sampled
            if active_ca:
                strip = apply_chromatic_aberration(
                    strip,
                    p_geom,
                    values.lens_corrections.ca_red,
                    values.lens_corrections.ca_blue,
                    source_linear=source_linear,
                    grid=p_grid,
                    scratch=scratch,
                    out=scratch.get("ov_ca", strip.shape, np.float32),
                )
            if active_spots:
                strip = apply_spots(
                    strip,
                    values.spots,
                    p_geom,
                    source_linear,
                    grid=p_grid,
                    prepared=prepared_spots,
                    cancel=self.cancel,
                )
            if vig_ev:
                vig_out = (
                    strip
                    if (strip is not sampled and strip.flags.writeable)
                    else scratch.get("ov_vig", strip.shape, np.float32)
                )
                strip = apply_vignetting(
                    strip, p_geom, vig_ev, grid=p_grid, scratch=scratch, out=vig_out
                )
            return perceptual_luma_guide(
                strip,
                values.exposure_ev,
                scratch=scratch,
                out=scratch.get("ov_gl", strip.shape[:2], np.float32),
            )

        return provider

    def _overlay(self, metadata, pixels, geometry, *, guide_provider=None, pad_full_rect: bool = False):
        if self.overlay_spec is not None:
            try:
                metadata["display_overlay"] = (
                    overlay_pixels(
                        pixels,
                        geometry,
                        self.overlay_spec,
                        guide_provider=guide_provider,
                        cancel=self.cancel,
                        pad_full_rect=pad_full_rect,
                    ),
                    geometry.rect,
                )
            except MemoryError as error:
                metadata["overlay_error"] = str(error)

    def load_project(self, path: Path, source_override: Path | None = None):
        self._check_cancel()
        store = read_project(path, source_override=source_override)
        self._check_cancel()
        self.clear()
        pixels, _, metadata = self.render(store.current)
        return store, pixels, metadata

    def _coach_target_size(self, photo, small: np.ndarray, values: EditValues, max_edge: int = 768) -> tuple[int, int]:
        if values.composition == Composition() and not values.lens_corrections.distortion:
            h, w = small.shape[:2]
            factor = min(1.0, max_edge / max(h, w))
            if factor == 1.0:
                return int(w), int(h)
            return max(1, round(w * factor)), max(1, round(h * factor))
        src_sz = self._photo_source_size(photo)
        out_sz = output_size(src_sz, values.composition)
        factor = min(
            1.0,
            max_edge / max(out_sz),
            small.shape[1] / src_sz[0],
            small.shape[0] / src_sz[1],
        )
        return max(1, round(out_sz[0] * factor)), max(1, round(out_sz[1] * factor))

    def _coach_preview(self, photo, small: np.ndarray, values: EditValues) -> np.ndarray:
        self._check_cancel()
        key = self._preview_cache_key(photo, values)
        cached = self._preview_cache.get(key)
        if cached is not None:
            target_w, target_h = self._coach_target_size(photo, small, values, 768)
            cw, ch = cached.shape[1], cached.shape[0]
            if (cw, ch) == (target_w, target_h):
                self._preview_cache.move_to_end(key)
                self.preview_cache_hits += 1
                return cached
            if (
                cw >= target_w
                and ch >= target_h
                and abs(cw * target_h - target_w * ch) <= 0.02 * ch * target_h
            ):
                from PIL import Image

                self._preview_cache.move_to_end(key)
                self.preview_cache_hits += 1
                resized = np.asarray(Image.fromarray(cached).resize((target_w, target_h), Image.Resampling.BOX))
                resized.setflags(write=False)
                return resized
        rendered = self._render_small(photo, small, values, 768, cancel=self.cancel)
        rendered.setflags(write=False)
        self._remember_preview(photo, values, rendered, prefer_larger=True)
        return rendered

    def coach_request(self, state, before, events, question, *, follow_up=None, roi=None,
                      candidate_refinement=None):
        self._check_cancel()
        images = []
        for snapshot in (before, state):
            self._check_cancel()
            photo, small = self.photo(snapshot.source_path, snapshot.raw_options)
            if photo.metadata["sha256"] != state.photo_id:
                raise RuntimeError("The source changed. Reopen it before analysis.")
            images.append(self._coach_preview(photo, small, snapshot.values))
        return build_request(state, before, events, *images, question,
                             source_size=oriented_size(photo.metadata), follow_up=follow_up, roi=roi,
                             candidate_refinement=candidate_refinement)

    def render_trial_values(self, state, values: EditValues, *, source_size=None, cancel=None) -> np.ndarray:
        """Render one immutable EditValues candidate at <=768px using the formal Detail path."""
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        from .composition import output_size
        snapshot = replace(state.with_values(values), compare_baseline=False, compare_snapshot=None)
        prev_cancel = self.cancel
        if cancel is not None:
            self.cancel = cancel
        try:
            size = source_size or self._source_size(snapshot, for_detail=True)
            full = output_size(size, values.composition)
            detail = DetailRequest(0, full, (0, 0, *full), max(1, int(np.ceil(max(full) / 768))), size)
            pixels = self.detail(snapshot, detail, include_metadata=False)[0]
        finally:
            self.cancel = prev_cancel
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        return pixels

    def check_coach_trial(self, state, request, feedback, *, cancel=None):
        """Dry-run one proposal on the serial image worker; never mutate StateStore."""
        if not isinstance(feedback, CoachFeedback):
            raise ValueError("The coach returned invalid feedback.")
        if (state.photo_id, state.session_id, state.revision) != (
                request.photo_id, request.session_id, request.state_version):
            raise ValueError("Trial snapshot no longer matches its request.")
        return check_trial(
            request, feedback,
            lambda values: self.render_trial_values(state, values, source_size=request.source_size, cancel=cancel),
            cancel=cancel,
        )

    def inspect_region_100pct(self, state, x_norm: float, y_norm: float, size_px: int = 512,
                              *, apply_current_edits: bool = True, cancel=None) -> tuple[np.ndarray, dict]:
        """Render a bounded 1:1 native-resolution crop and compute objective sharpness/noise metrics."""
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        if (isinstance(x_norm, bool) or isinstance(y_norm, bool) or isinstance(size_px, bool)
                or not isinstance(x_norm, (int, float)) or not isinstance(y_norm, (int, float))
                or not isinstance(size_px, (int, np.integer))):
            raise ValueError("Crop coordinates must be finite numbers and size_px an integer.")
        xf, yf = float(x_norm), float(y_norm)
        if not (math.isfinite(xf) and math.isfinite(yf) and 0.0 <= xf <= 1.0 and 0.0 <= yf <= 1.0):
            raise ValueError("Crop coordinates must lie within [0, 1].")
        from .composition import output_size
        from .coach_agent import measure_preview
        snapshot = replace(state, compare_baseline=not apply_current_edits, compare_snapshot=None)
        prev_cancel = self.cancel
        if cancel is not None:
            self.cancel = cancel
        try:
            size = self._source_size(snapshot, for_detail=True)
            full = output_size(size, snapshot.composition)
            edge = max(128, min(512, int(size_px)))
            cw, ch = min(full[0], edge), min(full[1], edge)
            cx, cy = round(float(x_norm) * full[0]), round(float(y_norm) * full[1])
            left = max(0, min(full[0] - cw, cx - cw // 2))
            top = max(0, min(full[1] - ch, cy - ch // 2))
            rect = (left, top, left + cw, top + ch)
            detail = DetailRequest(0, full, rect, 1, size, native_detail=True)
            patch = np.array(self.detail(snapshot, detail, include_metadata=False)[0], copy=True)
        finally:
            self.cancel = prev_cancel
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        patch.setflags(write=False)
        rgb = patch.astype(np.float32) / 255.0
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
        gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
        edge_mag = gx + gy
        if luma.shape[0] >= 3 and luma.shape[1] >= 3:
            lap = (4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1]
                   - luma[1:-1, :-2] - luma[1:-1, 2:])
            lap_energy = float(np.mean(np.abs(lap)))
        else:
            lap_energy = 0.0
        flat_noise = _estimate_flat_patch_noise(luma)
        whole_stats = measure_preview(patch)["whole"]
        metrics = {
            "rect_px": list(rect),
            "full_size": list(full),
            "patch_shape": [int(patch.shape[1]), int(patch.shape[0])],
            "edge_energy_mean": round(float(edge_mag.mean()), 5),
            "laplacian_sharpness": round(lap_energy, 5),
            "flat_patch_noise_std": round(flat_noise, 5),
            "mean_luminance": round(whole_stats["mean_luminance"], 5),
            "display_ceiling_fraction": round(whole_stats["display_ceiling_fraction"], 5),
            "display_floor_fraction": round(whole_stats["display_floor_fraction"], 5),
        }
        return patch, metrics

    def inspect_raw_headroom(self, state, x_norm: float = 0.5, y_norm: float = 0.5, patch_px: int = 64) -> dict:
        """Read-only Bayer CFA headroom inspection through white_balance.inspect_sensor_headroom."""
        return inspect_sensor_headroom(state, x_norm=x_norm, y_norm=y_norm, patch_px=patch_px)

    @staticmethod
    def _render_small(photo, small, values, max_edge=1600, *, cancel=None, timer=None):
        scratch = Scratch()
        if values.composition == Composition() and not values.lens_corrections.distortion:
            with timed(timer, "reduction"):
                reduced = reduce_linear(small, max_edge)
            rendered = render_edit(reduced, values, cancel=cancel, timer=timer, scratch=scratch,
                geometry=RenderGeometry.full(oriented_size(photo.metadata),values.composition,(reduced.shape[1],reduced.shape[0])),
                source_linear=reduced)
        else:
            rendered = render_photo(small, values, source_size=oriented_size(photo.metadata), max_edge=max_edge,
                                    cancel=cancel, timer=timer, scratch=scratch)
        with timed(timer, "quantize"):
            return quantize_srgb(rendered, scratch=scratch)

    def composition_input(self, state):
        photo, small = self.photo(state.source_path, state.raw_options)
        if photo.metadata["sha256"] != state.photo_id:
            raise RuntimeError("The source has changed. Reopen the photo.")
        return reduce_linear(small, 1000).copy(), oriented_size(photo.metadata)


class MainWindow(QMainWindow):
    _agentToolRequested = Signal(object)

    def __init__(self, *, settings_store=None, credentials=None, dev_mode: bool | None = None) -> None:
        super().__init__()
        self._gui_thread_id = threading.get_ident()
        self._agentToolRequested.connect(self._enqueue_agent_tool)
        # The local mock coach is a development/testing tool, never a normal-user mode.
        self.dev_mode = dev_mode_enabled(dev_mode)
        self.setWindowTitle(f"PhotoCoach {__version__} · Single-photo editor")
        self.resize(1320, 900)
        self.store = ProbeStore()
        self._history_tail: dict | None = None
        self._history_zh = False
        self.engine = PreviewEngine()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._active: tuple[Worker, Job] | None = None
        self._pending: Job | None = None
        self._pending_detail: Job | None = None
        self._pending_backdrop: Job | None = None
        self._pending_compare: Job | None = None
        self._pending_trial_subset: Job | None = None
        self._pending_trial_reference: Job | None = None
        self._protected_jobs: list[Job] = []
        self._generation = 0
        self._exporting = False
        self._closing = False
        self._split_compare = False
        self._hold_before = False
        self._compare_ref_snapshot_id: str | None = None
        self._compare_ref_spec_key = None
        self._compare_ref_quick_ready = False
        self._compare_ref_detail_gen: int | None = None
        self._compare_ref_mode: str = "camera_as_shot"
        self._compare_uncropped: bool = False
        self._compare_resolved_source: str = ""
        self._compare_fallback_reason: str = ""
        self._metadata = {}
        self._metadata_binding = None
        self._render_diagnostics = {}
        self._last_render_details_info = None
        self._interactive_preview = False
        self._wb_sampling = False
        self._wb_draft_error = False
        self._final_frame_binding = None
        self._formal_preview_session = None
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._refining_preview = False
        self._coach_unread = False
        self._review_settings = None
        self._review_include_before = True
        self._review_max_turns = 1
        self._review_turn_policy = "auto"
        self._review_max_trials: int | None = None
        self._agent_preferences: dict[str, object] = dict(DEFAULT_AGENT_PREFERENCES)
        self._project_path: Path | None = None
        self._opening_project: Path | None = None
        self._close_approved = False
        self.coach = MockCoach()
        self.auto_schedule = AutoCoachSchedule()
        self._auto_observed = None
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(100)
        self._auto_timer.timeout.connect(self._poll_auto_coach)
        self.api_settings = None
        self._coach_model_catalogs = {}
        self._session_settings = {}
        self._session_only_ids = set()
        self.api_budget = SessionBudget()
        self.local_budget = SessionBudget(call_limit=None, input_usd_per_million=0, output_usd_per_million=0)
        self._network_budget = None
        self._local_dialog = None
        self._composition_dialog = None
        self._batch_dialog = None
        self.credentials = credentials if credentials is not None else default_credential_store()
        self.connection_store = None
        self.settings_store = settings_store
        self.ui_settings_store = None
        self.preset_store = None
        self.model_catalog_store = None
        self.connection_book = None
        self._presets: tuple[EditPreset, ...] = ()
        self._presets_load_error = False
        self._preset_status_pair: tuple[str, str] | None = None
        self._preset_feedback_pair: tuple[str, str, bool] | None = None
        startup_notice = ""
        try:
            self.connection_store = ConnectionStore(settings_store.path if settings_store is not None else None)
            self.settings_store = self.connection_store
            self.ui_settings_store = SettingsStore(self.connection_store.path)
            self._agent_preferences = self.ui_settings_store.load_agent_preferences()
            self.preset_store = PresetStore(self.connection_store.path.with_name("presets.json"))
            self.model_catalog_store = ModelCatalogStore(self.connection_store.path.with_name('model_catalog.json'))
            self.connection_book = self.connection_store.load()
            if self.connection_book is not None and self.connection_book.active_connection is not None:
                active_conn = self.connection_book.active_connection
                self.api_settings = settings_for(active_conn, self.connection_book.budget_settings)
                self.api_budget.configure(**self.connection_book.budget_settings)
                backup_note = "Settings were recovered from backup (settings.json.bak). " if getattr(self.connection_store, "recovered_from_backup", False) else ""
                startup_notice = backup_note + (("Connection restored. Select AI coach when you want feedback. " if self.dev_mode
                                  else "Connection restored. Ask coach when you want feedback. ") + "Nothing is sent until you review and confirm. This is a new local session count; provider charges do not reset.")
        except SettingsError as error:
            startup_notice = str(error) + " Editing remains available; configure a connection when needed."
        from .local_runtime import default_models_dir
        local_path = (self.connection_store.path.with_name("local_ai.json") if self.connection_store else
                      default_models_dir().parent / "local_ai.json")
        agent_base_dir = local_path.parent
        self.agent_memory = SessionWorkingMemory()
        self.style_memory = StyleMemoryStore(agent_base_dir / "agent_style_memory.json")
        self.playbook = PlaybookRAG()
        self.trace_store = TraceStore(agent_base_dir / "traces")
        self._local_ai = LocalAIController(self)
        startup_notice += self._local_ai.initialize(local_path)
        self.network_pool = QThreadPool(self)
        self.network_pool.setMaxThreadCount(1)
        self._network_active = None
        self._network_progress = None
        self._network_timer = QTimer(self)
        self._network_timer.setInterval(250)
        self._network_timer.timeout.connect(self._update_network_progress)
        self._reviewing = False
        self._coach_generation = 0
        self._pending_follow_up = False
        self._pending_candidate_refinement = None
        self._prefilling_refine = False
        self._expanded_coach_width = 330
        self._compact_editor = False
        self._hidden_tools_width = 344
        self._focus_coach_width = None
        self._coach_cancel_requested = False
        self._highlighted_label = None
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(3500)
        self._highlight_timer.timeout.connect(self._clear_control_highlight)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(lambda: self.request_preview(interactive=self._interactive_preview))
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(150)
        self._settle_timer.timeout.connect(self._finalize_preview)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(120)
        self._detail_timer.timeout.connect(self.request_detail)
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.setInterval(3000)
        from .i18n import set_global_language
        set_global_language('en')
        self._restoring_panel_states = False
        self._last_saved_panel_states: dict[str, bool] | None = None
        self._last_export_options = ExportOptions()
        self._last_export_format = "jpeg"
        self._last_export_dir: Path | None = None
        self._last_preset_dir: Path | None = None
        self._loupe_sample = None
        self._coach_roi: tuple[float, float, float, float] | None = None
        self._roi_status_pair: tuple[str, str] | None = None
        self.setAcceptDrops(True)
        self._build_ui()
        if self.ui_settings_store is not None:
            try:
                self.home.set_recent(self.ui_settings_store.load_recent_projects())
            except SettingsError:
                self.home.set_notice("Recent projects are unavailable. You can still open a file.",
                                     "无法读取最近工程，仍可手动打开文件。")
        self.preview.fileDropped.connect(self._open_dropped_path)
        self.coach_response.set_diagnostics_provider(lambda: self.trace_store.load_recent_diagnostics(limit=8))
        self._load_presets()
        self._restore_panel_states()
        self._connect_panel_state_persistence()
        self.preview.holdBeforeChanged.connect(self._set_hold_before)
        self._sync_compare_labels()
        self.style_memory_enabled.blockSignals(True)
        self.style_memory_enabled.setChecked(self.style_memory.enabled)
        self.style_memory_enabled.blockSignals(False)
        self.style_memory_enabled.toggled.connect(self.style_memory.set_enabled)
        self.clear_style_memory_button.clicked.connect(self.style_memory.clear)
        self._notice_timer.timeout.connect(self._refresh_view_notice)
        self.coach_collapse.setChecked(True)
        self.coach_text.set_question_draft(self.question.text())
        for slider in self.findChildren(EditSlider):
            slider.dragCancelled.connect(partial(self._cancel_slider_drag, slider))
        for slider in self.balance_sliders:
            slider.sliderPressed.connect(self._remember_balance_draft)
        if not self.dev_mode:
            # Normal launches always use the real AI coach; the mock selector is hidden.
            for selector in (self.coach_mode,):
                selector.blockSignals(True)
                selector.setCurrentIndex(1)
                selector.blockSignals(False)
        self._set_controls(False)
        if startup_notice:
            self.coach_text.setPlainText(startup_notice)
        self._shortcuts = register_window_shortcuts(self)

    def _panel_state_controls(self) -> dict[str, object]:
        return {
            "light": self.light_section,
            "crop": self.crop_section,
            "lens": self.lens_section,
            "detail": self.detail_section,
            "local": self.local_section,
            "spots": self.spots_section,
            "color": self.color_section,
            "curve": self.curve_section,
            "color_mixer": self.color_mixer,
            "color_grading": self.color_grading,
        }

    def _current_panel_states(self) -> dict[str, bool]:
        return {key: bool(widget.toggle.isChecked()) for key, widget in self._panel_state_controls().items()}

    def _restore_panel_states(self) -> None:
        states = dict(DEFAULT_PANEL_STATES)
        loaded_cleanly = False
        if self.ui_settings_store is not None:
            try:
                states = self.ui_settings_store.load_panel_states()
                loaded_cleanly = True
            except SettingsError:
                states = dict(DEFAULT_PANEL_STATES)
        self._restoring_panel_states = True
        try:
            for key, control in self._panel_state_controls().items():
                expanded = bool(states.get(key, DEFAULT_PANEL_STATES[key]))
                if hasattr(control, "set_expanded"):
                    control.set_expanded(expanded)
                else:
                    control.toggle.setChecked(expanded)
        finally:
            self._restoring_panel_states = False
        self._last_saved_panel_states = dict(states) if loaded_cleanly else None

    def _connect_panel_state_persistence(self) -> None:
        for control in self._panel_state_controls().values():
            control.toggle.toggled.connect(self._on_panel_state_toggled)

    def _on_panel_state_toggled(self, _checked: bool = False) -> None:
        if self._restoring_panel_states or self._closing or self.ui_settings_store is None:
            return
        states = self._current_panel_states()
        if states == self._last_saved_panel_states:
            return
        try:
            self.ui_settings_store.save_panel_states(states)
            self._last_saved_panel_states = dict(states)
        except SettingsError:
            pass

    def _show_shortcuts_help(self) -> None:
        show_shortcuts_help(self)

    def _presets_load_error_text(self, zh: bool) -> str:
        return (
            "已保存预设文件格式无效，已以空列表打开（原文件未改动，保存新预设前会先备份损坏文件）。"
            if zh
            else "Saved presets file is invalid; loaded an empty list without overwriting it."
        )

    def _set_preset_feedback(self, en_text: str, zh_text: str, *, error: bool = False) -> None:
        from .i18n import get_language
        zh = get_language() == "zh"
        if not en_text and not zh_text:
            self._preset_feedback_pair = None
            self.presets_panel.set_feedback("")
            return
        self._preset_feedback_pair = (en_text, zh_text, error)
        self.presets_panel.set_feedback(zh_text if zh else en_text, error=error)

    def _set_preset_status(self, en_text: str, zh_text: str) -> None:
        from .i18n import get_language
        zh = get_language() == "zh"
        self._preset_status_pair = (en_text, zh_text)
        self.status.setText(zh_text if zh else en_text)

    def _load_presets(self) -> None:
        if not hasattr(self, "presets_panel"):
            return
        if self.preset_store is None:
            self._presets = ()
            self._presets_load_error = False
            self.presets_panel.set_presets(())
            self._set_preset_feedback("", "")
            return
        try:
            loaded = self.preset_store.load()
        except PresetError:
            self._presets = ()
            self._presets_load_error = True
            self.presets_panel.set_presets(())
            self._set_preset_feedback(self._presets_load_error_text(False), self._presets_load_error_text(True), error=True)
            return
        self._presets = loaded
        self._presets_load_error = False
        self.presets_panel.set_presets(loaded)
        self._set_preset_feedback("", "")

    def _commit_preset_change(
        self,
        mutate_fn,
        en_status_fn,
        zh_status_fn,
        *,
        select_item: bool = False,
        clear_input: bool = False,
    ) -> EditPreset | None:
        try:
            item, updated = mutate_fn()
        except ValueError as error:
            en_msg = format_preset_error(error, lang="en")
            zh_msg = format_preset_error(error, lang="zh")
            self._set_preset_feedback(en_msg, zh_msg, error=True)
            self._set_preset_status(en_msg, zh_msg)
            return None
        if self.preset_store is not None:
            try:
                self.preset_store.save(updated)
            except PresetError as error:
                en_msg = format_preset_error(error, lang="en")
                zh_msg = format_preset_error(error, lang="zh")
                self._set_preset_feedback(en_msg, zh_msg, error=True)
                self._set_preset_status(en_msg, zh_msg)
                return None
        self._presets = updated
        self._presets_load_error = False
        if clear_input:
            self.presets_panel.clear_name_input()
        self._set_preset_feedback("", "")
        self.presets_panel.set_presets(
            self._presets,
            selected_id=item.id if select_item else None,
        )
        if self._batch_dialog is not None and not self._batch_dialog._running:
            self._batch_dialog.set_user_presets(self._presets)
        self._set_preset_status(en_status_fn(item), zh_status_fn(item))
        return item

    def save_look_preset(self, name: str) -> EditPreset | None:
        if not self.store.current or self._exporting or not self.exposure_slider.isEnabled():
            return None
        self._finish_gesture()
        return self._commit_preset_change(
            lambda: create_preset(self._presets, name, self.store.current.values),
            lambda p: f"Saved preset: {p.name}",
            lambda p: f"已保存预设：{p.name}",
            select_item=True,
            clear_input=True,
        )

    def apply_look_preset(
        self,
        preset_id: str,
        include_white_balance: bool = False,
        include_local_masks: bool = False,
    ) -> bool:
        if not self.store.current or self._exporting or not self.exposure_slider.isEnabled():
            return False
        self._finish_gesture()
        preset = find_preset(self._presets, preset_id, include_builtin=True)
        if preset is None:
            self._set_preset_feedback("Preset not found.", "未找到该预设。", error=True)
            return False
        en_name = preset_display_name(preset, lang="en")
        zh_name = preset_display_name(preset, lang="zh")
        state = self.store.current
        was_comparing = state.compare_baseline or state.compare_snapshot is not None
        merged = apply_preset_values(
            state.values,
            preset,
            include_white_balance=bool(include_white_balance),
            include_local_masks=bool(include_local_masks),
        )
        if merged == state.values:
            if was_comparing:
                self._ensure_edited_view()
                self._sync_compare_labels()
                self._after_edit()
            self._set_preset_feedback("", "")
            self._set_preset_status(
                f"Current edits already match preset: {en_name}",
                f"当前已与预设“{zh_name}”一致",
            )
            return False
        self._ensure_edited_view()
        changed = self.store.apply_preset(preset.name, merged, starter=preset.is_builtin)
        self._set_preset_feedback("", "")
        self._sync_controls(preserve_wb=True)
        self._sync_compare_labels()
        if not was_comparing and not self._notice_timer.isActive():
            self._refresh_view_notice()
        if changed or was_comparing:
            self._after_edit()
            if self._split_compare and changed:
                self._request_compare_reference()
        if preset.is_builtin:
            self._set_preset_status(
                native_shortcut_text(f"Applied starter preset: {en_name} · Undo (Ctrl+Z) reverts"),
                native_shortcut_text(f"已应用内置预设：{zh_name}（Ctrl+Z 可撤销）"),
            )
        else:
            self._set_preset_status(
                native_shortcut_text(f"Applied preset: {preset.name} · Undo (Ctrl+Z) reverts"),
                native_shortcut_text(f"已应用预设：{preset.name}（Ctrl+Z 可撤销）"),
            )
        return changed

    def rename_look_preset(self, preset_id: str, new_name: str) -> EditPreset | None:
        if self._exporting:
            return None
        return self._commit_preset_change(
            lambda: rename_preset(self._presets, preset_id, new_name),
            lambda p: f"Renamed preset: {p.name}",
            lambda p: f"已重命名预设：{p.name}",
            select_item=True,
        )

    def _prompt_rename_look_preset(self, preset_id: str) -> None:
        if self._exporting or is_builtin_preset_id(preset_id):
            return
        preset = find_preset(self._presets, preset_id, include_builtin=False)
        if preset is None:
            return
        from .i18n import get_language
        from .presets_ui import PresetRenameDialog

        dialog = PresetRenameDialog(self, preset.name, lang=get_language())
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.rename_look_preset(preset_id, dialog.new_name())
        finally:
            dialog.deleteLater()

    def delete_look_preset(self, preset_id: str) -> EditPreset | None:
        if self._exporting:
            return None
        return self._commit_preset_change(
            lambda: delete_preset(self._presets, preset_id),
            lambda p: f"Deleted preset: {p.name}",
            lambda p: f"已删除预设：{p.name}",
        )

    def _preset_forbidden_paths(self) -> tuple[Path, ...]:
        forbidden: list[Path] = []
        if self.store.current is not None:
            forbidden.append(self.store.current.source_path)
        if self.preset_store is not None:
            forbidden.append(self.preset_store.path)
        return tuple(forbidden)

    def export_look_preset_bundle(self, path: Path | str, *, overwrite: bool = False) -> Path | None:
        if self._closing or self._exporting:
            return None
        if not self._presets:
            en_msg = "Save or import at least one user preset before exporting."
            zh_msg = "请先保存或导入至少一个自定义调色预设后再导出。"
            self._set_preset_feedback(en_msg, zh_msg, error=True)
            self._set_preset_status(en_msg, zh_msg)
            return None
        try:
            written = export_preset_bundle(
                path,
                self._presets,
                overwrite=overwrite,
                forbidden_paths=self._preset_forbidden_paths(),
            )
        except (PresetError, ValueError) as error:
            en_msg = format_preset_error(error, lang="en")
            zh_msg = format_preset_error(error, lang="zh")
            self._set_preset_feedback(en_msg, zh_msg, error=True)
            self._set_preset_status(en_msg, zh_msg)
            return None
        if written.parent.is_dir():
            self._last_preset_dir = written.parent
        count = len(self._presets)
        en_msg = f"Exported {count} user preset" + ("s" if count != 1 else "") + f" to {written.name}"
        zh_msg = f"已导出 {count} 个用户预设至 {written.name}"
        self._set_preset_feedback(en_msg, zh_msg, error=False)
        self._set_preset_status(en_msg, zh_msg)
        return written

    def choose_export_preset_bundle(self) -> Path | None:
        if self._closing or self._exporting:
            return None
        if not self._presets:
            return self.export_look_preset_bundle("photocoach-presets.json")
        from .i18n import get_language, tr

        lang = get_language()
        suggested_name = "photocoach-presets.json"
        if self._last_preset_dir is not None and self._last_preset_dir.is_dir():
            suggested = str(self._last_preset_dir / suggested_name)
        else:
            suggested = suggested_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("Export look presets bundle", "导出调色预设包", lang),
            suggested,
            tr("PhotoCoach preset bundle (*.json)", "PhotoCoach 预设包 (*.json)", lang),
            "",
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path or self._closing or self._exporting:
            return None
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".json")
        resolved_dest = destination.expanduser().resolve(strict=False)
        forbidden = self._preset_forbidden_paths()
        is_protected = (
            is_supported_raw_suffix(destination)
            or ":" in destination.name
            or destination.name.endswith((".", " "))
            or destination.is_symlink()
            or destination.is_dir()
            or any(
                resolved_dest == item.expanduser().resolve(strict=False)
                or (destination.exists() and item.exists() and os.path.samefile(destination, item))
                for item in forbidden
            )
        )
        if is_protected:
            return self.export_look_preset_bundle(destination, overwrite=False)
        overwrite = os.path.lexists(destination)
        if overwrite and QMessageBox.question(
            self,
            tr("Replace preset bundle?", "覆盖预设包文件？", lang),
            tr(f"Replace the existing file {destination.name}?", f"是否覆盖已存在的文件 {destination.name}？", lang),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return None
        if self._closing or self._exporting:
            return None
        return self.export_look_preset_bundle(destination, overwrite=overwrite)

    def import_look_preset_bundle(self, path: Path | str) -> PresetImportResult | None:
        if self._closing or self._exporting:
            return None
        try:
            incoming = read_preset_bundle(path)
            result = merge_imported_presets(self._presets, incoming)
        except (PresetError, ValueError) as error:
            en_msg = format_preset_error(error, lang="en")
            zh_msg = format_preset_error(error, lang="zh")
            self._set_preset_feedback(en_msg, zh_msg, error=True)
            self._set_preset_status(en_msg, zh_msg)
            return None
        if self.preset_store is not None:
            try:
                self.preset_store.save(result.updated)
            except PresetError as error:
                en_msg = format_preset_error(error, lang="en")
                zh_msg = format_preset_error(error, lang="zh")
                self._set_preset_feedback(en_msg, zh_msg, error=True)
                self._set_preset_status(en_msg, zh_msg)
                return None
        self._presets = result.updated
        self._presets_load_error = False
        parent = Path(path).expanduser().resolve(strict=False).parent
        if parent.is_dir():
            self._last_preset_dir = parent
        self.presets_panel.set_presets(self._presets, selected_id=result.imported[-1].id)
        if self._batch_dialog is not None and not self._batch_dialog._running:
            self._batch_dialog.set_user_presets(self._presets)
        count = len(result.imported)
        renamed_count = len(result.renamed)
        if renamed_count:
            en_msg = (
                f"Imported {count} preset"
                + ("s" if count != 1 else "")
                + f" ({renamed_count} auto-renamed to avoid duplicates)"
            )
            zh_msg = f"已导入 {count} 个预设（{renamed_count} 个同名已自动编号保留原预设）"
        else:
            en_msg = f"Imported {count} preset" + ("s" if count != 1 else "")
            zh_msg = f"已导入 {count} 个预设"
        self._set_preset_feedback(en_msg, zh_msg, error=False)
        self._set_preset_status(en_msg, zh_msg)
        return result

    def choose_import_preset_bundle(self) -> PresetImportResult | None:
        if self._closing or self._exporting:
            return None
        from .i18n import get_language, tr

        lang = get_language()
        start_dir = (
            str(self._last_preset_dir)
            if self._last_preset_dir is not None and self._last_preset_dir.is_dir()
            else ""
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Import look presets bundle", "导入调色预设包", lang),
            start_dir,
            tr("PhotoCoach preset bundle (*.json)", "PhotoCoach 预设包 (*.json)", lang),
        )
        if not path or self._closing or self._exporting:
            return None
        return self.import_look_preset_bundle(Path(path))

    def _build_ui(self) -> None:
        from .workspace_ui import build_workspace
        build_workspace(self)

    def _build_coach_panel(self) -> QWidget:
        from .workspace_ui import build_coach
        return build_coach(self)

    def show_home(self) -> None:
        """Keep the current session intact. Only opening a different file can discard it."""
        if self._closing or self._exporting or not self.open_button.isEnabled():
            return
        self._finish_gesture()
        self._set_hold_before(False)
        self.home.set_session(self.store.current is not None, self.store.dirty)
        self._refresh_resume_photo()
        self.home.set_notice()
        self.pages.setCurrentWidget(self.home)
        (self.home.resume if self.store.current else self.home.open_raw).setFocus()

    def _refresh_resume_photo(self) -> None:
        state = self.store.current
        if state is None:
            return
        image = None
        if (self.store.preview_revision == state.revision and not state.compare_baseline
                and state.compare_snapshot is None):
            image = self.preview.session_thumbnail()
        self.home.set_resume_photo(state.source_path.name, image)

    def _show_editor(self) -> None:
        if self.store.current is None or not self.exposure_slider.isEnabled() or self._closing:
            return
        if self.pages.currentWidget() is self.home:
            self.pages.setCurrentWidget(self.editor_page)
            self.home.set_session(False, False)
            self.photo_toolbar.refresh_layout()
            self.preview.setFocus()

    def _open_recent(self, path: Path) -> None:
        if (self._closing or self._exporting or not self.open_project_button.isEnabled()
                or not self._allow_discard()):
            return
        self.open_project(path)

    def _clear_recent(self) -> None:
        self._update_recent(None)

    def _update_recent(self, path: Path | None) -> None:
        if self.ui_settings_store is None:
            return
        try:
            self.home.set_recent(self.ui_settings_store.remember_project(path))
        except SettingsError:
            if path is None:
                self.home.set_notice("Could not clear the list. Check folder permissions.",
                                     "无法清空列表，请检查目录权限。")
        else:
            if path is None:
                self.home.set_notice()
                self.home.open_raw.setFocus()

    def _set_controls(self, enabled: bool, *, reveal_editor: bool = True) -> None:
        self.home_button.setEnabled(enabled)
        self.focus_button.setEnabled(enabled)
        if not enabled:
            self.pick_wb.setChecked(False)
            if hasattr(self, "coach_roi_button"):
                self.coach_roi_button.setChecked(False)
            self._set_hold_before(False)
            self._update_loupe_readout(None)
        for widget in (self.exposure_slider, self.base_rendering, self.wb_mode, self.apply_wb, self.compare, self.compare_ref_button, self.edited_button,
                       self.split_compare_button, self.hold_before_button,
                       self.fit_button, self.actual_size_button, self.zoom_preset_button, self.composition_button, self.crop_open_button,
                       self.export_button, self.report_button, self.save_project_button,
                       self.reset_button, self.curve, self.reset_curve_button, self.lens_editor, self.detail_editor, self.color_mixer, self.color_grading, self.local_gradients, self.spots_editor, self.snapshots_panel, self.clipping, self.histogram.channel_clip_button, self.goal, self.question, self.coach_light_menu_button,
                       *self.adjustment_sliders.values()):
            widget.setEnabled(enabled)
        self.pick_wb.setEnabled(enabled and not self._wb_sampling)
        if hasattr(self, "_sync_coach_roi_ui"):
            self._sync_coach_roi_ui()
        self.advanced_wb.setEnabled(enabled)
        for slider in self.balance_sliders:
            slider.setEnabled(enabled)
        for label in (self.exposure_label, *self.balance_labels, *self.adjustment_labels.values()):
            label.value.setEnabled(enabled)
        self.apply_wb.setEnabled(enabled and not self._wb_draft_error)
        for spin in self.gains:
            spin.setEnabled(enabled and self.wb_mode.currentIndex() == 1)
        self.undo_button.setEnabled(enabled and bool(self.store.undo_stack))
        self.redo_button.setEnabled(enabled and bool(self.store.redo_stack))
        if hasattr(self, "presets_panel"):
            self.presets_panel.setEnabled(not self._exporting)
            self.presets_panel.set_photo_open(enabled and self.store.current is not None)
        self.coach_text.set_edit_values(self.store.current.values if (enabled and self.store.current) else None)
        self._sync_snapshots()
        self._update_crop_summary()
        self._update_coach_status()
        if enabled and reveal_editor:
            self._show_editor()

    def _wb_form_enabled(self) -> None:
        for spin in self.gains:
            spin.setEnabled(self.wb_mode.isEnabled() and self.wb_mode.currentIndex() == 1)
            self.wb_form.setRowVisible(spin, self.advanced_wb.isChecked())
        if self.wb_mode.currentIndex() == 0:
            self._wb_draft_error = False
            self.apply_wb.setEnabled(self.wb_mode.isEnabled())

    def _set_wb_status(self, status):
        from .i18n import WB_HINTS, tr
        self._wb_status = status
        self.wb_hint.setText(tr(*WB_HINTS[status]))
        color = {"invalid": "#ffb5a4", "camera": "#aacfff", "custom": "#aacfff"}.get(status, "#c8d0dc")
        self.wb_hint.setStyleSheet(f"color:{color};")

    def _wb_mode_changed(self):
        if self.wb_mode.currentIndex() == 0:
            for spin in self.gains:
                spin.blockSignals(True)
                spin.setValue(1.)
                spin.blockSignals(False)
            self._gain_draft_changed()
        else:
            self._set_wb_status("custom")
        self._wb_form_enabled()

    def _balance_labels(self):
        warmth, tint = (slider.value()/100 for slider in self.balance_sliders)
        self.balance_labels[0].setText(f"Warmth {warmth:+.2f}")
        self.balance_labels[1].setText(f"Tint {tint:+.2f}")

    def _remember_balance_draft(self):
        self._wb_before_drag = (
            self.wb_mode.currentIndex(), tuple(widget.value() for widget in (*self.gains, *self.balance_sliders)),
            self._wb_status, self._wb_draft_error,
        )

    def _cancel_slider_drag(self, slider, initial):
        if slider in self.balance_sliders:
            mode, values, status, self._wb_draft_error = self._wb_before_drag
            with QSignalBlocker(self.wb_mode):
                self.wb_mode.setCurrentIndex(mode)
            for widget, value in zip((*self.gains, *self.balance_sliders), values):
                with QSignalBlocker(widget):
                    widget.setValue(value)
            self._balance_labels()
            self._wb_form_enabled()
            self.apply_wb.setEnabled(self.wb_mode.isEnabled() and not self._wb_draft_error)
            self._set_wb_status(status)
        elif slider in (self.local_gradients.brush_size, self.local_gradients.brush_feather) or (
            slider in self.spots_editor.sliders.values() and self.spots_editor.selected is None
        ):
            slider.setValue(initial)
        elif self.store.gesture_active:
            # Restore the whole edit: a luma boundary can move its partner, and
            # an applied preset may carry more precision than a visible tick.
            self.store.end_drag(cancel=True)
            self._sync_controls(preserve_wb=True)
            self._after_edit()

    def _balance_draft_changed(self):
        self._balance_labels()
        self.wb_mode.setCurrentIndex(1)
        try:
            gains = balance_gains(*(slider.value()/100 for slider in self.balance_sliders))
        except ValueError:
            self._wb_draft_error = True
            self.apply_wb.setEnabled(False)
            self._set_wb_status("invalid")
            return
        for spin, value in zip(self.gains, gains):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._wb_draft_error = False
        self.apply_wb.setEnabled(self.wb_mode.isEnabled())
        self._set_wb_status("custom")

    def _gain_draft_changed(self, *, applied=False):
        warmth, tint = balance_coordinates(tuple(spin.value() for spin in self.gains))
        for slider, value in zip(self.balance_sliders, (warmth, tint)):
            slider.blockSignals(True)
            slider.setValue(round(value*100))
            slider.blockSignals(False)
        self._balance_labels()
        self._wb_draft_error = False
        self.apply_wb.setEnabled(self.wb_mode.isEnabled())
        self._set_wb_status("applied" if applied else ("custom" if self.wb_mode.currentIndex() else "camera"))

    def _pick_wb_toggled(self, enabled):
        from .i18n import tr
        if enabled:
            if self._split_compare:
                self.set_split_compare(False)
            if hasattr(self, "coach_roi_button"):
                self.coach_roi_button.setChecked(False)
            self.local_gradients.edit_on_photo.setChecked(False)
            self.spots_editor.edit_on_photo.setChecked(False)
        self.preview.set_neutral_picker(enabled)
        self.pick_wb.setText(
            tr("Cancel white balance picker", "取消白平衡吸管")
            if enabled
            else tr("Pick neutral white balance", "吸取中性灰白平衡")
        )
        if enabled:
            self.preview.setFocus()
            self.status.setText(tr(
                "Click an evenly lit neutral gray/white patch. Avoid colored, dark or clipped areas. Esc cancels.",
                "点击画面中受光均匀的中性灰或白色区域；请避开彩色、过暗或溢出部位，按 Esc 取消。",
            ))
        else:
            self.status.clear()

    def _sample_wb(self, position):
        self.pick_wb.setChecked(False)
        if self._wb_sampling or not self.store.current or self._exporting:
            return
        self._finish_gesture()
        state = self.store.current
        # Uncropped full Before displays Composition() and zero distortion; bind click-time
        # sampling geometry without mutating job.snapshot or saved edit state.
        uncropped_view = bool(state.compare_baseline and self._compare_uncropped)
        sample_state = (
            replace(
                state,
                composition=Composition(),
                lens_corrections=replace(state.lens_corrections, distortion=0.0),
            )
            if uncropped_view
            else state
        )
        self._wb_sampling = True
        self.pick_wb.setEnabled(False)
        self.status.setText("Sampling original sensor data… Editing remains available.")
        self._queue(Job(
            "wb_pick",
            self._generation,
            lambda s=sample_state, p=position: sample_white_balance(s, p),
            state,
        ))

    def _open_dropped_path(self, path: Path) -> None:
        from .i18n import get_language
        if not self.open_button.isEnabled() or self._exporting:
            return
        candidate = Path(path)
        suffix = candidate.suffix.lower()
        zh = get_language() == "zh"
        if is_supported_raw_suffix(candidate) and candidate.is_file():
            if not self._allow_discard():
                return
            self.open_raw(candidate)
            return
        if suffix == ".photocoach" and candidate.is_file():
            if not self._allow_discard():
                return
            self.open_project(candidate)
            return
        self.status.setText(
            f"不支持的文件：{candidate.name}。请拖入 Sony .ARW、Nikon .NEF 或 .photocoach 工程文件。"
            if zh
            else f"Unsupported file: {candidate.name}. Drop a Sony .ARW, Nikon .NEF, or .photocoach project."
        )
        self.home.set_notice("Unsupported file. Drop a Sony .ARW, Nikon .NEF or .photocoach project.",
                             "不支持该文件。请拖入 Sony .ARW、Nikon .NEF 或 .photocoach 工程。")

    def dragEnterEvent(self, event) -> None:
        path = self.preview._first_dropped_path(event)
        if path is not None and self.open_button.isEnabled() and not self._exporting:
            self.home.set_drag_active(True)
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragLeaveEvent(self, event) -> None:
        self.home.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self.home.set_drag_active(False)
        path = self.preview._first_dropped_path(event)
        if path is not None:
            event.acceptProposedAction()
            self._open_dropped_path(path)
            return
        super().dropEvent(event)

    def choose_raw(self) -> None:
        from .i18n import tr
        if not self.open_button.isEnabled() or not self._allow_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open RAW photo (read-only)", "打开 RAW 照片（只读）"), "",
            tr("RAW photos", "RAW 照片") + " (*.ARW *.arw *.NEF *.nef);;Sony ARW (*.ARW *.arw);;Nikon NEF (*.NEF *.nef)",
        )
        if path:
            self.open_raw(Path(path))

    def open_raw(self, path: Path) -> None:
        self.home.set_busy(True)
        self._formal_preview_session = None
        self.local_controller.layer.finish()
        self.local_gradients.edit_on_photo.setChecked(False)
        self.spots_controller.layer.finish()
        self.spots_editor.edit_on_photo.setChecked(False)
        self.preview.clear_coach_roi()
        self._cancel_obsolete_render(force_all=True)
        self._interactive_preview = False
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._refining_preview = False
        self._wb_sampling = False
        self._coach_cancel_requested = False
        self._settle_timer.stop()
        self.curve.finish()
        self.curve.clear_selection()
        self.store.end_drag()
        self._opening_project = None
        self._pending_follow_up = False
        self._clear_pending_candidate_refinement()
        self._invalidate_coach("A new photo is opening.")
        self._generation += 1
        self._prune_stale_protected_jobs()
        self._render_timer.stop()
        self._stop_detail()
        self._pending = None
        self._pending_backdrop = None
        self._pending_compare = None
        self._reset_comparison_ui()
        self._notice_timer.stop()
        self.view_notice.clear()
        self._render_diagnostics = {}
        self._last_render_details_info = None
        from .i18n import tr
        self.render_details.setText(tr("Waiting for the new photo.", "等待新照片渲染…"))
        self._set_controls(False)
        self.open_button.setEnabled(False)
        self.open_project_button.setEnabled(False)
        self.preview.clear_photo()
        self.histogram.clear(tr("Opening photo…", "正在打开照片…"))
        self.output_status.hide()
        self.filename.setText(path.name)
        self.metadata_label.setText(tr("Reading and verifying the source file…", "正在读取并校验原始照片文件…"))
        self.status.setText(tr("Decoding RAW and reading camera white balance in the background…",
                               "正在解码 RAW 并读取相机白平衡…"))
        self._queue(Job("load", self._generation, lambda: self.engine.load(path)))

    def _prune_stale_protected_jobs(self) -> None:
        kept: list[Job] = []
        for pending in self._protected_jobs:
            if pending.generation != self._generation:
                if pending.cancel is not None:
                    pending.cancel.set()
                if pending.kind == "wb_pick":
                    self._wb_sampling = False
            else:
                kept.append(pending)
        self._protected_jobs = kept

    def _queue(self, job: Job) -> None:
        if job.kind in ("detail", "preview", "adjusting"):
            job.overlay=self.local_controller.overlay_spec()
            job.overlay_generation=self.preview.overlay_generation
            if job.cancel is None:
                job.cancel = threading.Event()
            if job.kind in ("preview", "adjusting"):
                self._pending_backdrop = None
            self._cancel_obsolete_render()
        elif job.kind in ("backdrop", "load", "project_load", "api_prepare", "coach"):
            if job.cancel is None:
                job.cancel = threading.Event()
        elif job.kind in ("trial_subset", "trial_before_ref"):
            if job.cancel is None:
                job.cancel = threading.Event()
            self._cancel_trial_previews(job.kind)
        elif job.kind == "compare_ref":
            if job.cancel is None:
                job.cancel = threading.Event()
            if (
                self._active is not None
                and self._active[1].kind == "compare_ref"
                and self._active[1].compare_key != job.compare_key
                and self._active[1].cancel is not None
            ):
                self._active[1].cancel.set()
        if self._active is not None:
            if job.kind in ("detail", "preview", "adjusting"):
                # All render intents share one latest slot, not a per-quality backlog.
                self._pending = None
                self._pending_detail = None
            if job.kind == "detail":
                self._pending_detail = job
            elif job.kind in ("preview", "adjusting"):
                self._pending = job
            elif job.kind == "compare_ref":
                self._pending_compare = job
            elif job.kind == "trial_subset":
                self._pending_trial_subset = job
            elif job.kind == "trial_before_ref":
                self._pending_trial_reference = job
            elif job.kind == "backdrop":
                self._pending_backdrop = job
            else:
                self._protected_jobs.append(job)
            self._update_coach_status()
            return
        def run():
            self.engine.cancel = job.cancel
            self.engine.overlay_spec = job.overlay
            timer = StageTimer() if job.kind in TIMED_JOB_KINDS else None
            self.engine.timer = timer
            started = time.perf_counter()
            try:
                return job.function()
            finally:
                self.engine.cancel = None
                self.engine.overlay_spec = None
                self.engine.timer = None
                if timer is not None:
                    job.timing = {"queue_wait_ms": round((started - job.queued_at) * 1000, 1),
                                  "worker_wall_ms": round((time.perf_counter() - started) * 1000, 1),
                                  "stages_ms": timer.milliseconds()}
        worker = Worker(run)
        worker.signals.done.connect(self._done)
        self._active = (worker, job)
        self.pool.start(worker)
        self._update_coach_status()

    def _done(self, result, error) -> None:
        from .i18n import tr
        assert self._active is not None
        _, job = self._active
        self._active = None
        valid = job.generation == self._generation and not isinstance(error, CancelledError)
        frame_applied = True
        if job.kind in TIMED_JOB_KINDS:
            valid=valid and job.overlay_generation==self.preview.overlay_generation
        if job.kind == "wb_pick":
            self._wb_sampling = False
            self.pick_wb.setEnabled(self.exposure_slider.isEnabled() and not self._exporting)
            # A save/export/crop preparation freezes a captured state. A pick
            # finishing meanwhile must not edit behind those disabled controls.
            valid = valid and not self._exporting
        if job.kind in ("preview", "detail", "adjusting", "backdrop", "coach", "coach_check", "api_prepare", "composition_prepare", "wb_pick", "trial_subset", "trial_before_ref"):
            valid = valid and self.store.accepts(job.snapshot)
        if job.kind in ("trial_subset", "trial_before_ref"):
            valid = valid and self._trial_preview_is_current(job)
        if job.kind == "compare_ref":
            cur = self.store.current
            valid = (
                valid
                and cur is not None
                and (job.snapshot.session_id, job.snapshot.photo_id) == (cur.session_id, cur.photo_id)
                and job.compare_key == self._current_compare_spec_key()
            )
        if job.kind in ("detail", "adjusting") or (job.kind == "compare_ref" and job.view_request is not None):
            valid = (
                valid
                and job.view_request.generation == self.preview.view_generation
                and job.view_request.full_size == self.preview.full_size
            )
        if job.kind == "adjusting":
            valid = (valid and self._interactive_preview and
                     self._final_frame_binding != self._frame_binding(job.snapshot, job.view_request))
        if job.kind == "preview":
            valid = valid and not self._refining_preview
        if job.kind == "api_prepare":
            valid = valid and job.coach_token == self._coach_generation and not self.coach.paused
        if job.kind in ("coach", "coach_check"):
            valid = valid and job.coach_token == self._coach_generation and not self.coach.paused
            if job.automatic:
                valid = valid and self.auto_mock.isChecked() and self.coach_mode.currentIndex() == 0
            if error is None and not isinstance(result, CoachFeedback):
                error = ValueError("The coach returned invalid feedback.")
            if error is None:
                valid = valid and (result.photo_id, result.session_id, result.state_version) == (
                    job.snapshot.photo_id, job.snapshot.session_id, job.snapshot.revision)
        if valid and not self._closing:
            if job.kind == "agent_tool":
                pass
            elif job.kind == "trial_before_ref":
                source_id = job.trial_source
                if error is not None:
                    self.coach_response.set_trial_before_reference_error(
                        self.coach_text._feedback, source_id, str(error)
                    )
                else:
                    ref_px, ref_info = result
                    self.coach_response.set_trial_before_reference(
                        self.coach_text._feedback, source_id, ref_px, ref_info
                    )
            elif job.kind == "trial_subset":
                if error is not None:
                    self.coach_response.set_trial_subset_preview_error(
                        job.trial_subset_ids, str(error), trial_index=job.trial_index
                    )
                else:
                    self.coach_response.set_trial_subset_preview(
                        self.coach_text._feedback, job.trial_subset_ids, result, trial_index=job.trial_index
                    )
            elif error is not None:
                self.status.setText(f"Operation failed: {error}")
                if job.kind in ("load", "project_load", "preview"):
                    self.histogram.clear("Unavailable")
                if job.kind == "detail":
                    self._refining_preview = False
                    if self._formal_preview_session == (job.snapshot.photo_id, job.snapshot.session_id):
                        self._formal_preview_session = None
                    self.preview.set_quality("Detail unavailable")
                    self.detail_label.setToolTip(str(error))
                    self.status.setText(f"Detail unavailable: {error} Editing remains available.")
                if job.kind == "adjusting":
                    self.preview.set_quality("Adjustment preview unavailable")
                    self.detail_label.setToolTip(str(error))
                if job.kind == "compare_ref":
                    self._compare_ref_quick_ready = False
                    self._compare_ref_detail_gen = None
                    self._sync_compare_labels(failed=True)
                if job.kind in ("export", "diagnostics", "project_save", "composition_prepare"):
                    self.output_status.setText(f"Output failed: {error}")
                    self.output_status.show()
                if job.kind in ("load", "project_load"):
                    self.home.set_busy(False)
                    if isinstance(error, SourceMissing):
                        self.home.set_notice("The original RAW is missing. Locate it to restore the project.",
                                             "找不到工程的 RAW 原片。请选择原片以恢复工程。")
                    elif isinstance(error, FileNotFoundError):
                        self.home.set_notice("File not found. Check the drive or open the file from its new location.",
                                             "找不到文件。请检查磁盘连接，或从新位置重新打开。")
                    elif isinstance(error, PermissionError):
                        self.home.set_notice("Cannot read this file. Check its access permissions.",
                                             "无法读取文件，请检查访问权限。")
                    elif job.kind == "project_load":
                        self.home.set_notice("Could not restore the project. Check the file and its matching original.",
                                             "无法恢复工程，请检查工程文件及对应原片。")
                    else:
                        self.home.set_notice("Could not decode the RAW. Try another Sony .ARW or Nikon .NEF.",
                                             "无法解码原片。请尝试其他 Sony .ARW 或 Nikon .NEF 文件。")
                    self.coach_text.setPlainText(tr("Open failed. You can retry or continue with the previous photo.",
                                                    "打开失败。可重试或继续编辑上一张照片。"), kind="error")
                    self.open_button.setEnabled(True)
                    self.open_project_button.setEnabled(True)
                    self._set_controls(self.store.current is not None, reveal_editor=False)
                    if self.store.current:
                        self.filename.setText(self.store.current.source_path.name)
                        state = self.store.current
                        self._pending = self._resume_preview_job(state)
                    else:
                        self.preview.setText("Unable to open this file. Choose another photo or project.")
                        self.preview.set_quality("No photo")
                    self.output_status.setText(f"Open failed: {error}")
                    self.output_status.show()
                    if isinstance(error, SourceMissing):
                        QTimer.singleShot(0, self.locate_project_source)
                elif job.kind in ("coach", "coach_check"):
                    if job.automatic:
                        self.auto_mock.setChecked(False)
                    message = (f"Mock analysis failed: {error}" if job.kind == "coach" else
                               "Coach workflow failed. No edit was applied; analyze again.")
                    self.coach_text.setPlainText(message + "\nEditing remains available.", kind="error")
                elif job.kind == "api_prepare":
                    self.coach_text.setPlainText("Unable to prepare matching previews. Render the current edit and try again.", kind="error")
            elif job.kind == "load":
                self.home.set_busy(False)
                photo, pixels = result
                state = self.store.activate(photo.source_path, photo.metadata["photo_id"], base_rendering="natural_v1")
                self.agent_memory.clear()
                self._pending_follow_up = False
                self._clear_pending_candidate_refinement()
                self._project_path = None
                self.snapshots_panel.clear_name_input()
                self.snapshots_panel.set_feedback("")
                self.presets_panel.clear_name_input()
                if not self._presets_load_error:
                    self._set_preset_feedback("", "")
                for widget in (self.exposure_slider, self.compare, self.wb_mode):
                    widget.blockSignals(True)
                self.exposure_slider.setValue(0)
                self.compare.setChecked(False)
                self.wb_mode.setCurrentIndex(0)
                for spin in self.gains:
                    spin.setValue(1)
                for widget in (self.exposure_slider, self.compare, self.wb_mode):
                    widget.blockSignals(False)
                self.exposure_label.setText("Exposure  +0.00 EV")
                self.store.mark_preview(state)
                self.preview.configure_photo(oriented_size(photo.metadata))
                self.preview.display(pixels)
                self.coach_text.set_preview_pixels(pixels)
                self._show_metadata(photo.metadata)
                self._set_controls(True)
                self.open_button.setEnabled(True)
                self.open_project_button.setEnabled(True)
                self._sync_controls()
                self._sync_compare_labels()
                self._refresh_view_notice()
                self.coach_text.show_ready()
                self._auto_observed = self._auto_edit_key()
                self.status.clear()
                if self.local_controller.overlay_spec() is not None:self.preview.quick_current=False
                self._view_changed()
            elif job.kind == "preview":
                pixels, elapsed, metadata = result
                presented = time.perf_counter()
                self.store.mark_preview(job.snapshot)
                self.preview.display(pixels)
                self.coach_text.set_preview_pixels(pixels)
                self.preview.accept_overlay(metadata.pop('display_overlay',None))
                self._final_frame_binding = self._frame_binding(job.snapshot)
                self.preview.set_quality("Quick preview")
                self._show_metadata(metadata)
                self._apply_compare_source_info(metadata)
                self._record_render_details(job, elapsed, presentation=time.perf_counter() - presented)
                self.status.clear()
                self._view_changed()
                if self._compare_needs_reference():
                    self._request_compare_reference(defer=True)
            elif job.kind == "detail":
                pixels, elapsed, metadata = result
                presented = time.perf_counter()
                frame_applied = self.preview.display_detail(pixels, job.view_request) is not False
                if frame_applied:
                    self._refining_preview = False
                    self.preview.accept_overlay(metadata.pop('display_overlay',None))
                    self._final_frame_binding = self._frame_binding(job.snapshot, job.view_request)
                    self._formal_preview_session = (job.snapshot.photo_id, job.snapshot.session_id)
                    if self.store.preview_revision != job.snapshot.revision:
                        self.store.mark_preview(job.snapshot)
                    self._show_metadata(metadata)
                    self._apply_compare_source_info(metadata)
                    self._record_render_details(job, elapsed, presentation=time.perf_counter() - presented)
                    self.status.clear()
                    if self._compare_needs_reference():
                        self._request_compare_reference(defer=True)
                    options, _ = display_render_spec(job.snapshot, uncropped=self._compare_uncropped)
                    if (
                        not self.preview.has_current_full_frame()
                        and not self._interactive_preview
                        and not self._closing
                        and not self._exporting
                        and self.engine.cache.peek_loaded(job.snapshot.photo_id, options) is not None
                    ):
                        snap = job.snapshot
                        self._pending_backdrop = Job(
                            "backdrop",
                            self._generation,
                            lambda s=snap: self.engine.backdrop(s),
                            snap,
                        )
            elif job.kind == "compare_ref":
                pixels, _, ref_info = result
                self._apply_compare_source_info(ref_info)
                if job.view_request is not None:
                    if self.preview.display_comparison_detail(pixels, job.view_request):
                        self._compare_ref_spec_key = job.compare_key
                        self._compare_ref_detail_gen = job.view_request.generation
                        if job.view_request.rect == (0, 0, *self.preview.full_size):
                            self._compare_ref_quick_ready = True
                        elif self.preview._compare_quick.isNull() and self._compare_needs_reference():
                            self._request_compare_reference(defer=True, force_quick=True)
                else:
                    keep = not self.preview._compare_layers_stale and bool(self.preview._compare_detail_layers)
                    self.preview.display_comparison(pixels, keep_detail=keep)
                    self._compare_ref_spec_key = job.compare_key
                    self._compare_ref_quick_ready = True
            elif job.kind == "backdrop":
                if result is not None:
                    pixels, full_size = result
                    self.preview.display_backdrop(pixels, full_size)
            elif job.kind == "adjusting":
                pixels, elapsed, metadata = result
                presented = time.perf_counter()
                frame_applied = self.preview.display_adjusting(pixels, job.view_request) is not False
                if frame_applied:
                    self.preview.accept_overlay(metadata.pop('display_overlay',None))
                    self._record_render_details(job, elapsed, presentation=time.perf_counter() - presented)
            elif job.kind == "project_load":
                self.store, pixels, metadata = result
                self.agent_memory.clear()
                self._pending_follow_up = False
                self._clear_pending_candidate_refinement()
                self._project_path = self._opening_project
                self.home.set_busy(False)
                if self._project_path is not None:
                    self._update_recent(self._project_path)
                self.snapshots_panel.clear_name_input()
                self.snapshots_panel.set_feedback("")
                self.presets_panel.clear_name_input()
                if not self._presets_load_error:
                    self._set_preset_feedback("", "")
                self.store.mark_preview(self.store.current)
                self.filename.setText(self.store.current.source_path.name)
                self.preview.configure_photo(oriented_size(metadata))
                self.preview.set_composition(self.store.current.composition, distortion=self.store.current.lens_corrections.distortion)
                self.preview.display(pixels)
                self.coach_text.set_preview_pixels(pixels)
                self._show_metadata(metadata)
                self._sync_controls()
                self._sync_compare_labels()
                self.open_button.setEnabled(True)
                self.open_project_button.setEnabled(True)
                self._set_controls(True)
                self._refresh_view_notice()
                self.status.setText(tr("Project restored, including edit history, snapshots, and undo/redo.",
                                       "工程已恢复，包含编辑历史、快照和撤销记录。"))
                self.coach_text.show_ready(project=True)
                self._auto_observed = self._auto_edit_key()
                if self.local_controller.overlay_spec() is not None:self.preview.quick_current=False
                self._view_changed()
                if self.store.load_warnings:
                    self.output_status.setText(" ".join(self.store.load_warnings))
                    self.output_status.show()
            elif job.kind == "wb_pick":
                self._apply_white_balance(result)
                self._set_wb_status("sample")
            elif job.kind == "composition_prepare":
                self.status.clear()
                self.output_status.hide()
                QTimer.singleShot(0, lambda: self._edit_composition(result, job.snapshot))
            elif job.kind == "project_save":
                self._project_path = result
                self.store.mark_saved(job.snapshot.revision, snapshots=job.project_snapshots)
                if result is not None:
                    self._update_recent(result)
                self.output_status.setText(tr(f"Project saved: {result}", f"工程已保存至 {result}"))
                self.output_status.show()
                self.status.clear()
            elif job.kind in ("coach", "coach_check"):
                self._pending_candidate_refinement = None
                self._record_coach_advice(result, job.snapshot.values, spans=getattr(result, "agent_trace", ()))
                self.coach_text.show_feedback(result)
            elif job.kind == "api_prepare":
                # Finish the serial render queue before entering a modal review.
                QTimer.singleShot(0, lambda result=result, job=job: self.review_api_request(result, job))
            elif job.kind == "export":
                from .i18n import get_language
                zh = get_language() == "zh"
                if isinstance(result, tuple) and len(result) == 3:
                    saved_path, (out_w, out_h), used_options = result
                    is_jpeg = Path(saved_path).suffix.lower() in (".jpg", ".jpeg")
                    sharp_zh = {"none": "", "screen": "屏幕", "print": "打印"}[used_options.output_sharpening]
                    if zh:
                        fmt = f"JPEG 质量 {used_options.jpeg_quality}" if is_jpeg else "16 位 TIFF"
                        sharp = f" · 输出锐化：{sharp_zh}" if sharp_zh else ""
                        self.output_status.setText(f"已导出：{saved_path}（{out_w} × {out_h} px · {fmt}{sharp}）")
                    else:
                        fmt = f"JPEG Q{used_options.jpeg_quality}" if is_jpeg else "16-bit TIFF"
                        sharp = f" · Sharpen: {used_options.output_sharpening}" if used_options.output_sharpening != "none" else ""
                        self.output_status.setText(f"Export saved: {saved_path} ({out_w} × {out_h} px · {fmt}{sharp})")
                else:
                    self.output_status.setText(f"已导出：{result}" if zh else f"Export saved: {result}")
                self.status.clear()
                self.output_status.show()
            elif job.kind == "diagnostics":
                self.output_status.setText(f"Diagnostics saved: {result} (not a reopenable project)")
                self.status.clear()
                self.output_status.show()
            if job.kind in ("preview", "detail", "backdrop") and self.pages.currentWidget() is self.home:
                self._refresh_resume_photo()
            if job.kind in ("export", "diagnostics", "project_save", "composition_prepare"):
                self._exporting = False
                self.open_button.setEnabled(True)
                self.open_project_button.setEnabled(True)
                self._set_controls(self.store.current is not None)
                self.coach_response.set_trial_previews_paused(False)
                if self.store.current and self.store.preview_revision != self.store.current.revision:
                    state = self.store.current
                    self._pending = self._resume_preview_job(state)
                else:
                    self._view_changed()
            self._show_version()
            if job.kind in TIMED_JOB_KINDS and error is None and frame_applied and metadata.get('overlay_error'):
                self.view_notice.setText(metadata['overlay_error'])
            elif job.kind in TIMED_JOB_KINDS and error is None and frame_applied and not self._notice_timer.isActive():
                self._refresh_view_notice()
        if job.kind in ("coach", "coach_check", "api_prepare"):
            if not valid:
                self.coach.last_request = None
            self._update_coach_status()
            if self.store.current and not (self._pending or self._pending_detail) and self.store.preview_revision != self.store.current.revision and not self._closing:
                state = self.store.current
                self._pending = self._resume_preview_job(state)
        while not self._closing:
            if self._protected_jobs:
                pending = self._protected_jobs.pop(0)
            elif self._pending:
                pending, self._pending = self._pending, None
            elif self._pending_detail:
                pending, self._pending_detail = self._pending_detail, None
            elif self._pending_compare:
                pending, self._pending_compare = self._pending_compare, None
            elif self._pending_trial_subset:
                pending, self._pending_trial_subset = self._pending_trial_subset, None
            elif self._pending_trial_reference:
                pending, self._pending_trial_reference = self._pending_trial_reference, None
            else:
                pending, self._pending_backdrop = self._pending_backdrop, None
            if pending is None:
                break
            if pending.generation != self._generation:
                if pending.cancel is not None:
                    pending.cancel.set()
                if pending.kind == "wb_pick":
                    self._wb_sampling = False
                    self.pick_wb.setEnabled(self.exposure_slider.isEnabled() and not self._exporting)
                continue
            if pending.kind in ("preview", "detail", "adjusting", "backdrop", "coach", "coach_check", "api_prepare", "composition_prepare", "wb_pick", "trial_subset", "trial_before_ref") and not self.store.accepts(pending.snapshot):
                if pending.cancel is not None:
                    pending.cancel.set()
                if pending.kind == "wb_pick":
                    self._wb_sampling = False
                    self.pick_wb.setEnabled(self.exposure_slider.isEnabled() and not self._exporting)
                continue
            if pending.kind in ("trial_subset", "trial_before_ref"):
                if not self._trial_preview_is_current(pending):
                    if pending.cancel is not None:
                        pending.cancel.set()
                    continue
            if pending.kind == "compare_ref":
                cur = self.store.current
                if (
                    cur is None
                    or not self._compare_needs_reference()
                    or (pending.snapshot.session_id, pending.snapshot.photo_id) != (cur.session_id, cur.photo_id)
                    or pending.compare_key != self._current_compare_spec_key()
                    or (
                        pending.view_request is not None
                        and (
                            pending.view_request.generation != self.preview.view_generation
                            or pending.view_request.full_size != self.preview.full_size
                        )
                    )
                ):
                    continue
            if pending.kind in ("coach", "coach_check", "api_prepare") and pending.coach_token != self._coach_generation:
                continue
            if pending.kind in ("detail", "adjusting") and (
                pending.view_request.generation != self.preview.view_generation
                or pending.view_request.full_size != self.preview.full_size
            ):
                continue
            if pending.kind == "backdrop" and self.preview.has_current_full_frame():
                continue
            self._queue(pending)
            break
        self._update_coach_status()
        if self._closing:
            QTimer.singleShot(0, self.close)

    def _render_metadata_label(self) -> None:
        from .i18n import tr
        metadata = self._metadata
        if not metadata or "visible_size" not in metadata:
            en_default = "Dimensions and shooting information appear after decoding."
            zh_default = "RAW 解码完成后将显示分辨率与拍摄参数。"
            en_loading = "Reading and verifying the source file…"
            zh_loading = "正在读取并校验原始照片文件…"
            cur = self.metadata_label.text()
            if cur in (en_loading, zh_loading):
                self.metadata_label.setText(tr(en_loading, zh_loading))
            else:
                self.metadata_label.setText(tr(en_default, zh_default))
            return
        self.metadata_label.setText(
            f"{metadata.get('make', '—')} {metadata.get('model', '—')}\n"
            + tr(
                f"RAW visible area {metadata['visible_size'][0]} × {metadata['visible_size'][1]}\n"
                f"Orientation code {metadata.get('orientation_flip', '—')}\n"
                f"ISO {metadata.get('iso', '—')}  ·  f/{metadata.get('aperture', '—')}\n"
                f"Shutter {metadata.get('exposure_seconds', '—')} s  ·  {metadata.get('focal_length_mm', '—')} mm\n"
                f"{metadata.get('lens', '')}",
                f"RAW 可见区域 {metadata['visible_size'][0]} × {metadata['visible_size'][1]}\n"
                f"方向代码 {metadata.get('orientation_flip', '—')}\n"
                f"ISO {metadata.get('iso', '—')}  ·  f/{metadata.get('aperture', '—')}\n"
                f"快门 {metadata.get('exposure_seconds', '—')} 秒  ·  {metadata.get('focal_length_mm', '—')} mm\n"
                f"{metadata.get('lens', '')}",
            )
        )

    def _render_preview_details_labels(self) -> None:
        from .i18n import tr
        if self.store.current:
            self.version_label.setText(tr(
                f"State v{self.store.current.revision} / Preview v{self.store.preview_revision}",
                f"状态 v{self.store.current.revision} / 预览 v{self.store.preview_revision}",
            ))
        else:
            self.version_label.setText(tr("State — / Preview —", "状态 — / 预览 —"))
        info = self._last_render_details_info
        if info is None:
            cur = self.render_details.text()
            if cur in ("Waiting for the new photo.", "等待新照片渲染…"):
                self.render_details.setText(tr("Waiting for the new photo.", "等待新照片渲染…"))
            else:
                self.render_details.setText(tr("No preview rendered yet.", "尚未渲染预览。"))
            return
        job_kind, revision, elapsed, is_baseline, snap_name = info
        mode_label = (
            tr("Baseline", "原片基准")
            if is_baseline
            else tr(f"Snapshot ({snap_name})", f"快照 ({snap_name})") if snap_name
            else tr("Edited", "编辑效果")
        )
        kind_label = (
            tr("Full detail", "完整细节") if job_kind == "detail" else tr("Quick preview", "快速预览")
        )
        self.render_details.setText(
            f"{kind_label} · v{revision}\n"
            + tr(f"Worker time: {elapsed * 1000:.0f} ms\n", f"工作线程耗时：{elapsed * 1000:.0f} ms\n")
            + f"{mode_label} · {self.preview.zoom * 100:.0f}% · DPR {self.preview.devicePixelRatioF():g}"
        )

    def _show_metadata(self, metadata: dict) -> None:
        self._metadata = metadata
        state = self.store.current
        snap_name = state.compare_snapshot.name if (state and state.compare_snapshot is not None) else None
        self.histogram.display(
            metadata.get("display_histogram"),
            baseline=bool(state and state.compare_baseline),
            snapshot_name=snap_name,
        )
        self._metadata_binding = None if state is None else {
            "photo_id": state.photo_id, "session_id": state.session_id,
            "preview_revision": self.store.preview_revision,
            "is_baseline": state.compare_baseline,
            "compare_snapshot_id": state.compare_snapshot_id,
        }
        self._render_metadata_label()

    def _show_version(self) -> None:
        self._render_preview_details_labels()
        self._refresh_history()

    def _record_render_details(self, job, elapsed, presentation=None):
        snap_name = job.snapshot.compare_snapshot.name if job.snapshot.compare_snapshot is not None else None
        self._render_diagnostics = {"kind": job.kind, "revision": job.snapshot.revision,
            "elapsed_ms": round(elapsed * 1000, 1), "baseline": job.snapshot.compare_baseline,
            "compare_snapshot_id": job.snapshot.compare_snapshot_id,
            "view_generation": self.preview.view_generation, "zoom": self.preview.zoom,
            "dpr": self.preview.devicePixelRatioF()}
        # Detailed timing stays in diagnostics; stage totals are summed worker
        # time across strips and can exceed elapsed wall time.
        if job.timing:
            self._render_diagnostics.update(job.timing)
        if presentation is not None:
            self._render_diagnostics["presentation_ms"] = round(presentation * 1000, 1)
        self._last_render_details_info = (
            job.kind, job.snapshot.revision, elapsed, bool(job.snapshot.compare_baseline), snap_name
        )
        self._render_preview_details_labels()

    def _show_preview_details(self):
        self.preview_details.show()
        self.preview_details.raise_()

    def _sync_comparison_buttons(self):
        baseline = bool(self.store.current and self.store.current.compare_baseline)
        comparing_snapshot = bool(self.store.current and self.store.current.compare_snapshot is not None)
        split = bool(self.store.current and self._split_compare)
        self.compare.blockSignals(True)
        self.compare.setChecked(baseline and not split)
        self.compare.blockSignals(False)
        self.split_compare_button.blockSignals(True)
        self.split_compare_button.setChecked(split)
        self.split_compare_button.blockSignals(False)
        self.edited_button.setChecked(not baseline and not comparing_snapshot and not split)

    def _sync_snapshots(self, *, selected_id: str | None = None) -> None:
        if not hasattr(self, "snapshots_panel"):
            return
        state = self.store.current
        active_snap_id = None
        if state is not None:
            active_snap_id = state.compare_snapshot_id or (self._compare_ref_snapshot_id if self._split_compare else None)
        self.snapshots_panel.set_snapshots(
            self.store.snapshots if state else (),
            compare_snapshot_id=active_snap_id,
            selected_id=selected_id,
        )

    def _compare_ref_target(self):
        state = self.store.current
        if state is None:
            return None
        snap_id = self._compare_ref_snapshot_id or state.compare_snapshot_id
        if snap_id:
            snap = next((s for s in self.store.snapshots if s.id == snap_id), None)
            if snap is not None:
                return snap
            if self._compare_ref_snapshot_id == snap_id:
                self._compare_ref_snapshot_id = None
        return None

    def _call_engine_render(self, state: ProbeState, *, ref_mode: str, uncropped: bool):
        if "render" in self.engine.__dict__:
            return self.engine.render(state)
        return self.engine.render(state, compare_ref_mode=ref_mode, compare_uncropped=uncropped)

    def _call_engine_detail(self, state: ProbeState, request: DetailRequest, *, ref_mode: str, uncropped: bool):
        if "detail" in self.engine.__dict__:
            return self.engine.detail(state, request)
        return self.engine.detail(state, request, compare_ref_mode=ref_mode, compare_uncropped=uncropped)

    def _call_engine_render_reference(
        self,
        state: ProbeState,
        ref_snapshot=None,
        request: DetailRequest | None = None,
        *,
        ref_mode: str,
        uncropped: bool,
    ):
        if "render_reference" in self.engine.__dict__:
            if request is not None:
                return self.engine.render_reference(state, ref_snapshot, request)
            return self.engine.render_reference(state, ref_snapshot)
        return self.engine.render_reference(state, ref_snapshot, request, ref_mode=ref_mode, uncropped=uncropped)

    def _apply_compare_source_info(self, info) -> None:
        if not isinstance(info, dict) or "compare_source" not in info:
            return
        src = str(info.get("compare_source") or "")
        reason = str(info.get("compare_fallback_reason") or "")
        if src == self._compare_resolved_source and reason == self._compare_fallback_reason:
            return
        self._compare_resolved_source = src
        self._compare_fallback_reason = reason
        self._sync_compare_labels()
        self._refresh_view_notice()

    def _compare_before_text(self, zh: bool) -> tuple[str, str]:
        """Return (short_label, fallback_suffix) for the active non-snapshot Before reference."""
        state = self.store.current
        cropped = bool(
            self._compare_uncropped
            and state is not None
            and (state.composition != Composition() or state.lens_corrections.distortion != 0.0)
        )
        uncrop_suffix = ("（未裁剪）" if zh else " (uncropped)") if cropped else ""
        if self._compare_ref_mode == "raw_baseline":
            return (("RAW 初始显影" if zh else "RAW baseline") + uncrop_suffix), ""
        # camera_as_shot mode
        if self._compare_resolved_source in ("embedded_jpeg", "embedded_bitmap"):
            return (("拍照原片" if zh else "Camera as-shot") + uncrop_suffix), ""
        if self._compare_resolved_source == "raw_baseline_fallback":
            suffix = (
                "（无相机内嵌预览，已回退 RAW 基准）"
                if zh
                else " (Camera preview unavailable; using RAW baseline)"
            )
            return (("RAW 基准" if zh else "Baseline") + uncrop_suffix), suffix
        # Before first resolution in camera_as_shot mode: label as Camera as-shot.
        return (("拍照原片" if zh else "Camera as-shot") + uncrop_suffix), ""

    def _sync_compare_ref_menu(self) -> None:
        if hasattr(self, "compare_ref_actions"):
            for mode_id, act in self.compare_ref_actions.items():
                act.blockSignals(True)
                act.setChecked(mode_id == self._compare_ref_mode)
                act.blockSignals(False)
        if hasattr(self, "compare_uncropped_action"):
            self.compare_uncropped_action.blockSignals(True)
            self.compare_uncropped_action.setChecked(self._compare_uncropped)
            self.compare_uncropped_action.blockSignals(False)

    def set_compare_reference_mode(self, mode: str) -> None:
        if mode not in COMPARE_REFERENCE_MODES:
            raise ValueError(f"Unknown compare reference mode: {mode}")
        if mode == self._compare_ref_mode:
            self._sync_compare_ref_menu()
            return
        self._compare_ref_mode = mode
        self._compare_resolved_source = ""
        self._compare_fallback_reason = ""
        self._sync_compare_ref_menu()
        self._sync_compare_labels()
        self._refresh_view_notice()
        state = self.store.current
        if state is None or self._exporting:
            return
        if self._compare_needs_reference():
            self._compare_ref_spec_key = None
            self._compare_ref_quick_ready = False
            self._compare_ref_detail_gen = None
            self.preview.clear_comparison_buffers()
            self._request_compare_reference()
        elif state.compare_baseline:
            self.request_preview()

    def set_compare_uncropped(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._compare_uncropped:
            self._sync_compare_ref_menu()
            return
        self._compare_uncropped = enabled
        self._sync_compare_ref_menu()
        state = self.store.current
        if state is None or self._exporting:
            self._sync_compare_labels()
            self._refresh_view_notice()
            return
        has_crop = state.composition != Composition() or state.lens_corrections.distortion != 0.0
        if enabled and has_crop and self._split_compare:
            # Uncropped full original cannot pixel-align in Split Wipe; switch cleanly to full Before view.
            self.change_compare(True)
            return
        self._sync_compare_labels()
        self._refresh_view_notice()
        if state.compare_baseline:
            self.request_preview()
        elif self._compare_needs_reference():
            self._compare_ref_spec_key = None
            self._compare_ref_quick_ready = False
            self._compare_ref_detail_gen = None
            self.preview.clear_comparison_buffers()
            self._request_compare_reference()

    def _current_compare_spec_key(self):
        state = self.store.current
        if state is None:
            return None
        ref_snap = self._compare_ref_target()
        uncropped = bool(self._compare_uncropped and ref_snap is None and not self._split_compare)
        options, values = comparison_reference_spec(state, ref_snap, uncropped=uncropped)
        target_id = f"snap:{ref_snap.id}" if ref_snap is not None else f"{self._compare_ref_mode}:{int(uncropped)}"
        return (state.photo_id, state.session_id, target_id, options, values)

    def _compare_needs_reference(self) -> bool:
        return bool(
            self.store.current
            and not self._closing
            and not self._exporting
            and (self._split_compare or self._hold_before)
        )

    def _sync_compare_labels(self, *, failed: bool = False) -> None:
        from .i18n import get_language
        zh = get_language() == "zh"
        snap = self._compare_ref_target()
        if snap is not None:
            short = snap.name if len(snap.name) <= 18 else snap.name[:17] + "…"
            before = f"快照: {short}" if zh else f"A/B: {short}"
            if failed:
                loading = f"无法加载快照: {short}" if zh else f"Reference unavailable: {short}"
            else:
                loading = f"正在加载快照: {short}…" if zh else f"Loading {short}…"
        else:
            before, _ = self._compare_before_text(zh)
            if failed:
                loading = f"{before}不可用" if zh else f"{before} unavailable"
            else:
                loading = f"正在加载{before}…" if zh else f"Loading {before}…"
        after = "修后" if zh else "After"
        self.preview.set_comparison_labels(before, after, loading)

    def _stop_preview_gestures(self) -> None:
        self._finish_gesture()
        self._interactive_preview = False
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._settle_timer.stop()
        self._pending_backdrop = None
        if hasattr(self, "preview") and hasattr(self.preview, "_cancel_coach_roi_drag"):
            self.preview._cancel_coach_roi_drag()

    def _teardown_split_compare(self) -> None:
        self._split_compare = False
        self._compare_ref_snapshot_id = None
        self._pending_compare = None
        if (
            self._active is not None
            and self._active[1].kind == "compare_ref"
            and self._active[1].cancel is not None
        ):
            self._active[1].cancel.set()
        self.preview.set_compare_mode("single")

    def _reset_comparison_ui(self) -> None:
        self._split_compare = False
        self._hold_before = False
        self._compare_ref_snapshot_id = None
        self._compare_ref_spec_key = None
        self._compare_ref_quick_ready = False
        self._compare_ref_detail_gen = None
        self._compare_uncropped = False
        self._compare_resolved_source = ""
        self._compare_fallback_reason = ""
        self._pending_compare = None
        self._sync_compare_ref_menu()
        if hasattr(self, "hold_before_button"):
            self._set_hold_button_visual(False)
        self.preview.set_hold_before(False)
        self.preview.set_compare_mode("single")
        self.preview.clear_comparison_buffers()
        self._sync_compare_labels()
        if hasattr(self, "split_compare_button"):
            self._sync_comparison_buttons()

    def _set_hold_button_visual(self, holding: bool) -> None:
        self.hold_before_button.setDown(holding)
        if bool(self.hold_before_button.property("holding")) != holding:
            self.hold_before_button.setProperty("holding", holding)
            self.hold_before_button.style().unpolish(self.hold_before_button)
            self.hold_before_button.style().polish(self.hold_before_button)
            self.hold_before_button.update()

    def _sync_compare_buffer_for_spec(self, spec_key) -> None:
        old_key = self._compare_ref_spec_key
        if old_key == spec_key:
            return
        if old_key is not None and spec_key is not None:
            only_distortion = (
                old_key[:4] == spec_key[:4]
                and old_key[4].composition == spec_key[4].composition
                and old_key[4].base_rendering == spec_key[4].base_rendering
                and old_key[4].lens_corrections.distortion != spec_key[4].lens_corrections.distortion
            )
            if only_distortion:
                self.preview.invalidate_comparison_buffers()
            else:
                self.preview.clear_comparison_buffers()
        else:
            self.preview.clear_comparison_buffers()
        self._compare_ref_spec_key = spec_key
        self._compare_ref_quick_ready = False
        self._compare_ref_detail_gen = None

    def _build_compare_reference_job(self, *, force_detail: bool = False, force_quick: bool = False) -> Job | None:
        if not self._compare_needs_reference():
            return None
        state = self.store.current
        assert state is not None
        ref_snap = self._compare_ref_target()
        spec_key = self._current_compare_spec_key()
        self._sync_compare_buffer_for_spec(spec_key)
        want_detail = (not force_quick) and (
            force_detail
            or self.preview.needs_detail()
            or self._refining_preview
            or self._has_formal_preview(state)
        )
        active_is_live_compare = (
            self._active is not None
            and self._active[1].kind == "compare_ref"
            and not (self._active[1].cancel is not None and self._active[1].cancel.is_set())
            and self._active[1].compare_key == spec_key
        )
        if want_detail:
            gen = self.preview.view_generation
            if self.preview.has_comparison_detail(gen):
                if (
                    self.preview._compare_quick.isNull()
                    and not self.preview.has_comparison_full_frame()
                    and not self._compare_ref_quick_ready
                ):
                    want_detail = False
                else:
                    return None
        if want_detail:
            req = self.preview.detail_request()
            if (
                active_is_live_compare
                and self._active[1].view_request is not None
                and self._active[1].view_request.generation == req.generation
            ):
                return None
            if (
                self._pending_compare is not None
                and self._pending_compare.compare_key == spec_key
                and self._pending_compare.view_request is not None
                and self._pending_compare.view_request.generation == req.generation
            ):
                return None
            ref_mode = self._compare_ref_mode
            uncropped = bool(self._compare_uncropped and ref_snap is None and not self._split_compare)
            return Job(
                "compare_ref",
                self._generation,
                lambda s=state, rs=ref_snap, r=req, rm=ref_mode, uc=uncropped: self._call_engine_render_reference(
                    s, rs, r, ref_mode=rm, uncropped=uc
                ),
                state,
                view_request=req,
                compare_key=spec_key,
            )
        if self._compare_ref_quick_ready and not self.preview._compare_quick.isNull():
            return None
        if active_is_live_compare and self._active[1].view_request is None:
            return None
        if (
            self._pending_compare is not None
            and self._pending_compare.compare_key == spec_key
            and self._pending_compare.view_request is None
        ):
            return None
        ref_mode = self._compare_ref_mode
        uncropped = bool(self._compare_uncropped and ref_snap is None and not self._split_compare)
        return Job(
            "compare_ref",
            self._generation,
            lambda s=state, rs=ref_snap, rm=ref_mode, uc=uncropped: self._call_engine_render_reference(
                s, rs, ref_mode=rm, uncropped=uc
            ),
            state,
            compare_key=spec_key,
        )

    def _request_compare_reference(
        self, *, force_detail: bool = False, force_quick: bool = False, defer: bool = False
    ) -> None:
        job = self._build_compare_reference_job(force_detail=force_detail, force_quick=force_quick)
        if job is None:
            return
        if defer:
            if job.cancel is None:
                job.cancel = threading.Event()
            self._pending_compare = job
            return
        self._queue(job)

    def set_split_compare(self, checked: bool) -> None:
        checked = bool(checked)
        if not self.store.current or self._exporting:
            self._sync_comparison_buttons()
            return
        if checked == self._split_compare:
            return
        self._stop_preview_gestures()
        if not checked:
            self._teardown_split_compare()
            self._sync_comparison_buttons()
            self._sync_snapshots()
            self._sync_compare_labels()
            self._refresh_view_notice()
            return

        had_full_compare = (
            self.store.current.compare_baseline
            or self.store.current.compare_snapshot is not None
        )
        if self.store.current.compare_snapshot is not None:
            self._compare_ref_snapshot_id = self.store.current.compare_snapshot_id
            self.store.set_compare_snapshot(None)
        if self.store.current and self.store.current.compare_baseline:
            self.store.set_compare(False)
        if self.pick_wb.isChecked():
            self.pick_wb.setChecked(False)
        if hasattr(self, "coach_roi_button") and self.coach_roi_button.isChecked():
            self.coach_roi_button.setChecked(False)
        if self.local_gradients.edit_on_photo.isChecked():
            self.local_gradients.edit_on_photo.setChecked(False)
        if self.spots_editor.edit_on_photo.isChecked():
            self.spots_editor.edit_on_photo.setChecked(False)
        self._split_compare = True
        self._sync_comparison_buttons()
        self._sync_snapshots()
        self._sync_compare_labels()
        self._refresh_view_notice()
        self._invalidate_coach(keep_reference=True)
        self.preview.set_compare_mode("split")
        if had_full_compare:
            self.request_preview()
        else:
            self._request_compare_reference()

    def _set_hold_before(self, active: bool) -> None:
        active = bool(active)
        if active and (
            not self.store.current
            or self._exporting
            or not self.hold_before_button.isEnabled()
        ):
            self._set_hold_button_visual(False)
            self.preview.set_hold_before(False)
            return
        if active == self._hold_before and self.preview.hold_before == active:
            return
        self._hold_before = active
        self._set_hold_button_visual(active)
        self._sync_compare_labels()
        self.preview.set_hold_before(active)
        self._refresh_view_notice()
        if active:
            self._request_compare_reference()

    def _refresh_view_notice(self) -> None:
        state = self.store.current
        from .i18n import get_language, tr
        zh = get_language() == "zh"
        if state and self._hold_before:
            snap = self._compare_ref_target()
            if snap is not None:
                short_name = snap.name if len(snap.name) <= 18 else snap.name[:17] + "…"
                text = f"按住查看快照：{short_name}" if zh else f"Peeking snapshot: {short_name}"
            else:
                before_lbl, fallback_suffix = self._compare_before_text(zh)
                text = (f"按住查看{before_lbl}" if zh else f"Peeking: {before_lbl}") + fallback_suffix
            self.view_notice.setText(text)
            return
        if state and state.compare_baseline:
            before_lbl, fallback_suffix = self._compare_before_text(zh)
            text = (f"对比参考：{before_lbl}" if zh else f"Viewing: {before_lbl}") + fallback_suffix
            self.view_notice.setText(text)
            return
        if state and state.compare_snapshot is not None:
            snap = state.compare_snapshot
            short_name = snap.name if len(snap.name) <= 18 else snap.name[:17] + "…"
            geom_aligned = (
                snap.values.composition != state.composition
                or snap.values.lens_corrections.distortion != state.lens_corrections.distortion
            )
            if zh:
                text = f"A/B 对比：{short_name}" + ("（已对齐当前构图）" if geom_aligned else "")
            else:
                text = f"Comparing A/B: {short_name}" + (" (aligned crop)" if geom_aligned else "")
            self.view_notice.setText(text)
            return
        if state and self._split_compare:
            snap = self._compare_ref_target()
            if snap is not None:
                short_name = snap.name if len(snap.name) <= 18 else snap.name[:17] + "…"
                text = f"分屏对比：{short_name} | 编辑效果" if zh else f"Split wipe: {short_name} | Edited"
            else:
                before_lbl, fallback_suffix = self._compare_before_text(zh)
                text = (
                    f"分屏对比：{before_lbl} | 编辑效果"
                    if zh
                    else f"Split wipe: {before_lbl} | Edited"
                ) + fallback_suffix
            self.view_notice.setText(text)
            return
        self.local_controller.show_notice()
        if not self.view_notice.text() and self.preview.channel_clipping_mode == "rgb":
            self.view_notice.setText(
                tr(
                    "RGB clip · R/G/B highs · Slate: all 255 · Blue: 0",
                    "分通道溢出 · R/G/B高光 · 灰:全255 · 蓝:0",
                )
            )
        if not self.view_notice.text() and self.spots_editor.edit_on_photo.isChecked():
            self.view_notice.setText(tr("Spot removal overlay · display only", "污点修复标记 · 仅用于显示"))

    def _on_channel_clipping_toggled(self, enabled: bool) -> None:
        if enabled:
            had_worker_overlay = (
                self.clipping.isChecked()
                or self.local_gradients.show_mask.isChecked()
                or not self.preview._overlay.isNull()
            )
            if self.local_gradients.show_mask.isChecked():
                self.local_gradients.show_mask.blockSignals(True)
                self.local_gradients.show_mask.setChecked(False)
                self.local_gradients.show_mask.blockSignals(False)
            if self.clipping.isChecked():
                self.clipping.blockSignals(True)
                self.clipping.setChecked(False)
                self.clipping.blockSignals(False)
            if had_worker_overlay:
                self.preview.overlay_generation += 1
                self.preview.clear_overlay()
                if self.store.current is not None and not self._exporting:
                    stale_jobs = [
                        j
                        for j in (
                            self._active[1] if self._active is not None else None,
                            self._pending,
                            self._pending_detail,
                        )
                        if j is not None
                        and j.kind in TIMED_JOB_KINDS
                        and j.overlay_generation != self.preview.overlay_generation
                    ]
                    if (
                        self.store.preview_revision != self.store.current.revision
                        or any(j.kind in ("preview", "adjusting") for j in stale_jobs)
                    ):
                        self.request_preview(interactive=self.store.gesture_active)
                    elif any(j.kind == "detail" for j in stale_jobs):
                        self.request_detail()
            self.preview.set_channel_clipping_mode("rgb")
        else:
            self.preview.set_channel_clipping_mode("off")
        self._refresh_view_notice()

    def _ensure_edited_view(self):
        state = self.store.current
        if state and (state.compare_baseline or state.compare_snapshot is not None):
            # Do this before begin_drag: set_compare / set_compare_snapshot ends an existing transaction.
            if state.compare_baseline:
                self.store.set_compare(False)
            if self.store.current and self.store.current.compare_snapshot is not None:
                self.store.set_compare_snapshot(None)
            self._sync_comparison_buttons()
            self._sync_snapshots()
            from .i18n import tr
            self.view_notice.setText(tr("Showing edited photo", "当前显示编辑效果"))
            self._notice_timer.start()

    def _begin_parameter_gesture(self, name):
        if self.store.current and not self._exporting:
            self._ensure_edited_view()
            self.store.begin_drag(name)
            self._gesture_preview_edge = ADJUSTING_MAX_EDGE
            self._native_detail_preview = name == "detail" or self.store.current.detail.active
            # Even a press without a value change has switched the display mode.
            self._after_edit(interactive=True)

    def change_exposure(self, value: int) -> None:
        if not self.store.current or self._exporting:
            return
        self._ensure_edited_view()
        self.store.set_exposure(value / 100.0)
        self.exposure_label.setText(f"Exposure  {value / 100:+.2f} EV")
        self._after_edit(interactive=True)

    def _reset_slider_parameter(self, name: str, default: float) -> None:
        if not self.store.current or self._exporting:
            return
        slider = self.exposure_slider if name == "exposure_ev" else self.adjustment_sliders.get(name)
        if slider is not None and slider.isSliderDown():
            slider.setSliderDown(False)
            self._finish_gesture()
        elif self.store.gesture_active and getattr(self.store, "_transaction_parameter", None) == name:
            self._finish_gesture()
        if getattr(self.store.current.values, name) != default:
            self.change_parameter(name, default, sync=True)

    def _reset_balance_draft(self, index: int) -> None:
        if not 0 <= index < len(self.balance_sliders):
            return
        slider = self.balance_sliders[index]
        if slider.isSliderDown():
            slider.setSliderDown(False)
        if slider.value() != 0:
            slider.setValue(0)

    def change_wb(self) -> None:
        if not self.store.current or self._exporting or self._wb_draft_error:
            return
        options = RawOptions("custom" if self.wb_mode.currentIndex() else "camera",
                             tuple(spin.value() for spin in self.gains))
        # The picker stores full precision. Reapplying untouched rounded fields
        # must not introduce a tiny extra WB edit or throw away that precision.
        applied = self.store.current.raw_options
        if options.wb_mode == applied.wb_mode and all(
                spin.value() == round(value, spin.decimals()) for spin, value in zip(self.gains, applied.wb_gains)):
            options = applied
        self._apply_white_balance(options)

    def _apply_white_balance(self, options):
        self._ensure_edited_view()
        self.store.set_whitebalance(options)
        self._sync_controls()
        self._after_edit()
        self.status.setText("Applying white balance in the background…")

    def change_compare(self, checked: bool) -> None:
        if self.store.current:
            self._stop_preview_gestures()
            if hasattr(self, "coach_roi_button") and self.coach_roi_button.isChecked():
                self.coach_roi_button.setChecked(False)
            was_split = self._split_compare
            had_full_compare = (
                self.store.current.compare_baseline
                or self.store.current.compare_snapshot is not None
            )
            if was_split:
                self._teardown_split_compare()
            if not checked and self.store.current.compare_snapshot is not None:
                self.store.set_compare_snapshot(None)
            self.store.set_compare(checked)
            self._sync_comparison_buttons()
            self._sync_snapshots()
            self._sync_compare_labels()
            self._refresh_view_notice()
            self._invalidate_coach(keep_reference=True)
            if checked or had_full_compare or not was_split:
                self.request_preview()

    def save_named_snapshot(self, name: str) -> None:
        if not self.store.current or self._exporting or not self.snapshots_panel.isEnabled():
            return
        self._finish_gesture()
        self.change_goal()
        try:
            snapshot = self.store.save_snapshot(name)
        except ValueError as error:
            self.snapshots_panel.set_feedback(str(error), error=True)
            self.status.setText(str(error))
            return
        self.snapshots_panel.clear_name_input()
        self.snapshots_panel.set_feedback("")
        self._sync_snapshots(selected_id=snapshot.id)
        self._refresh_history()
        from .i18n import get_language
        zh = get_language() == "zh"
        self.status.setText(
            f"已保存快照：{snapshot.name}" if zh else f"Saved snapshot: {snapshot.name}"
        )

    def delete_named_snapshot(self, snapshot_id: str) -> None:
        if not self.store.current or self._exporting or not self.snapshots_panel.isEnabled():
            return
        self._finish_gesture()
        was_comparing = self.store.current.compare_snapshot_id == snapshot_id
        was_split_ref = self._split_compare and self._compare_ref_snapshot_id == snapshot_id
        try:
            removed = self.store.delete_snapshot(snapshot_id)
        except ValueError as error:
            self.snapshots_panel.set_feedback(str(error), error=True)
            return
        if was_split_ref:
            self._compare_ref_snapshot_id = None
        self.snapshots_panel.set_feedback("")
        self._sync_comparison_buttons()
        self._sync_snapshots()
        self._sync_compare_labels()
        self._refresh_view_notice()
        self._refresh_history()
        if was_comparing:
            self._invalidate_coach(keep_reference=True)
            self.request_preview()
        elif was_split_ref:
            self._request_compare_reference()
        from .i18n import get_language
        zh = get_language() == "zh"
        self.status.setText(
            f"已删除快照：{removed.name}" if zh else f"Deleted snapshot: {removed.name}"
        )

    def restore_named_snapshot(self, snapshot_id: str) -> None:
        if not self.store.current or self._exporting or not self.snapshots_panel.isEnabled():
            return
        self._finish_gesture()
        was_comparing = (
            self.store.current.compare_baseline
            or self.store.current.compare_snapshot is not None
        )
        try:
            snap = self.store.get_snapshot(snapshot_id)
            changed = self.store.restore_snapshot(snapshot_id)
        except ValueError as error:
            self.snapshots_panel.set_feedback(str(error), error=True)
            return
        self.snapshots_panel.set_feedback("")
        self._sync_controls()
        self._sync_compare_labels()
        self._refresh_view_notice()
        if changed or was_comparing:
            self._after_edit()
        elif self._split_compare:
            self._request_compare_reference()
        from .i18n import get_language
        zh = get_language() == "zh"
        self.status.setText(
            native_shortcut_text(
                f"已恢复快照：{snap.name}（Ctrl+Z 可撤销）" if zh else f"Restored snapshot: {snap.name} · Undo (Ctrl+Z) reverts"
            )
            if changed
            else (f"当前已与快照“{snap.name}”一致" if zh else f"Current edits already match snapshot: {snap.name}")
        )

    def change_compare_snapshot(self, snapshot_id: str | None) -> None:
        if not self.store.current or self._exporting or not self.snapshots_panel.isEnabled():
            return
        self._finish_gesture()
        self._interactive_preview = False
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._settle_timer.stop()
        self._pending_backdrop = None
        if hasattr(self, "coach_roi_button") and self.coach_roi_button.isChecked():
            self.coach_roi_button.setChecked(False)
        if self._split_compare:
            if snapshot_id is not None:
                try:
                    snap = self.store.get_snapshot(snapshot_id)
                except ValueError as error:
                    self.snapshots_panel.set_feedback(str(error), error=True)
                    self._sync_snapshots()
                    return
                self._compare_ref_snapshot_id = snap.id
            else:
                self._compare_ref_snapshot_id = None
            self.snapshots_panel.set_feedback("")
            self._sync_comparison_buttons()
            self._sync_snapshots(selected_id=snapshot_id)
            self._sync_compare_labels()
            self._refresh_view_notice()
            self._invalidate_coach(keep_reference=True)
            self._request_compare_reference()
            from .i18n import get_language
            zh = get_language() == "zh"
            if self._compare_ref_snapshot_id is not None:
                snap_name = self.store.get_snapshot(self._compare_ref_snapshot_id).name
                self.status.setText(f"分屏 A/B 对比：{snap_name}" if zh else f"Split A/B: {snap_name}")
            else:
                self.status.setText("分屏参考切换为原片基准" if zh else "Split reference: Baseline")
            return
        try:
            self.store.set_compare_snapshot(snapshot_id)
        except ValueError as error:
            self.snapshots_panel.set_feedback(str(error), error=True)
            self._sync_snapshots()
            return
        self.snapshots_panel.set_feedback("")
        self._sync_comparison_buttons()
        self._sync_snapshots(selected_id=snapshot_id)
        self._sync_compare_labels()
        self._refresh_view_notice()
        self._invalidate_coach(keep_reference=True)
        self.request_preview()
        from .i18n import get_language
        zh = get_language() == "zh"
        if self.store.current.compare_snapshot is not None:
            snap_name = self.store.current.compare_snapshot.name
            self.status.setText(f"A/B 对比：{snap_name}" if zh else f"Comparing A/B: {snap_name}")
        else:
            self.status.setText("已切回编辑效果" if zh else "Returned to edited view")

    def request_preview(self, *, interactive=False) -> None:
        if self.store.current and not self._exporting and not self._closing:
            if not interactive:
                self._interactive_preview = False
                self._settle_timer.stop()
                self._refining_preview |= self._has_formal_preview(self.store.current)
            self._stop_detail()
            state = self.store.current
            uncropped_view = bool(state.compare_baseline and self._compare_uncropped)
            self.preview.set_composition(
                Composition() if uncropped_view else state.composition,
                distortion=0.0 if uncropped_view else state.lens_corrections.distortion,
            )
            self.preview.invalidate_edit("Adjusting" if interactive else "Refining")
            self.histogram.mark_updating()
            self._show_version()
            ref_mode = self._compare_ref_mode
            if interactive:
                if self._gesture_preview_edge is None:
                    self._gesture_preview_edge = ADJUSTING_MAX_EDGE
                request = replace(self.preview.detail_request(), adjusting_edge=self._gesture_preview_edge,
                                  native_detail=self._native_detail_preview)
                self.preview.set_quality("Adjusting")
                self._queue(Job("adjusting", self._generation, lambda: self.engine.adjusting(state, request),
                                state, view_request=request))
                return
            options, _ = display_render_spec(state, uncropped=uncropped_view)
            if (self._refining_preview or (self.preview.needs_detail() and
                    self.engine.cache.full_identity == (state.photo_id, options))):
                # Refine gestures through the formal path even at Fit. A cold
                # full decode is paid once, not replaced with a false detail label.
                request = self.preview.detail_request()
                self._queue(Job(
                    "detail", self._generation,
                    lambda s=state, r=request, rm=ref_mode, uc=uncropped_view: self._call_engine_detail(
                        s, r, ref_mode=rm, uncropped=uc
                    ),
                    state, view_request=request,
                ))
            else:
                self._queue(Job(
                    "preview", self._generation,
                    lambda s=state, rm=ref_mode, uc=uncropped_view: self._call_engine_render(
                        s, ref_mode=rm, uncropped=uc
                    ),
                    state,
                ))

    def _has_formal_preview(self, state):
        """Keep settled quality for this photo session across passive refreshes."""
        return (state is not None and
                self._formal_preview_session == (state.photo_id, state.session_id))

    def _resume_preview_job(self, state):
        """Resume the intended final quality after output/coach work drops a render."""
        self._refining_preview |= self._has_formal_preview(state)
        ref_mode = self._compare_ref_mode
        uncropped_view = bool(state.compare_baseline and self._compare_uncropped)
        if self._refining_preview:
            request = self.preview.detail_request()
            return Job(
                "detail", self._generation,
                lambda s=state, r=request, rm=ref_mode, uc=uncropped_view: self._call_engine_detail(
                    s, r, ref_mode=rm, uncropped=uc
                ),
                state, view_request=request,
            )
        return Job(
            "preview", self._generation,
            lambda s=state, rm=ref_mode, uc=uncropped_view: self._call_engine_render(
                s, ref_mode=rm, uncropped=uc
            ),
            state,
        )

    def _view_status(self) -> None:
        from .i18n import get_language
        zh = get_language() == "zh"
        if zh:
            zoom_text = f"适应 · {self.preview.zoom * 100:.0f}%" if self.preview.fit_mode else f"{self.preview.zoom * 100:.0f}%"
        else:
            zoom_text = self.preview.zoom_text
        self.zoom_label.setText(zoom_text)
        quality = self.preview.quality
        if zh:
            detail_map = {
                "No photo": "无照片",
                "Quick preview": "快速预览",
                "Full detail": "完整细节",
                "Adjusting": "调节中",
                "Refining": "精修渲染中",
                "Loading detail": "加载细节中…",
                "Opening photo…": "正在打开照片…",
                "Detail unavailable": "细节不可用",
                "Adjustment preview unavailable": "调节预览不可用",
            }
            self.detail_label.setText(detail_map.get(quality, quality))
        else:
            detail_map = {
                "Loading detail": "Loading detail…",
                "Adjustment preview unavailable": "Preview unavailable",
            }
            self.detail_label.setText(detail_map.get(quality, quality))
        self.detail_busy.setVisible(quality in ("Loading detail", "Refining", "Opening photo…"))
        self.fit_button.setChecked(self.preview.fit_mode)
        self.actual_size_button.setChecked(not self.preview.fit_mode and abs(self.preview.zoom - 1.0) < 1e-4)
        if hasattr(self, "zoom_preset_actions"):
            for key, ratio in (("fit", None), ("50", 0.5), ("100", 1.0), ("200", 2.0)):
                action = self.zoom_preset_actions.get(key)
                if action is not None:
                    checked = (
                        self.preview.fit_mode
                        if ratio is None
                        else (not self.preview.fit_mode and abs(self.preview.zoom - ratio) < 1e-4)
                    )
                    action.blockSignals(True)
                    action.setChecked(checked)
                    action.blockSignals(False)
        self.retry_detail_button.setVisible(self.preview.quality == "Detail unavailable")
        if self.preview.quality != "Detail unavailable":
            self.detail_label.setToolTip("")

    def _update_loupe_readout(self, sample=None) -> None:
        self._loupe_sample = sample
        if not hasattr(self, "loupe_container"):
            return
        if sample is None:
            self.loupe_label.clear()
            self.loupe_container.setToolTip("")
            self.loupe_container.hide()
            return
        from .i18n import get_language
        zh = get_language() == "zh"
        luma_str = f"{round(sample.luma_pct)}%"
        core = (
            f"RGB {sample.r} {sample.g} {sample.b} · 亮度 {luma_str}"
            if zh
            else f"RGB {sample.r} {sample.g} {sample.b} · L {luma_str}"
        )
        if sample.side == "before":
            prefix = getattr(self.preview, "_before_label", "原片基准" if zh else "Baseline")
            text = f"{prefix} · {core}"
        else:
            text = core
        self.loupe_label.setText(text)
        self.loupe_swatch.setStyleSheet(
            f"background:rgb({sample.r},{sample.g},{sample.b});border:1px solid #666666;border-radius:2px;"
        )
        self.loupe_container.setToolTip(
            f"显示画布像素 ({sample.x}, {sample.y}) · R={sample.r} G={sample.g} B={sample.b} · Rec.709 亮度 {sample.luma_pct:.1f}%（基于当前已渲染 sRGB 预览，非原始 RAW 传感器读数）"
            if zh
            else f"Displayed canvas pixel ({sample.x}, {sample.y}) · R={sample.r} G={sample.g} B={sample.b} · Rec.709 Luma {sample.luma_pct:.1f}% (from rendered sRGB display buffer, not raw sensor data)"
        )
        self.loupe_label.adjustSize()
        self.loupe_container.adjustSize()
        self.loupe_container.updateGeometry()
        self.loupe_container.show()

    def _stop_detail(self) -> None:
        self._detail_timer.stop()
        self._pending_detail = None

    def _view_changed(self) -> None:
        self._cancel_obsolete_render(view_only=True)
        self._stop_detail()
        if self._interactive_preview:
            self.preview.set_quality("Adjusting")
            self._render_timer.start()
            return
        if (self.store.current and not self._closing and not self._exporting
                and self.exposure_slider.isEnabled()):
            self._refining_preview |= self._has_formal_preview(self.store.current)
            if self.preview.needs_detail() or self._refining_preview:
                self.preview.set_quality("Refining" if self._refining_preview else "Loading detail")
                self._detail_timer.start()
            elif self.preview.has_quick and not self.preview.quick_current:
                self.request_preview()
            elif self._compare_needs_reference():
                self._request_compare_reference()

    def request_detail(self) -> None:
        if (not self.store.current or self._closing or self._exporting or
                not self.exposure_slider.isEnabled() or not (self.preview.needs_detail() or self._refining_preview)):
            return
        # A quick render already queued for the current edit takes precedence.
        state = self.store.current
        uncropped_view = bool(state.compare_baseline and self._compare_uncropped)
        options, _ = display_render_spec(state, uncropped=uncropped_view)
        if (not self._refining_preview and self.store.preview_revision != state.revision and
                self.engine.cache.full_identity != (state.photo_id, options)):
            return
        state, request = self.store.current, self.preview.detail_request()
        ref_mode = self._compare_ref_mode
        self.preview.set_quality("Refining" if self._refining_preview else "Loading detail")
        self._queue(Job(
            "detail", self._generation,
            lambda s=state, r=request, rm=ref_mode, uc=uncropped_view: self._call_engine_detail(
                s, r, ref_mode=rm, uncropped=uc
            ),
            state, view_request=request,
        ))

    def _export_full_dimensions(self, state: ProbeState) -> tuple[int, int] | None:
        if (
            self._metadata
            and self._metadata.get("photo_id") == state.photo_id
            and "visible_size" in self._metadata
        ):
            return output_size(oriented_size(self._metadata), state.values.composition)
        full = getattr(self.preview, "full_size", (0, 0))
        if isinstance(full, (tuple, list)) and len(full) == 2 and full[0] > 0 and full[1] > 0:
            return int(full[0]), int(full[1])
        return None

    def choose_export(
        self,
        _checked: bool = False,
        *,
        options: ExportOptions | None = None,
        file_format: str | None = None,
    ) -> None:
        if self._exporting or not self.export_button.isEnabled():
            return
        self._finish_gesture()
        state = self.store.current
        if state is None:
            return
        from .i18n import get_language, tr
        from .workspace_ui import ExportDialog

        lang = get_language()
        selected_format = "tiff" if str(file_format or self._last_export_format).lower() == "tiff" else "jpeg"
        if options is None:
            dialog = ExportDialog(
                self,
                source_size=self._export_full_dimensions(state),
                initial_options=self._last_export_options,
                initial_format=selected_format,
                lang=lang,
            )
            try:
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                export_options = dialog.export_options()
                selected_format = dialog.export_format()
            finally:
                dialog.deleteLater()
            if self._closing or self._exporting or self.store.current is None:
                return
            state = self.store.current
            self._last_export_options = export_options
            self._last_export_format = selected_format
        else:
            if not isinstance(options, ExportOptions):
                raise ValueError("Export options must be an ExportOptions instance.")
            export_options = options

        ext = ".tif" if selected_format == "tiff" else ".jpg"
        file_filter = "16-bit RGB TIFF (*.tif);;JPEG (*.jpg)" if selected_format == "tiff" else "JPEG (*.jpg);;16-bit RGB TIFF (*.tif)"
        suggested_name = f"{state.source_path.stem}-export{ext}"
        if self._last_export_dir is not None and self._last_export_dir.is_dir():
            suggested = str(self._last_export_dir / suggested_name)
        else:
            suggested = suggested_name

        path, selected = QFileDialog.getSaveFileName(
            self,
            tr("Full-resolution export: choose a new filename", "导出照片：请选择新文件名", lang),
            suggested,
            file_filter,
        )
        if not path or self._closing or self._exporting or self.store.current is None:
            return
        state = self.store.current
        destination = Path(path)
        if not destination.suffix:
            prefer_tiff = ("16" in selected or "tif" in selected.lower()) if selected else (selected_format == "tiff")
            destination = destination.with_suffix(".tif" if prefer_tiff else ".jpg")
        if destination.suffix.lower() not in (".jpg", ".jpeg", ".tif", ".tiff"):
            QMessageBox.warning(
                self,
                tr("Output unavailable", "无法导出", lang),
                tr(
                    "Supported export extensions are .jpg, .jpeg, .tif, and .tiff.",
                    "仅支持导出 .jpg、.jpeg、.tif 或 .tiff 格式。",
                    lang,
                ),
            )
            return
        try:
            validate_destination(destination, forbidden_paths=(state.source_path,))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("Output unavailable", "无法导出", lang), str(error))
            return
        self._last_export_dir = destination.parent
        self._freeze_output(tr(
            "Exporting using the current parameters. Baseline / A/B view does not change the export.",
            "正在按当前已提交参数导出（原片基准或 A/B 对比视角不影响导出结果）。",
            lang,
        ))

        def export():
            self.engine.clear()
            photo = decode_raw(state.source_path, state.raw_options, half_size=False)
            if photo.metadata["sha256"] != state.photo_id:
                raise RuntimeError("The source file has changed. Reopen the photo.")
            rendered = render_photo(photo.linear_rgb, state.values)
            if sha256_file(state.source_path) != state.photo_id:
                raise RuntimeError("The source file changed during export. Output was not written.")
            saved = export_image(destination, rendered, source_path=state.source_path, options=export_options)
            out_size = export_target_size((rendered.shape[1], rendered.shape[0]), export_options)
            return saved, out_size, export_options

        self._queue(Job("export", self._generation, export, state))

    def _freeze_output(self, message: str) -> None:
        self.coach_response.set_trial_previews_paused(True)
        self._render_timer.stop()
        self._stop_detail()
        self._pending = None
        self._pending_compare = None
        self._set_hold_before(False)
        self._cancel_obsolete_render(force_all=True)
        self._exporting = True
        self._set_controls(False)
        self.open_button.setEnabled(False)
        self.open_project_button.setEnabled(False)
        self.output_status.setText(message)
        self.output_status.show()
        self.status.setText(message)

    def save_diagnostics(self) -> None:
        self._finish_gesture()
        state = self.store.current
        if state is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save local diagnostics (not a project)", "", "JSON (*.json)")
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".json")
        data = {"kind": "phase0_diagnostics_not_a_project", "photo_id": state.photo_id,
                "source_name": state.source_path.name, "revision": state.revision,
                "exposure_ev": state.exposure_ev, "wb_mode": state.raw_options.wb_mode,
                "wb_gains": state.raw_options.wb_gains,
                "parameters": state.values.to_dict(),
                "last_displayed_metadata": self._metadata,
                "last_displayed_metadata_binding": self._metadata_binding,
                "preview_render": self._render_diagnostics,
                "events": list(self.store.events), "api_attempts": self.api_budget.attempts,
                "api_calls": self.api_budget.attempts}
        self._freeze_output("Saving local session diagnostics…")
        self._queue(Job("diagnostics", self._generation, lambda: atomic_write(
            destination, lambda temporary: temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"),
            forbidden_paths=(state.source_path,)), state))

    def _finish_gesture(self) -> None:
        self.local_controller.layer.finish()
        self.spots_controller.layer.finish()
        was_dragging = self.store.gesture_active
        if was_dragging:
            draft_sliders = (
                *self.balance_sliders,
                self.local_gradients.brush_size,
                self.local_gradients.brush_feather,
            )
            for slider in self.findChildren(EditSlider):
                if slider.isSliderDown() and slider not in draft_sliders:
                    slider.release_drag()
        self.curve.finish()
        self.store.end_drag()
        self._refresh_history()
        self._sync_coach_presentation()
        self.auto_schedule.released()
        if was_dragging:
            self._finalize_preview()

    def _frame_binding(self, state, request=None):
        return (state.photo_id, state.session_id, state.revision,
                request.generation if request is not None else self.preview.view_generation,self.preview.overlay_generation)

    def _finalize_preview(self):
        if self.store.gesture_active:
            return
        was_interactive = self._interactive_preview
        self._interactive_preview = False
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._settle_timer.stop()
        if was_interactive:
            self._refining_preview = True
            self._render_timer.stop()
            self.request_preview()

    def _invalidate_coach(self, message=None, *, keep_reference=False, clear_auto=True, coach_changed=False) -> None:
        if clear_auto:
            self._cancel_auto_coach()
        self._coach_generation += 1
        self._cancel_trial_previews()
        if self._network_active is not None:
            self._network_active[2].set()
        if self._active and self._active[1].kind in ("coach", "coach_check", "api_prepare", "agent_tool") and self._active[1].cancel is not None:
            self._active[1].cancel.set()
        for pending in self._protected_jobs:
            if pending.kind in ("coach", "coach_check", "api_prepare", "agent_tool") and pending.cancel is not None:
                pending.cancel.set()
        state = self.store.current
        retained = (keep_reference and state is not None and
                    self.coach_text.keep_as_reference(state.photo_id, state.session_id, state.revision, coach_changed=coach_changed))
        if not retained:
            if message is not None or not self.coach_text.showing_prompts:
                from .i18n import tr
                self.coach_text.setPlainText(message if message is not None else tr(
                    "Edits changed. Analyze again for feedback on the current state.", "照片已调整，请重新分析当前画面。"))
            self._clear_control_highlight()
        if coach_changed:
            self._clear_pending_candidate_refinement()
        self.coach.last_request = None

    def _after_edit(self, *, interactive=False) -> None:
        self.pick_wb.setChecked(False)
        self._cancel_obsolete_render()
        self._interactive_preview = interactive
        # Discrete edits (Undo/Redo/reset/WB) need the same formal settling
        # path as a released drag, including when the viewer is in Fit.
        self._refining_preview = not interactive
        if interactive:
            if self._gesture_preview_edge is None:
                self._gesture_preview_edge = ADJUSTING_MAX_EDGE
        else:
            self._native_detail_preview = False
        self._settle_timer.stop()
        if interactive:
            self._settle_timer.start()
        self._stop_detail()
        if self.store.current:
            self.preview.set_composition(self.store.current.composition, distortion=self.store.current.lens_corrections.distortion)
            self.local_controller.sync()
            self.spots_controller.sync()
        self.preview.invalidate_edit("Adjusting" if interactive else "Refining")
        self.histogram.mark_updating()
        self._clear_pending_candidate_refinement()
        self._invalidate_coach(keep_reference=True, clear_auto=False)
        self._coach_cancel_requested = False
        self._sync_coach_presentation()
        self._auto_note_edit()
        self._show_version()
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _trial_preview_is_current(self, job: Job) -> bool:
        """Guard both dispatch and completion, including workers that finish after cancellation."""
        feedback = self.coach_text._feedback
        if (job.cancel is None or job.cancel.is_set() or self._exporting or self._closing
                or job.coach_token != self._coach_generation or feedback is None
                or job.trial_feedback is None or job.trial_feedback() is not feedback):
            return False
        panel = self.coach_response
        if job.kind == "trial_before_ref":
            return panel.trial.isVisible() and job.trial_source == panel.trial_before_source.currentData()
        return (job.trial_index == panel.active_trial_index
                and job.trial_subset_ids == panel.selected_action_item_ids())

    def _cancel_trial_previews(self, kind: str | None = None) -> None:
        """Each side of the comparison owns its latest job and cancellation event."""
        for job in (self._pending_trial_subset, self._pending_trial_reference,
                    self._active[1] if self._active else None):
            if (job is not None and job.kind in ("trial_subset", "trial_before_ref")
                    and (kind is None or job.kind == kind) and job.cancel is not None):
                job.cancel.set()
        if kind in (None, "trial_subset"):
            self._pending_trial_subset = None
        if kind in (None, "trial_before_ref"):
            self._pending_trial_reference = None

    def _cancel_obsolete_render(self, *, view_only: bool = False, force_all: bool = False):
        if force_all:
            self._pending_backdrop = None
            self._pending_compare = None
            self._cancel_trial_previews()
            if self._active is not None:
                _, active = self._active
                if active.cancel is not None and active.kind in (
                    "preview", "detail", "adjusting", "backdrop", "compare_ref", "load", "project_load"
                ):
                    active.cancel.set()
            return
        if view_only:
            if self._pending_compare is not None and self._pending_compare.view_request is not None:
                self._pending_compare = None
            if self._active is not None:
                _, active = self._active
                if active.kind == "backdrop":
                    return
                if active.kind == "compare_ref":
                    if (
                        active.view_request is not None
                        and active.view_request.generation != self.preview.view_generation
                        and active.cancel is not None
                    ):
                        active.cancel.set()
                    return
                if active.cancel is not None and active.kind in ("preview", "detail", "adjusting"):
                    active.cancel.set()
            return
        self._pending_backdrop = None
        expected_key = self._current_compare_spec_key()
        if self._pending_compare is not None and self._pending_compare.compare_key != expected_key:
            self._pending_compare = None
        if self._active is not None:
            _, active = self._active
            if active.kind == "compare_ref":
                if active.compare_key != expected_key and active.cancel is not None:
                    active.cancel.set()
                return
            if active.cancel is not None and active.kind in ("preview", "detail", "adjusting", "backdrop"):
                active.cancel.set()

    def open_composition(self):
        if not self.store.current or self._exporting or not self.composition_button.isEnabled():
            return
        from .i18n import tr
        self._finish_gesture()
        state = self.store.current
        self._freeze_output(tr("Preparing crop preview…", "正在准备裁剪预览…"))
        self._queue(Job("composition_prepare", self._generation,
                        lambda: self.engine.composition_input(state), state))

    def _edit_composition(self, result, snapshot):
        if self._closing or not self.store.accepts(snapshot):
            return
        dialog = CompositionDialog(self, *result, snapshot.values)
        self._composition_dialog = dialog
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted and not self._closing and self.store.accepts(snapshot):
                if dialog.composition != snapshot.composition:
                    self.change_parameter("composition", dialog.composition, sync=True)
        finally:
            if getattr(self, "_composition_dialog", None) is dialog:
                self._composition_dialog = None
            dialog.deleteLater()

    def reset_composition(self):
        state = self.store.current
        if not state or self._exporting or state.composition == Composition():
            return
        self.change_parameter("composition", Composition(), sync=True)

    def _update_crop_summary(self):
        from .i18n import get_language
        zh = get_language() == "zh"
        state = self.store.current
        composition = state.composition if state else Composition()
        cropped = composition.crop != Composition().crop
        if cropped:
            left, top, right, bottom = composition.crop
            w_pct, h_pct = round((right - left) * 100), round((bottom - top) * 100)
            frame = f"已裁剪 {w_pct}% × {h_pct}%" if zh else f"Cropped {w_pct}% × {h_pct}%"
        else:
            frame = "全图" if zh else "Full frame"
        angle_label = "角度" if zh else "Angle"
        self.crop_summary.setText(f"{frame} · {angle_label} {composition.angle:+.2f}°")
        self.crop_reset_button.setEnabled(bool(state) and self.crop_open_button.isEnabled()
                                          and composition != Composition())

    def _question_changed(self) -> None:
        if self._closing:
            return
        self._question_epoch = getattr(self, "_question_epoch", 0) + 1
        from .i18n import tr
        if not self.question.text().strip() and not getattr(self, "_prefilling_refine", False):
            self._pending_follow_up = False
            self._clear_pending_candidate_refinement()
        self.coach_text.set_question_draft(self.question.text())
        self._invalidate_coach(tr("Question updated. Analyze when ready.", "提问已更新，准备好后点击分析。"), keep_reference=True)

    def _base_rendering_changed(self, index: int) -> None:
        if index >= 0 and not self._closing:
            self.change_parameter("base_rendering", self.base_rendering.itemData(index), sync=True)

    def change_parameter(self, name, value, *, sync=False) -> None:
        if not self.store.current or self._exporting:
            return
        if name != "goal":
            self._ensure_edited_view()
        if name == "detail" and not sync:
            self._native_detail_preview = True
        if name == "rgb_curve" and sync:
            self.curve.finish()
        self.store.set_parameter(name, value)
        if name in self.adjustment_labels:
            self.adjustment_labels[name].setText(f"{name.title()}  {value:.2f}")
        if sync:
            self._sync_controls(preserve_wb=name != "raw_options")
        self._after_edit(interactive=not sync and name in ("contrast", "saturation", "highlights", "shadows", "whites", "blacks", "vibrance", "rgb_curve", "color_mixer", "color_grading", "local_gradients", "spots", "lens_corrections", "detail"))

    def change_goal(self) -> None:
        if self.store.current and not self._exporting and self.goal.text() != self.store.current.goal:
            self.change_parameter("goal", self.goal.text())

    def _sync_controls(self, *, preserve_wb=False) -> None:
        state = self.store.current
        if state is None:
            return
        widgets = [self.exposure_slider, self.compare, self.wb_mode, self.base_rendering, self.goal,
                   *self.gains, *self.adjustment_sliders.values()]
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self.exposure_slider.setValue(round(state.exposure_ev * 100))
            self.exposure_label.setText(f"Exposure  {state.exposure_ev:+.2f} EV")
            self.compare.setChecked(state.compare_baseline)
            self.base_rendering.setCurrentIndex(self.base_rendering.findData(state.base_rendering))
            # An unrelated reset or Undo should not replace a pending WB draft.
            # Never reuse it after switching photos or applying a different WB.
            wb_key = (state.session_id, state.raw_options)
            if not preserve_wb or getattr(self, "_wb_form_key", None) != wb_key:
                from .i18n import tr
                self._wb_form_key = wb_key
                self.wb_mode.setCurrentIndex(1 if state.raw_options.wb_mode == "custom" else 0)
                for spin, value in zip(self.gains, state.raw_options.wb_gains):
                    spin.setValue(value if state.raw_options.wb_mode == "custom" else 1.)
                    spin.setToolTip(tr(
                        f"Applied relative gain: {value:.12g}. Draft input applies only on click.",
                        f"当前已应用相对增益：{value:.12g}。草稿数值仅在点击“应用白平衡”后生效。",
                    ))
                self._gain_draft_changed(applied=True)
            else:
                self._balance_labels()
            for name, slider in self.adjustment_sliders.items():
                value = getattr(state, name)
                slider.setValue(round(value * 100))
                self.adjustment_labels[name].setText(f"{name.title()}  {value:.2f}")
            self.curve.set_points(state.rgb_curve)
            self.color_mixer.set_values(state.color_mixer)
            self.color_grading.set_values(state.color_grading)
            self.lens_editor.set_values(state.lens_corrections)
            self.detail_editor.set_values(state.detail)
            self.local_controller.sync()
            self.spots_controller.sync()
            self.goal.setText(state.goal)
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._wb_form_enabled()
        self._sync_comparison_buttons()
        self._sync_snapshots()
        self._update_crop_summary()
        self._refresh_history()

    def _refresh_history(self) -> None:
        if not hasattr(self, "history_list"):
            return
        # A saved edit can still have adjusted sections. Draft WB inputs and
        # transient comparisons do not change the applied settings.
        state = self.store.current or self._section_defaults
        for section, parameters in self._section_parameters.items():
            section.set_adjusted(any(getattr(state, key) != getattr(self._section_defaults, key)
                                     for key in parameters))
        enabled = self.exposure_slider.isEnabled() and not self._exporting
        self.undo_button.setEnabled(enabled and bool(self.store.undo_stack))
        self.redo_button.setEnabled(enabled and bool(self.store.redo_stack))
        if hasattr(self, "presets_panel"):
            self.presets_panel.setEnabled(not self._exporting)
            self.presets_panel.set_photo_open(enabled and self.store.current is not None)
        self.coach_text.set_edit_values(self.store.current.values if (enabled and self.store.current) else None)
        from .i18n import get_language
        zh = get_language() == "zh"
        self._sync_history_rows(zh)
        event_count = len(self.store.events) - self.store._event_start
        if zh:
            self.history_summary.setText(
                f"{event_count} 条审计事件 · {len(self.store.undo_stack)} 可撤销 / {len(self.store.redo_stack)} 可重做\n"
                + ("有未保存修改" if self.store.dirty else "已保存状态")
            )
        else:
            self.history_summary.setText(
                f"{event_count} audit events · {len(self.store.undo_stack)} undo / {len(self.store.redo_stack)} redo\n"
                + ("Unsaved changes" if self.store.dirty else "Saved state")
            )
        dirty = bool(self.store.current and self.store.dirty)
        self.unsaved_label.setVisible(dirty)
        if self.store.current:
            name = self.store.current.source_path.name
            prefix = "● " if dirty else ""
            suffix = ("（未保存）" if zh else " · Unsaved") if dirty else ""
            self.setWindowTitle(f"{prefix}{name}{suffix} — PhotoCoach {__version__}")
        else:
            self.setWindowTitle(
                f"PhotoCoach {__version__} · 单张照片编辑"
                if zh
                else f"PhotoCoach {__version__} · Single-photo editor"
            )

    def _sync_history_rows(self, zh: bool) -> None:
        # StateStore appends events. Find the last one we saw by identity, within
        # this photo only. A restored project can reuse the same sequence numbers.
        events = self.store.events
        start = self.store._event_start
        previous = self._history_tail if self._history_zh == zh else None
        pending = []
        rebuild = True
        for index in range(len(events) - 1, start - 1, -1):
            event = events[index]
            if event is previous:
                rebuild = False
                break
            if event.get("history_entry") or event["type"] in (
                "undo", "redo", "compare", "compare_snapshot", "snapshot_save",
                "snapshot_delete", "snapshot_restore", "photo_switch", "project_open",
            ):
                pending.append(event)
                if len(pending) == HISTORY_ROW_LIMIT:
                    break
        self._history_tail = events[-1] if len(events) > start else None
        self._history_zh = zh
        if rebuild and self.history_list.count():
            self.history_list.clear()
        if not pending:
            return
        while self.history_list.count() + len(pending) > HISTORY_ROW_LIMIT:
            self.history_list.takeItem(0)

        from .coach_view import CONTROL_NAMES
        from .i18n import translate_control_title
        type_names = (
            {
                "photo_switch": "打开照片",
                "project_open": "打开工程",
                "compare": "切换基准对比",
                "compare_snapshot": "A/B 快照对比",
                "snapshot_save": "保存快照",
                "snapshot_delete": "删除快照",
                "snapshot_restore": "恢复快照",
                "reset": "重置全部修改",
                "undo": "撤销",
                "redo": "重做",
                "gesture": "调整参数",
            }
            if zh
            else {
                "photo_switch": "Opened photo",
                "project_open": "Opened project",
                "compare": "View comparison",
                "compare_snapshot": "A/B snapshot comparison",
                "snapshot_save": "Saved snapshot",
                "snapshot_delete": "Deleted snapshot",
                "snapshot_restore": "Restored snapshot",
                "reset": "Reset all edits",
                "undo": "Undo",
                "redo": "Redo",
                "gesture": "Adjusted",
            }
        )
        for event in reversed(pending):
            etype = event["type"]
            param = event["parameter"] or ""
            entry_label = (
                event["history_entry"].get("label") or ""
                if isinstance(event.get("history_entry"), dict)
                else ""
            )
            if entry_label.startswith("Apply starter preset: "):
                preset_name = entry_label.removeprefix("Apply starter preset: ")
                detail = (
                    f"应用内置预设：{localize_preset_name(preset_name, lang='zh')}"
                    if zh
                    else entry_label
                )
            elif entry_label.startswith("Apply preset: "):
                preset_name = entry_label.removeprefix("Apply preset: ")
                detail = f"应用预设：{preset_name}" if zh else entry_label
            elif etype in ("parameter", "gesture") and param:
                en_detail = CONTROL_NAMES.get(param, param.replace("_", " ").title())
                detail = translate_control_title(en_detail, "zh") if zh else en_detail
            elif etype in ("snapshot_save", "snapshot_delete") and isinstance(event.get("after") or event.get("before"), dict):
                snap_meta = event.get("after") or event.get("before")
                detail = f"{type_names[etype]}: {snap_meta.get('name', '')}"
            elif etype == "snapshot_restore" and entry_label:
                if zh and entry_label.startswith("Restore snapshot: "):
                    detail = f"恢复快照：{entry_label.removeprefix('Restore snapshot: ')}"
                else:
                    detail = entry_label or type_names[etype]
            else:
                detail = type_names.get(etype, etype.replace("_", " ").title())
            self.history_list.addItem(f"{event['sequence']} · v{event['state_version']} · {detail}")
            item = self.history_list.item(self.history_list.count() - 1)
            if item is not None:
                item.setToolTip(f"{event['sequence']} · v{event['state_version']} · {etype} · {param}")
        self.history_list.scrollToBottom()

    def _style_save_warning(self) -> None:
        from .i18n import tr
        self.status.setText(tr("Edit completed. Style memory could not be saved.",
                               "编辑已完成，风格记忆未能保存。"))

    def _follow_style_history(self, *, redo: bool) -> None:
        entry = (self.store.undo_stack if redo else self.store.redo_stack)[-1]
        try:
            self.style_memory.follow_history(entry, redo=redo)
        except (OSError, ValueError):
            self._style_save_warning()

    def undo(self) -> None:
        if self.store.current and self.exposure_slider.isEnabled() and not self._exporting:
            self._finish_gesture()
            if not self.store.undo_stack:
                return
            self._ensure_edited_view()
            self.store.undo()
            self._sync_controls(preserve_wb=True)
            self._after_edit()
            self._follow_style_history(redo=False)

    def redo(self) -> None:
        if self.store.current and self.exposure_slider.isEnabled() and not self._exporting:
            self._finish_gesture()
            if not self.store.redo_stack:
                return
            self._ensure_edited_view()
            self.store.redo()
            self._sync_controls(preserve_wb=True)
            self._after_edit()
            self._follow_style_history(redo=True)

    def reset_edits(self) -> None:
        if self.store.current and not self._exporting:
            self.local_controller.layer.finish()
            self.spots_controller.layer.finish()
            self.curve.finish()
            self.curve.clear_selection()
            self._ensure_edited_view()
            self.store.reset()
            self._sync_controls()
            self._after_edit()

    def _allow_discard(self) -> bool:
        from .i18n import tr
        self._finish_gesture()
        self.change_goal()
        if not self.store.dirty:
            return True
        answer = QMessageBox.warning(self, tr("Unsaved project changes", "工程尚未保存"),
            tr("This photo has unsaved changes. Choose Cancel to save the project first, or Discard to continue.",
               "这张照片有未保存的调整。选择“取消”返回并保存工程，或选择“放弃”继续。"),
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Discard

    def choose_project(self) -> None:
        from .i18n import tr
        if not self.open_project_button.isEnabled() or not self._allow_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("Open PhotoCoach project", "打开 PhotoCoach 工程"), "",
                                               tr("PhotoCoach project", "PhotoCoach 工程") + " (*.photocoach *.json)")
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path, source_override: Path | None = None) -> None:
        self.home.set_busy(True)
        self._formal_preview_session = None
        self.local_controller.layer.finish()
        self.local_gradients.edit_on_photo.setChecked(False)
        self.spots_controller.layer.finish()
        self.spots_editor.edit_on_photo.setChecked(False)
        self.preview.clear_coach_roi()
        self._cancel_obsolete_render(force_all=True)
        self._interactive_preview = False
        self._settle_timer.stop()
        self._finish_gesture()
        self.curve.clear_selection()
        self._gesture_preview_edge = None
        self._native_detail_preview = False
        self._refining_preview = False
        self._wb_sampling = False
        self._coach_cancel_requested = False
        self._opening_project = path
        self._pending_follow_up = False
        self._clear_pending_candidate_refinement()
        self._generation += 1
        self._prune_stale_protected_jobs()
        self._render_timer.stop()
        self._stop_detail()
        self._pending = None
        self._pending_backdrop = None
        self._pending_compare = None
        self._reset_comparison_ui()
        self._notice_timer.stop()
        self.view_notice.clear()
        self._invalidate_coach("Opening project. Previous feedback has been cleared.")
        self._render_diagnostics = {}
        self._last_render_details_info = None
        from .i18n import tr
        self.render_details.setText(tr("Waiting for the new photo.", "等待新照片渲染…"))
        self._set_controls(False)
        self.open_button.setEnabled(False)
        self.open_project_button.setEnabled(False)
        self.preview.clear_photo()
        self.histogram.clear(tr("Opening project…", "正在打开工程…"))
        self.output_status.hide()
        self.status.setText(tr("Validating project history and source hash in the background…",
                               "正在核对工程历史和原片…"))
        self._queue(Job("project_load", self._generation, lambda: self.engine.load_project(path, source_override)))

    def locate_project_source(self) -> None:
        from .i18n import tr
        if self._opening_project is None or self._closing:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Locate the project's original RAW (hash must match)", "查找工程对应的 RAW 原片（文件内容必须一致）"),
            "", tr("RAW photos", "RAW 照片") + " (*.ARW *.arw *.NEF *.nef);;Sony ARW (*.ARW *.arw);;Nikon NEF (*.NEF *.nef)",
        )
        if path:
            self.open_project(self._opening_project, Path(path))

    def save_project(self) -> None:
        from .i18n import tr
        if not self.store.current or self._exporting or not self.save_project_button.isEnabled():
            return
        self._finish_gesture()
        self.change_goal()
        state = self.store.current
        suggested = str(self._project_path) if self._project_path else state.source_path.stem + ".photocoach"
        path, _ = QFileDialog.getSaveFileName(self, tr("Save PhotoCoach project", "保存 PhotoCoach 工程"), suggested,
            tr("PhotoCoach project", "PhotoCoach 工程") + " (*.photocoach)", "", QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".photocoach")
        overwrite = destination.exists()
        if overwrite and QMessageBox.question(self, tr("Replace project?", "替换工程？"),
            tr(f"Replace the existing file {destination.name}?", f"要替换现有文件 {destination.name} 吗？"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            validate_destination(destination, forbidden_paths=(state.source_path,), allow_existing=overwrite)
            capture = capture_project(self.store)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("Cannot save project", "无法保存工程"), str(error))
            return
        self._freeze_output(tr("Saving the current state and complete edit history…", "正在保存当前调整和完整编辑历史…"))
        self._queue(Job("project_save", self._generation,
                        lambda: write_project(destination, capture, overwrite=overwrite),
                        capture.state, project_snapshots=capture.snapshots))

    def set_coach_paused(self, paused: bool) -> None:
        from .i18n import get_language
        zh = get_language() == "zh"
        self.coach.paused = paused
        self._invalidate_coach("Coach paused." if paused else "Coach ready. Analysis is manual.")
        self.pause_coach.setText(("恢复教练" if paused else "暂停教练") if zh else ("Resume coach" if paused else "Pause coach"))
        self._update_coach_status()

    def configure_api(self, checked=False, *, new_protocol=None) -> None:
        if self._network_active is not None or self._reviewing:
            return
        if not new_protocol and self.api_settings and self.api_settings.config.protocol == "ollama":
            self.open_local_models()
            return
        previous = None if new_protocol else self.api_settings
        dialog = ApiSettingsDialog(self, previous, self.api_budget,
                                   settings_store=self.settings_store, credentials=self.credentials,
                                   connection_book=self.connection_book, session_only_ids=self._session_only_ids)
        if new_protocol:
            dialog.protocol.setCurrentIndex(dialog.protocol.findData(new_protocol))
            dialog.model.clear()
        result = dialog.exec()
        # Metadata is cached by its explicit refresh action, independently of applying settings.
        if self.connection_store:
            self.model_catalog_store = ModelCatalogStore(self.connection_store.path.with_name('model_catalog.json'))
        if result != QDialog.DialogCode.Accepted:
            dialog.deleteLater()
            self._update_coach_status()
            return
        self.api_settings = dialog.result_settings
        if hasattr(dialog, "result_book") and dialog.result_book is not None:
            self.connection_book = dialog.result_book
            self._session_only_ids = set(getattr(dialog, 'result_session_only_ids', self._session_only_ids))
            if self.connection_book.active:
                self._session_settings[self.connection_book.active] = self.api_settings
                if self.api_settings.remember_settings:
                    self._session_only_ids.discard(self.connection_book.active)
                else:
                    self._session_only_ids.add(self.connection_book.active)
        self._remember_coach_models(getattr(dialog, "_catalog", {}))
        self._review_settings = None
        self.api_budget.configure(**self.api_settings.budget_settings)
        notice = dialog.result_notice
        dialog.key.clear()
        dialog.deleteLater()
        saved = "Connection settings saved for next time." if self.api_settings.remember_settings else "Connection settings are in use for this session."
        action = "Select AI coach" if self.dev_mode else "Ask coach"
        self._invalidate_coach((notice or saved) + f" No request was sent. {action} when ready.")
        self._update_coach_status()

    def _open_coach_budget_settings(self) -> None:
        if self._network_active is not None or self._reviewing or self._closing:
            return
        if self.api_settings and self.api_settings.config.protocol == "ollama":
            self.open_local_models()
        else:
            self.configure_api()

    def _record_aborted_trace(
        self,
        job: Job,
        error: BaseException | None,
        *,
        protocol: str,
        model: str,
        safe_reason: str,
    ) -> None:
        request = job.coach_request
        if request is None or job.kind == "text_probe":
            return
        try:
            lits = forbidden_trace_literals(job.snapshot, request)
            raw_record = getattr(error, "trace_record", None)
            if raw_record is None and isinstance(error, ApiError) and isinstance(error.__cause__, BudgetExceeded):
                raw_record = getattr(error.__cause__, "trace_record", None)
            if isinstance(raw_record, dict):
                record = dict(raw_record)
            else:
                is_budget = (
                    isinstance(error, BudgetExceeded)
                    or (isinstance(error, ApiError) and error.code == "rate_limit" and isinstance(error.__cause__, BudgetExceeded))
                )
                abort_name = "budget_exhausted" if is_budget else (
                    f"turn_1_{error.code}" if isinstance(error, ApiError) else "analysis_failed"
                )
                clean_reason = str(sanitize_trace_value(safe_reason, forbidden_literals=lits))[:200]
                record = {
                    "schema_version": 1,
                    "state_version": request.state_version,
                    "pipeline_version": request.pipeline_version,
                    "protocol": protocol,
                    "model": model,
                    "turns_used": 0,
                    "tool_calls_used": 0,
                    "trial_renders_used": 0,
                    "total_input_tokens": None,
                    "total_output_tokens": None,
                    "aborted_reason": clean_reason,
                    "decision": "aborted",
                    "can_apply": False,
                    "actions_count": 0,
                    "spans": [
                        {
                            "step_index": 0,
                            "node": "abort",
                            "name": abort_name,
                            "status": "blocked" if is_budget else "error",
                            "duration_ms": 0.0,
                            "detail": {"reason": clean_reason},
                        }
                    ],
                    "checkpoints": [],
                    "diagnostics": {"per_turn": []},
                }
            self.trace_store.record_run(request.request_id, record, forbidden_literals=lits)
            if self.coach_response.reader.isVisible() and self.coach_response.diagnostics_visible:
                self.coach_response.refresh_diagnostics()
        except Exception:
            pass

    def _coach_budget(self):
        return self.local_budget if self.api_settings and self.api_settings.config.protocol == "ollama" else self.api_budget

    def open_local_models(self, checked=False):
        self._local_ai.open_dialog()

    def _use_local_config(self, config):
        self._local_ai.use_config(config)

    def _persist_connection_book(self):
        if not self.connection_store or not self.connection_book:
            return
        if self.api_settings is None or not self.api_settings.remember_settings:
            return
        book = self.connection_book
        for connection_id in self._session_only_ids:
            book = book.without(connection_id)
        try:
            self.connection_store.save(book)
        except SettingsError as error:
            self.coach_text.setPlainText(str(error) + ' Your changes are available in this window only.', kind="error")

    def _clear_model_prices(self):
        if self.api_settings and self.api_settings.config.protocol == "ollama":
            return
        # A different model/destination cannot inherit another model's token rates.
        self.api_budget.configure(input_usd_per_million=None, output_usd_per_million=None)
        if self.connection_book:
            rates = dict(self.connection_book.budget_settings, input_usd_per_million=None, output_usd_per_million=None)
            self.connection_book = replace(self.connection_book, budget_settings=rates)
            self.api_settings = replace(self.api_settings, budget_settings=rates)

    def _choose_coach_provider(self, index: int) -> None:
        if self._network_active is not None or self._reviewing:
            self._update_coach_status()
            return
        choice = self.coach_provider_picker.itemData(index)
        connection = self.connection_book.get(choice) if self.connection_book else None
        if connection is None or (self.connection_book.active == choice and self.api_settings is not None):
            return
        if self.connection_book.active and self.api_settings:
            self._session_settings[self.connection_book.active] = self.api_settings
        self.connection_book = self.connection_book.with_active(choice)
        saved = self._session_settings.get(choice)
        self.api_settings = (saved if saved and saved.config == connection.config else
                             settings_for(connection, self.connection_book.budget_settings,
                                          remember=choice not in self._session_only_ids))
        self._clear_model_prices()
        self._review_settings = None
        self._invalidate_coach('Connection changed. No request was sent. Review and ask when ready.', keep_reference=True, coach_changed=True)
        self._persist_connection_book()
        self._update_coach_status()

    def _remember_coach_models(self, models=()):
        if self.api_settings is None:
            return {}
        from .model_catalog import DEFAULT_CURATED, KNOWN_VISION_MODELS, is_ui_selectable_model; config = self.api_settings.config
        provider, scope = infer_provider(config), credential_target(config)
        if provider == "ollama":
            verified = tuple(getattr(self.local_config, "verified_models", ()) or ())
            return {mid: mid for mid in (self.local_config.model, *verified) if mid}
        stored = self.model_catalog_store.get_models(provider, scope) if self.model_catalog_store else ()
        catalog = {m.id: m.id for m in stored if is_ui_selectable_model(provider, m.id)}
        for mid in (*DEFAULT_CURATED.get(provider, ()), *KNOWN_VISION_MODELS.get(provider, ())):
            if is_ui_selectable_model(provider, mid):
                catalog[mid] = mid
        extra = self._coach_model_catalogs.setdefault(scope, {})
        for mid in models:
            if is_ui_selectable_model(provider, mid):
                extra[mid] = mid
        catalog.update(extra)
        connection = self.connection_book.active_connection if self.connection_book else None
        if connection and credential_target(connection.config) == scope:
            for mid in (*connection.favorites, *connection.recent):
                if is_ui_selectable_model(provider, mid):
                    catalog[mid] = mid
        if is_ui_selectable_model(provider, config.model) or provider != 'gemini':
            catalog[config.model] = config.model
        return catalog

    def _select_coach_model(self, model):
        if (self.api_settings is None or self.coach_mode.currentIndex() != 1 or
                self._network_active is not None or self._reviewing):
            return
        if model == self.api_settings.config.model:
            return
        try:
            config = replace(self.api_settings.config, model=model)
        except (ApiError, ValueError) as error:
            self.coach_text.setPlainText(str(error), kind="error")
            return
        if self.connection_book and self.connection_book.active:
            self.connection_book = self.connection_book.with_model(self.connection_book.active, model)
        self.api_settings = replace(self.api_settings, config=config)
        if config.protocol == "ollama":
            self._local_ai.sync_selected_model(model)
        self._clear_model_prices()
        idx = self.coach_model_picker.findData(model)
        if idx >= 0:
            self.coach_model_picker.setCurrentIndex(idx)
        if self.connection_book and self.connection_book.active:
            self._session_settings[self.connection_book.active] = self.api_settings
        self._review_settings = None
        self._invalidate_coach('Model changed. No request was sent. Review and ask when ready.', keep_reference=True, coach_changed=True)
        self._persist_connection_book()
        self._update_coach_status()

    def _choose_coach_model(self, index):
        model = self.coach_model_picker.itemData(index)
        if model is None:
            # This row is an action, never a manual model-name draft.
            self.configure_api()
            self._update_coach_status()
        else:
            self._select_coach_model(model)

    def _toggle_coach_favorite(self):
        if not self.api_settings or not self.connection_book or not self.connection_book.active:
            return
        try:
            self.connection_book = self.connection_book.toggle_favorite(self.connection_book.active, self.api_settings.config.model)
        except SettingsError:
            self.coach_text.setPlainText('Favorite limit reached. Remove another favorite first.')
            return
        self._persist_connection_book()
        self._update_coach_status()

    def change_coach_mode(self) -> None:
        if self.coach_mode.currentIndex() == 1:
            self.auto_mock.setChecked(False)
        self._invalidate_coach("Coach mode changed. Analysis is manual; no request has been sent.")
        self._update_coach_status()

    def _update_coach_status(self) -> None:
        from .i18n import get_language, tr
        cloud = self.coach_mode.currentIndex() == 1
        provider = infer_provider(self.api_settings.config) if self.api_settings else "gemini"
        picker = self.coach_provider_picker
        picker.blockSignals(True)
        connections = self.connection_book.connections if self.connection_book else ()
        def _conn_label(c):
            host = urlsplit(c.config.endpoint).hostname or ''
            official = (c.label == 'Google Gemini' and host == 'generativelanguage.googleapis.com') or (
                c.label == 'OpenAI' and host == 'api.openai.com')
            shared = sum(1 for other in connections if other.label == c.label) > 1
            return c.label if (official and not shared) else f'{c.label} · {host}' if host else c.label
        choices = [(_conn_label(c), c.id) for c in connections]
        if not choices:
            choices = [(tr("No saved connections", "尚未保存连接"), None)]
        if [(picker.itemText(i), picker.itemData(i)) for i in range(picker.count())] != choices:
            picker.clear()
            for label, value in choices:
                picker.addItem(label, value)
                connection = self.connection_book.get(value) if self.connection_book else None
                if connection:
                    picker.setItemData(picker.count()-1, connection.config.endpoint, Qt.ItemDataRole.ToolTipRole)
        if self.connection_book and self.connection_book.active:
            picker.setCurrentIndex(max(0, picker.findData(self.connection_book.active)))
        picker.blockSignals(False)
        picker.setEnabled(cloud and bool(connections) and self._network_active is None and not self._reviewing)
        catalog = self._remember_coach_models()
        active_conn = self.connection_book.active_connection if self.connection_book else None
        favorites = set(active_conn.favorites if active_conn else ())
        recent = list(active_conn.recent if active_conn else ())
        from .model_catalog import DEFAULT_CURATED, KNOWN_VISION_MODELS, is_ui_selectable_model; config = self.api_settings.config if self.api_settings else None
        scope = credential_target(config) if config else None
        stored = self.model_catalog_store.get_models(provider, scope) if self.model_catalog_store and config else []
        info = {m.id: m for m in stored}
        def order(mid):
            return (0 if mid in favorites else 1 if mid in recent else 2, recent.index(mid) if mid in recent else 0, mid)
        rows = []
        for mid in sorted(catalog, key=order):
            model = info.get(mid)
            cap = classify_model(provider, mid)
            tag = tr("Verified photo analysis", "照片分析已验证") if model and model.verified_utc else (
                tr("Image analysis supported", "支持图像分析") if cap == "supported" else
                tr("Not suitable", "不适用") if cap == "unsupported" else tr("Needs verification", "待验证"))
            if provider == "ollama":
                tag = tr("Local model", "本地模型")
            prefix = tr("[Favorite] ", "[收藏] ") if mid in favorites else tr("Recent · ", "最近 · ") if mid in recent else ""
            rows.append((f'{prefix}{mid} · {tag}', mid))
        rows.append((tr("Choose / load more models…", "选择或加载更多模型…"), None))
        self.coach_model_picker.blockSignals(True)
        if [(self.coach_model_picker.itemText(i), self.coach_model_picker.itemData(i)) for i in range(self.coach_model_picker.count())] != rows:
            self.coach_model_picker.clear()
            for label, mid in rows:
                self.coach_model_picker.addItem(label, mid)
                source, checked = capability_evidence(provider, mid) if mid else (None, None)
                tip = label + (f'\nOfficial capability: {source} · Checked {checked}' if source else '')
                if source:
                    tip += '\nImage input is documented; account access and PhotoCoach response compatibility are unverified.'
                if mid and mid in info and info[mid].verified_utc:
                    tip += '\nPhoto analysis succeeded on this destination at ' + info[mid].verified_utc
                self.coach_model_picker.setItemData(self.coach_model_picker.count()-1, tip, Qt.ItemDataRole.ToolTipRole)
        if config:
            self.coach_model_picker.setCurrentIndex(max(0, self.coach_model_picker.findData(config.model)))

        self.coach_model_picker.blockSignals(False)
        self.coach_model_picker.setEnabled(cloud and config is not None and self._network_active is None and not self._reviewing)
        self.coach_favorite.setEnabled(self.coach_model_picker.isEnabled() and active_conn is not None)
        zh = get_language() == "zh"
        local = bool(config and config.protocol == "ollama")
        self.local_ai_button.setText("本地模型" if zh else "Local models")
        self.local_ai_button.setEnabled(self._network_active is None and not self._reviewing and not self._closing)
        self.coach_favorite.setText(('已收藏' if config and config.model in favorites else '收藏') if zh else ('Favorited' if config and config.model in favorites else 'Favorite'))
        self.coach_favorite.setChecked(bool(config and config.model in favorites))
        updated = self.model_catalog_store.get_last_updated(provider, scope) if self.model_catalog_store and config else None
        self.coach_catalog_status.setText(
            (tr('Models updated ' + updated[:19].replace('T', ' ') + ' UTC',
                '模型列表更新于 ' + updated[:19].replace('T', ' ') + ' UTC') if updated else
             tr('Models from documentation · Account access not checked',
                '参考模型列表 · 未检查账户权限'))
        )
        if local:
            self.coach_catalog_status.setText("每次分析前检查本地模型状态" if zh else "Local model readiness checked before each analysis")
        if self.model_catalog_store and self.model_catalog_store.notice:
            self.coach_catalog_status.setText(self.coach_catalog_status.text() + '\n' + self.model_catalog_store.notice)
        self.auto_mock.setEnabled(not cloud)
        self.auto_idle.setEnabled(not cloud)
        self.auto_interval.setEnabled(not cloud)
        self._update_auto_status()
        direct = self.api_settings is not None and self._review_settings is self.api_settings
        self.restore_review_button.setEnabled(direct)
        self.connection_label.setText(
            tr("Local processing · Manual API coach", "本地处理 · 手动 API 教练") if cloud else
            tr("Local processing · Auto mock coach", "本地处理 · 自动模拟教练") if self.auto_mock.isChecked() else
            tr("Local processing · Mock coach", "本地处理 · 模拟教练")
        )
        if self.api_settings:

            config = self.api_settings.config
            provider = {
                "gemini": "Google Gemini",
                "responses": tr("Responses API", "Responses 接口"),
                "chat_completions": tr("Compatible API", "兼容接口"),
                "ollama": tr("Local AI · Ollama", "本机 AI · Ollama"),
            }[config.protocol]
            source = {
                "saved": tr("Saved key selected", "已选本机保存密钥"),
                "environment": tr("Environment key selected", "已选环境变量密钥"),
                "session": tr("Session key selected", "已选会话密钥"),
            }[self.api_settings.key_source]
            prefix = (
                "" if cloud else
                tr("Saved connection · ", "已保存连接 · ") if self.api_settings.remember_settings else
                tr("Available connection · ", "可用连接 · ")
            )
            self.coach_connection.setText(f"{prefix}{provider} · {config.model}\n{source}")
            if local:
                conn_text, _hint_text = local_status_texts(config, zh=zh)
                self.coach_connection.setText(conn_text)
        else:
            self.coach_connection.setText(
                (tr('No AI connection yet. Choose Local models or Cloud connections to get started.',
                    '尚未配置 AI 连接。请选择“本地模型”或“云端连接”。') if not self.dev_mode
                 else tr("Choose a model in Connection…", "请在连接设置中选择模型…"))
                if cloud else tr("Local parameter rules · No model connected", "本地规则演示 · 未连接模型")
            )
        if cloud:
            if direct:
                preview_desc = (
                    tr("Before + current", "调整前 + 当前效果") if self._review_include_before
                    else tr("Current only", "仅当前效果")
                )
                self.coach_hint.setText(tr(
                    f"Direct send this session · {preview_desc} · May incur charges",
                    f"本次会话直接发送 · {preview_desc} · 可能产生费用",
                ))
            else:
                self.coach_hint.setText(tr("Review previews before sending · Manual only", "发送前先审阅预览图 · 仅手动发送"))
        else:
            self.coach_hint.setText(tr("Local rules only; the demo cannot judge photo quality.", "仅本地参数规则演示，无法判断真实画质。"))
        if local:
            self.connection_label.setText("本机 AI · 手动分析" if zh else "Local AI · Manual analysis")
            _conn_text, hint_text = local_status_texts(self.api_settings.config, zh=zh)
            self.coach_hint.setText(hint_text)
        self.mock_limit_row.setVisible(not cloud)
        self.text_probe_button.setVisible(bool(cloud and self.api_settings and self.api_settings.config.protocol == "gemini"))
        self.coach_selector.setToolTip(self.coach_connection.text())
        self.coach_connection_button.setToolTip(self.coach_connection.text())
        self.coach_usage.setText(usage_summary(self._coach_budget(), self.coach.calls, cloud, zh=zh))
        if local:
            self.coach_usage.setText((f"本地请求：{self.local_budget.attempts}/{self.local_budget.call_limit} · 无 API 费用" if zh else
                f"Local requests: {self.local_budget.attempts}/{self.local_budget.call_limit} · No API charges"))
        self.text_probe_button.setEnabled(bool(cloud and self.api_settings and
            self.api_settings.config.protocol == "gemini" and not self._exporting and not self.coach.paused and
            not self._closing and not self._coach_busy() and not self._reviewing))
        if self.api_budget.attempts or cloud:
            mock_prefix = tr(f"Mock analyses: {self.coach.calls}\n", f"模拟分析次数：{self.coach.calls}\n") if self.dev_mode else ""
            self.coach_count.setText(mock_prefix + budget_text(self._coach_budget()))
        else:
            self.coach_count.setText(tr(
                f"Mock analyses: {self.coach.calls} · API attempts: 0 · Cost: $0",
                f"模拟分析次数：{self.coach.calls} · API 请求：0 次 · 费用：$0",
            ))
        if local:
            self.coach_count.setText(self.coach_usage.text())
        self._local_ai.refresh_dialog_if_visible()
        if self._batch_dialog is not None and not self._batch_dialog._running:
            self._batch_dialog.refresh_connection_status()
        self._sync_coach_presentation()

    def _coach_busy(self):
        return (self._network_active is not None or
                bool(self._active and self._active[1].kind in ("coach", "coach_check", "api_prepare", "agent_tool")) or
                any(job.kind in ("coach", "coach_check", "api_prepare", "agent_tool") for job in self._protected_jobs))

    def _sync_coach_presentation(self):
        if self._closing:
            return
        from .i18n import get_language
        zh = get_language() == "zh"
        def text(en, cn):
            return cn if zh else en
        config = self.api_settings.config if self.api_settings else None
        demo = self.coach_mode.currentIndex() == 0
        local = bool(config and config.protocol == "ollama")
        if hasattr(self.coach_text, "set_budget_action_kind"):
            self.coach_text.set_budget_action_kind("local_ai" if local else "budget")
        if demo:
            name = text("Local demo", "本地演示")
        elif config:
            provider = {"gemini": "Gemini", "responses": "OpenAI", "chat_completions": "Compatible", "ollama": "Local AI"}[config.protocol]
            name = config.model + " · " + provider
        else:
            name = text("Choose coach", "选择教练")
        self.coach_selector.setText(self.coach_selector.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 280))
        busy = self._coach_busy()
        self.coach_selector.setEnabled(not busy and not self._reviewing and not self._closing)
        action = text("Analyze photo", "分析照片")
        enabled = bool(self.store.current and self.exposure_slider.isEnabled() and
                       not self._exporting and not self._closing and not self.coach.paused)
        status = text("Ready", "可以分析")
        if self._reviewing:
            status, enabled = text("Review before sending", "请确认发送内容"), False
        elif busy:
            if self._coach_cancel_requested:
                status, enabled = text("Cancelling analysis…", "正在取消分析…"), False
                action = text("Cancelling…", "正在取消…")
            else:
                status, action, enabled = text("Analyzing…", "正在分析…"), text("Cancel analysis", "取消分析"), True
                if local and self._network_progress is not None:
                    stage, _ = self._network_progress[0].snapshot()
                    status = (text("Preparing local model…", "正在准备本地模型…") if stage == "local_preparing" else
                              text("Loading model / analyzing…", "正在加载模型或分析照片…"))
                if self._active and self._active[1].kind == "coach_check":
                    status = text("Checking proposed edit…", "正在检查试调…")
        elif not demo and config is None:
            status, action = text("Choose a local or cloud coach", "选择本地或云端教练"), text("Set up coach", "设置教练")
            enabled = not self._closing and not self._exporting
        elif local and not self.local_config.verified_digest:
            status, action = text("Local model needs preparation", "请准备本地模型"), text("Prepare local model", "准备本地模型")
            enabled = not self._closing and not self._exporting
        elif self.store.current is None or not self.exposure_slider.isEnabled():
            status = text("Open a photo to analyze", "打开照片后即可分析")
        elif self._exporting:
            status = text("Exporting photo…", "正在导出照片…")
        elif self.coach.paused:
            status = text("Coach paused · resume in Usage", "教练已暂停，可在用量中恢复")
        elif self._coach_cancel_requested:
            status = text("Analysis cancelled", "分析已取消")
        elif self.coach_text._notice_kind == "error":
            if self.coach_text._diagnostic_notice is not None:
                status = self.coach_text._diagnostic_notice["summary_zh" if zh else "summary_en"]
            else:
                status = text("Analysis unavailable · see details below", "分析未完成，请查看下方说明")
        elif self.coach_text._notice_kind in ("budget", "aborted"):
            if self.coach_text._diagnostic_notice is not None:
                status = self.coach_text._diagnostic_notice["summary_zh" if zh else "summary_en"]
            else:
                status = text("Stopped early · see details below", "提前中止，请查看下方说明")
        elif self.coach_text._notice_kind == "cancelled":
            if self.coach_text._diagnostic_notice is not None:
                status = self.coach_text._diagnostic_notice["summary_zh" if zh else "summary_en"]
            else:
                status = text("Analysis cancelled", "分析已取消")
        elif self.coach_text._feedback is not None:
            output = self.coach_text
            if output._superseded_coach:
                status = text("Coach changed · analyze again", "教练已切换，请重新分析")
            elif output._superseded_question or output._question_changed():
                status = text("Edit or question changed · analyze again", "编辑或提问已变化，请重新分析")
            elif output.is_suggestion_applied():
                counts = output._applied_subset_counts
                if counts is not None and counts[0] < counts[1]:
                    status = text(
                        f"Applied {counts[0]}/{counts[1]} selected · Undo to compare",
                        f"已应用 {counts[0]}/{counts[1]} 项，可撤销比较",
                    )
                else:
                    status = text("Applied · Undo to compare", "已应用，可撤销比较")
            elif output.reference_revision is not None:
                status = text("Edit or question changed · analyze again", "编辑或提问已变化，请重新分析")
            elif output._feedback.agent_report is not None:
                report = output._feedback.agent_report
                abort_info = _extract_abort_info(output._feedback)
                if abort_info is not None:
                    if abort_info[0] == "budget_exhausted":
                        status = text("Stopped early (budget) · Trial ready", "预算已满提前结束 · 试调可预览")
                    else:
                        status = text("Stopped early · Partial result ready", "提前中止 · 已保留可核验结果")
                else:
                    status = text(*{"review": ("Trial checked · Preview before applying", "试调已检查，请先预览比较"),
                                    "blocked": ("Suggestion held · Review trial checks", "建议暂不应用，请查看试调检查"),
                                    "no_edit": ("Review complete · No edit proposed", "分析完成，本轮不修改照片")}[report.status])
            else:
                status = text("Reply ready", "建议已就绪")
        if self._coach_roi is not None and status in ("Ready", "可以分析"):
            status = text("Ready · Region selected", "可以分析 · 已选定区域")
        self.coach_summary.setText(status)
        if self._coach_roi is not None:
            l, t, r, b = self._coach_roi
            self.coach_summary.setToolTip(f"{status} [{l:.2f}, {t:.2f}, {r:.2f}, {b:.2f}]")
        else:
            self.coach_summary.setToolTip(status)
        if hasattr(self, "_sync_coach_roi_ui"):
            self._sync_coach_roi_ui()
        self.analyze_button.setText(action)
        self.analyze_button.setEnabled(enabled and not self._closing and not self._exporting and not self.coach.paused)
        self.analyze_button.setToolTip(native_shortcut_text(text("Ctrl+Enter to analyze. Enter adds a line.", "Ctrl+Enter 分析，Enter 换行。")))
        ready_to_send = bool(
            self.store.current and self.exposure_slider.isEnabled()
            and not self._exporting and not self._closing and not self.coach.paused
            and not self._reviewing and not busy
            and (demo or config is not None)
            and not (local and not self.local_config.verified_digest)
        )
        can_follow_up = ready_to_send and self._can_follow_up()
        self.followup_button.setText(text("Did it help?", "效果复盘"))
        self.followup_button.setEnabled(can_follow_up)
        self.followup_button.setToolTip(
            text(
                "Evaluate adjustments since the previous coach advice against your goal.",
                "基于上一轮教练建议与之后的调整，评估这次修改是否有效。",
            )
            if can_follow_up else
            text(
                "Enabled after receiving coach advice and making an edit or Undo on this photo.",
                "需先对当前照片获取一轮教练建议，并继续编辑或撤销后才可复盘。",
            )
        )
        self.coach_questions_button.setEnabled(not busy and not self._reviewing and not self._closing)

    def _can_follow_up(self) -> bool:
        state = self.store.current
        if state is None:
            return False
        return self.agent_memory.has_subsequent_edits(
            state.photo_id,
            state.session_id,
            state.revision,
            self.store.project_events(),
            current_values=state.values,
        )

    def _coach_primary_action(self):
        if not self.analyze_button.isEnabled():
            return
        if self._coach_busy():
            self._coach_cancel_requested = True
            kept_jobs = []
            for job in self._protected_jobs:
                if job.kind in ("coach", "coach_check", "api_prepare", "agent_tool"):
                    if job.cancel is not None:
                        job.cancel.set()
                else:
                    kept_jobs.append(job)
            self._protected_jobs = kept_jobs
            from .i18n import tr
            self._invalidate_coach(tr("Analysis cancelled.", "分析已取消。"))
            self._sync_coach_presentation()
            return
        if self.coach_mode.currentIndex() == 1 and self.api_settings is None:
            self._show_coach_selection()
            return
        if self.api_settings and self.api_settings.config.protocol == "ollama" and not self.local_config.verified_digest:
            self.open_local_models()
            return
        self._coach_cancel_requested = False
        self.coach_selection.hide()
        self.analyze()

    def _show_coach_selection(self):
        if self._closing:
            return
        self._update_coach_status()
        self.coach_selection.show()
        self.coach_selection.raise_()

    def _configure_cloud_coach(self):
        self.coach_selection.hide()
        if self.api_settings and self.api_settings.config.protocol == "ollama":
            self.configure_api(new_protocol="gemini")
        else:
            self.configure_api()

    def _toggle_coach_goal(self, checked):
        if checked:
            self.coach_collapse.setChecked(False)
        self.goal_panel.setVisible(checked)
        if checked:
            self.goal.setFocus()

    def _clear_pending_candidate_refinement(self) -> None:
        self._pending_candidate_refinement = None
        if hasattr(self, "coach_response"):
            self.coach_response.clear_pending_refine()

    def _prepare_candidate_refine(self, question: str, refinement_context: dict | None = None) -> None:
        """Prefill a scoped refinement prompt for a selected trial candidate without sending or applying."""
        if self._closing or self._exporting or not self.store.current:
            return
        state = self.store.current
        pending_ui = getattr(self.coach_response, "_pending_refine", None)
        headers = tuple(pending_ui.get("headers", ())) if isinstance(pending_ui, dict) else ()
        self.coach_collapse.setChecked(False)
        self._prefilling_refine = True
        try:
            self.question.selectAll()
            self.question.insert(str(question or ""))
        finally:
            self._prefilling_refine = False
        self._pending_follow_up = False
        if isinstance(refinement_context, dict):
            self._pending_candidate_refinement = (
                (state.photo_id, state.session_id, state.revision),
                headers,
                copy.deepcopy(refinement_context),
            )
        else:
            self._pending_candidate_refinement = None
        from .i18n import tr
        self.status.setText(tr(
            "Refinement prompt prefilled for selected candidate. Review and click Analyze photo to confirm; nothing was applied.",
            "已为所选候选填入微调问题。请检查并点击「分析」确认发送；当前尚未应用任何改动。",
        ))
        self.question.setFocus()

    def _use_coach_question(self, text, *, follow_up: bool = False):
        self.coach_collapse.setChecked(False)
        self._clear_pending_candidate_refinement()
        self.question.selectAll()
        self.question.insert(text)
        self._pending_follow_up = bool(follow_up)
        self.question.setFocus()

    def ask_about_region(self, roi=None, question: str = "", *, submit: bool = False) -> bool:
        if not self.store.current or self._exporting or self._closing or not self.exposure_slider.isEnabled():
            return False
        if roi is not None:
            self.preview.set_coach_roi(roi)
        if hasattr(self, "coach_collapse"):
            self.coach_collapse.setChecked(False)
        if question:
            self._clear_pending_candidate_refinement()
            self.question.selectAll()
            self.question.insert(question)
            self.question.setFocus()
        if submit:
            self.analyze()
        return True

    def _apply_committed_roi_status(self) -> None:
        if self._coach_roi is not None:
            l, t, r, b = self._coach_roi
            pct_w = max(1, round((r - l) * 100))
            pct_h = max(1, round((b - t) * 100))
            en = f"Coach region set ({pct_w}%×{pct_h}%). Ask or Analyze to inspect this region. Esc clears."
            zh = f"已选定教练关注区域（{pct_w}%×{pct_h}%），点击分析将优先诊断该局部。按 Esc 清除。"
            self._roi_status_pair = (en, zh)
            from .i18n import get_language
            self.status.setText(zh if get_language() == "zh" else en)
        else:
            if self._roi_status_pair and self.status.text() in self._roi_status_pair:
                self.status.clear()
            self._roi_status_pair = None

    def _toggle_coach_roi_picker(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled:
            if not self.store.current or self._exporting or not self.exposure_slider.isEnabled():
                self.coach_roi_button.blockSignals(True)
                self.coach_roi_button.setChecked(False)
                self.coach_roi_button.blockSignals(False)
                return
            if self._split_compare:
                self.set_split_compare(False)
            self.pick_wb.setChecked(False)
            self.local_gradients.edit_on_photo.setChecked(False)
            self.spots_editor.edit_on_photo.setChecked(False)
        self.preview.set_coach_roi_mode(enabled)
        self._sync_coach_roi_ui()
        if enabled and self.preview.selecting_coach_roi:
            self.preview.setFocus()
            en = "Drag on the photo to mark a region for Coach diagnostics. Esc cancels."
            zh = "在画面上拖出需要 AI 教练局部诊断的矩形区域，按 Esc 取消。"
            self._roi_status_pair = (en, zh)
            from .i18n import get_language
            self.status.setText(zh if get_language() == "zh" else en)
        else:
            self._apply_committed_roi_status()

    def _on_coach_roi_mode_changed(self, active: bool) -> None:
        if hasattr(self, "coach_roi_button") and self.coach_roi_button.isChecked() != bool(active):
            self.coach_roi_button.blockSignals(True)
            self.coach_roi_button.setChecked(bool(active))
            self.coach_roi_button.blockSignals(False)
        if not active:
            self._apply_committed_roi_status()
        self._sync_coach_roi_ui()

    def _on_coach_roi_changed(self, roi) -> None:
        self._coach_roi = tuple(roi) if roi is not None else None
        self._coach_roi_epoch = getattr(self, "_coach_roi_epoch", 0) + 1
        self._apply_committed_roi_status()
        self._sync_coach_presentation()

    def clear_coach_roi(self) -> None:
        self.preview.clear_coach_roi()

    def _sync_coach_roi_ui(self) -> None:
        if not hasattr(self, "coach_roi_button"):
            return
        from .i18n import get_language
        zh = get_language() == "zh"
        can_pick = bool(
            self.store.current
            and self.exposure_slider.isEnabled()
            and not self._exporting
            and not self._closing
        )
        picking = self.preview.selecting_coach_roi if hasattr(self, "preview") else False
        has_roi = self._coach_roi is not None
        if hasattr(self, "preview") and hasattr(self.preview, "set_coach_roi_label"):
            self.preview.set_coach_roi_label("教练选区" if zh else "Coach ROI")
        if picking:
            btn_text = "取消框选" if zh else "Cancel region"
        elif has_roi:
            btn_text = "重选区域" if zh else "Change region"
        else:
            btn_text = "框选区域" if zh else "Select region"
        self.coach_roi_button.setText(btn_text)
        self.coach_roi_button.setAccessibleName("框选 AI 教练局部关注区域" if zh else "Select region for Coach")
        self.coach_roi_button.setToolTip(
            "在照片画布上拖出局部区域供 AI 教练定量诊断（非破坏性，按 Esc 取消）。"
            if zh
            else "Drag a region of interest on the photo canvas for Coach to diagnose locally. Non-destructive; Esc cancels."
        )
        self.coach_roi_button.setEnabled(can_pick)
        if self.coach_roi_button.isChecked() != picking:
            self.coach_roi_button.blockSignals(True)
            self.coach_roi_button.setChecked(picking)
            self.coach_roi_button.blockSignals(False)
        self.coach_roi_clear_button.setText("清除" if zh else "Clear")
        self.coach_roi_clear_button.setAccessibleName("清除 AI 教练选区" if zh else "Clear Coach region")
        self.coach_roi_clear_button.setToolTip(
            "清除画布上的教练局部选区（按 Esc 也可清除）。" if zh else "Clear the selected Coach region on the photo canvas."
        )
        self.coach_roi_clear_button.setVisible(has_roi)
        self.coach_roi_clear_button.setEnabled(can_pick and has_roi)

    def ask_follow_up(self) -> None:
        if (not self._can_follow_up() or self._coach_busy() or self._reviewing
                or self._closing or self._exporting or self.coach.paused):
            return
        self.coach_collapse.setChecked(False)
        self._clear_pending_candidate_refinement()
        state = self.store.current
        prior = self.agent_memory.last_advice_for(state.photo_id, state.session_id) if state else None
        current_q = self.question.text().strip()
        from .i18n import get_language
        zh = get_language() == "zh"
        default_q = (
            "结合上一轮教练建议和我的编辑目标，这次调整有帮助吗？请区分客观画面变化与主观偏好，并说明是否该停下。"
            if zh else
            "Did my adjustment help relative to your previous advice and my editing goal? Separate objective preview changes from preference, and tell me if I should stop."
        )
        if not current_q or (prior is not None and current_q == prior.question.strip()):
            self.question.selectAll()
            self.question.insert(default_q)
        self.analyze(follow_up=True)

    def _show_coach_details(self) -> None:
        self.coach_details.show()
        self.coach_details.raise_()

    def restore_send_confirmation(self):
        self._review_settings = None
        self._update_coach_status()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not hasattr(self, "tabs"):
            return
        compact = event.size().width() < 1140
        if compact != self._compact_editor:
            self._compact_editor = compact
            self.header_layout.setSpacing(2 if compact else 5)
            for button in (self.open_button, self.batch_button):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                          else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self._sync_tool_visibility()
            self._coach_toggle_text()

    def _sync_tool_visibility(self) -> None:
        """On small displays Coach replaces the tools until the user returns."""
        hidden = self.focus_button.isChecked() or (
            self._compact_editor and not self.coach_collapse.isChecked()
        )
        if self.tabs.isHidden() == hidden:
            return
        split = self.editor_splitter
        if hidden:
            self._hidden_tools_width = split.sizes()[1] or self._hidden_tools_width
            self.tabs.hide()
        else:
            self.tabs.show()
            width = self._hidden_tools_width
            split.setSizes([max(1, split.width() - split.handleWidth() - width), width])

    def _refresh_focus_button(self) -> None:
        from .i18n import tr
        from .ui_icons import label_icon

        button = self.focus_button
        if button.isChecked():
            label_icon(button, "panels")
            button.setText(tr("Show panels", "恢复侧栏"))
            button.setToolTip(tr("Restore the previous workspace (F or Esc)", "恢复原来的工作区（F 或 Esc）"))
        else:
            label_icon(button, "focus")
            button.setText(tr("Focus view", "专注模式"))
            button.setToolTip(tr("Hide the side panels to inspect the photo (F)", "隐藏侧栏，放大照片查看（F）"))
        button.setAccessibleName(button.text())

    def _set_focus_view(self, active: bool) -> None:
        """Only change panel visibility. Preserve the editor and its live preview."""
        self._refresh_focus_button()
        if active:
            self._finish_gesture()
            self._focus_coach_width = 0 if self.coach_collapse.isChecked() else self.workspace_splitter.sizes()[1]
            self._sync_tool_visibility()
            self.coach_collapse.setChecked(True)
        elif self._focus_coach_width is not None:
            coach = self._focus_coach_width
            self._focus_coach_width = None
            if coach:
                self.coach_collapse.setChecked(False)
                split = self.workspace_splitter
                split.setSizes([max(1, split.width() - split.handleWidth() - coach), coach])
            self._sync_tool_visibility()
        self.photo_toolbar.refresh_layout()
        if self.editor_page.isVisible():
            self.preview.setFocus(Qt.FocusReason.OtherFocusReason)

    def keyPressEvent(self, event) -> None:
        # Let text fields and the canvas consume their own keys (including Esc
        # for a pending picker or split drag) before handling the view shortcut.
        if (self.editor_page.isVisible() and self.focus_button.isEnabled()
                and not event.modifiers() and not event.isAutoRepeat()):
            if ((event.key() == Qt.Key.Key_F and (self.preview.hasFocus() or self.focus_button.hasFocus()))
                    or (event.key() == Qt.Key.Key_Escape and self.focus_button.isChecked())):
                self.focus_button.toggle()
                event.accept()
                return
        super().keyPressEvent(event)

    def _set_coach_collapsed(self, collapsed: bool) -> None:
        sizes = self.workspace_splitter.sizes()
        total = max(self.workspace_splitter.width(), sum(sizes))
        if collapsed:
            if self.coach_panel.isVisible() and len(sizes) >= 2 and sizes[1] >= 260:
                self._expanded_coach_width = sizes[1]
            self.coach_body.hide()
            self.coach_panel.hide()
            if total > 0:
                self.workspace_splitter.setSizes([total, 0])
        else:
            self._coach_unread = False
            self._sync_tool_visibility()
            # The final inherited stylesheet/font is available after parenting.
            self.goal.setMinimumHeight(self.goal.sizeHint().height())
            self.question._resize_lines()
            self.coach_body.show()
            self.coach_panel.show()
            effective_total = max(total, 840)
            min_editor = 480 if self._compact_editor else 750
            max_dock = max(280, min(560, effective_total - min_editor))
            width = max(280, min(max_dock, int(self._expanded_coach_width)))
            editor_w = max(1, effective_total - self.workspace_splitter.handleWidth() - width)
            self.workspace_splitter.setSizes([editor_w, width])
            if self.focus_button.isChecked():
                self.focus_button.setChecked(False)
        self._sync_tool_visibility()
        self._coach_toggle_text()

    def _coach_feedback_changed(self, available):
        self._coach_unread = bool(available and self.coach_collapse.isChecked())
        self._coach_toggle_text()
        if available:
            self._sync_coach_presentation()

    def _coach_toggle_text(self):
        from .i18n import get_language
        zh = get_language() == "zh"
        collapsed = self.coach_collapse.isChecked()
        if self._compact_editor and not collapsed:
            self.coach_collapse.setText("返回编辑" if zh else "Back to edit")
        elif self._compact_editor and self._coach_unread:
            self.coach_collapse.setText("教练有新回复" if zh else "New reply")
        elif zh:
            self.coach_collapse.setText(("展开教练 · 有新回复" if self._coach_unread else "展开教练")
                                       if collapsed else "收起教练")
        else:
            self.coach_collapse.setText(("Open coach · New reply" if self._coach_unread else "Open coach")
                                       if collapsed else "Hide coach")
        self.coach_collapse.setAccessibleName(self.coach_collapse.text())
        if self._compact_editor:
            tip = "在右侧切换编辑工具与 AI 教练。" if zh else "Switch between editing tools and Coach in the sidebar."
        else:
            tip = "展开或收起右侧 AI 教练栏。" if zh else "Show or hide Coach beside the editing tools."
        self.coach_collapse.setToolTip(tip)
        unread_flag = bool(self._coach_unread and collapsed)
        if bool(self.coach_collapse.property("unread")) != unread_flag:
            self.coach_collapse.setProperty("unread", unread_flag)
            self.coach_collapse.style().unpolish(self.coach_collapse)
            self.coach_collapse.style().polish(self.coach_collapse)
            self.coach_collapse.update()

    def _clear_control_highlight(self) -> None:
        if self._highlighted_label is not None:
            self._highlighted_label.setProperty("coachTarget", False)
            self._highlighted_label.style().unpolish(self._highlighted_label)
            self._highlighted_label.style().polish(self._highlighted_label)
            self._highlighted_label.update()
            self._highlighted_label = None
        self._highlight_timer.stop()

    def _locate_control(self, name: str) -> None:
        self.focus_button.setChecked(False)
        if self._compact_editor:
            self.coach_collapse.setChecked(True)
        if name=='local_gradients' or name.startswith('local_gradients.'):
            self.local_controller.locate(name.partition('.')[2] or None)
            return
        if name == "spots" or name.startswith("spots."):
            self.spots_controller.locate()
            return
        def reveal(widget, *, in_editor=True):
            self._navigation_target = widget
            def after_layout():
                if self._closing or self._navigation_target is not widget:
                    return
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
                if in_editor:
                    panel = self.edit_scroll.widget()
                    vp = self.edit_scroll.viewport()
                    if panel is not None and vp is not None:
                        for parent_widget in (widget.parentWidget(), self.color_grading, self.color_section, panel):
                            if parent_widget is not None and parent_widget.layout() is not None:
                                parent_widget.layout().activate()
                        target_h = panel.heightForWidth(vp.width()) if panel.hasHeightForWidth() else panel.sizeHint().height()
                        panel.resize(vp.width(), max(vp.height(), target_h))
                        if panel.layout() is not None:
                            panel.layout().activate()
                    self.edit_scroll.ensureWidgetVisible(widget, 0, 30)
            # Expanding a group posts a scroll-area resize. Scroll only after
            # that layout request, so a newly visible control is actually reached.
            QTimer.singleShot(0, self, after_layout)
        if name != "composition":
            section = (
                self.presets_section
                if name == "presets"
                else self.detail_section
                if name == "detail" or name.startswith("detail.")
                else self.lens_section
                if name.startswith("lens_corrections")
                else self.color_section
                if name.startswith("color_mixer")
                or name.startswith("color_grading")
                or name in ("white_balance", "vibrance", "saturation")
                else self.curve_section
                if name == "rgb_curve"
                else self.light_section
            )
            section.set_expanded(True)
            section.layout().activate()
            self.edit_scroll.widget().layout().activate()
        if name == "color_mixer" or name.startswith("color_mixer."):
            color = name.partition(".")[2]
            self.color_mixer.locate(color)
            self.tabs.setCurrentIndex(0)
            reveal(self.color_mixer.color)
            return
        if name == "color_grading" or name.startswith("color_grading."):
            sub = name.partition(".")[2]
            widget, label = self.color_grading.locate(sub or None)
            self.color_section.layout().activate()
            self.edit_scroll.widget().layout().activate()
            self._clear_control_highlight()
            self.tabs.setCurrentIndex(0)
            reveal(widget)
            self._highlighted_label = label
            label.setProperty("coachTarget", True)
            label.style().unpolish(label)
            label.style().polish(label)
            label.update()
            self._highlight_timer.start()
            return
        targets = {"exposure_ev": (self.exposure_slider, self.exposure_label),
                   "white_balance": (self.wb_mode, self.wb_form.labelForField(self.wb_mode)),
                   "contrast": (self.adjustment_sliders["contrast"], self.adjustment_labels["contrast"]),
                   "saturation": (self.adjustment_sliders["saturation"], self.adjustment_labels["saturation"]),
                   "rgb_curve": (self.curve, self.curve_label)}
        for parameter in ("highlights", "shadows", "whites", "blacks", "vibrance"):
            targets[parameter] = (self.adjustment_sliders[parameter], self.adjustment_labels[parameter])
        targets["lens_corrections"] = (self.lens_editor.sliders["distortion"], self.lens_editor.labels["distortion"])
        for parameter in ("distortion", "vignetting_ev", "ca_red", "ca_blue"):
            targets[f"lens_corrections.{parameter}"] = (self.lens_editor.sliders[parameter], self.lens_editor.labels[parameter])
        targets["detail"] = (self.detail_editor.sliders["sharpening"], self.detail_editor.labels["sharpening"])
        for parameter in ("sharpening", "masking", "luminance_nr", "chroma_nr"):
            targets[f"detail.{parameter}"] = (self.detail_editor.sliders[parameter], self.detail_editor.labels[parameter])
        targets["presets"] = (self.presets_panel.list_widget, self.presets_panel.header_label)
        targets["composition"] = (self.composition_button, self.composition_button)
        if name not in targets:
            return
        widget, label = targets[name]
        self._clear_control_highlight()
        self.tabs.setCurrentIndex(0)
        reveal(widget, in_editor=name != "composition")
        self._highlighted_label = label
        label.setProperty("coachTarget", True)
        label.style().unpolish(label)
        label.style().polish(label)
        label.update()
        self._highlight_timer.start()

    def apply_coach_action(self, action, *, applied_counts: tuple[int, int] | None = None,
                           scene_tag: str | None = None) -> bool:
        if not self.store.current or self._exporting or not self.exposure_slider.isEnabled():
            return False
        self._finish_gesture()
        before_values = self.store.current.values
        changes = getattr(action, "changes", ())
        if len(changes) > 1:
            self._ensure_edited_view()
            self.store.apply_changes(changes, primary_parameter=action.parameter)
            self._sync_controls(preserve_wb=True)
            self._after_edit(interactive=False)
        elif action.parameter == "raw_options":
            self._apply_white_balance(action.new_value)
        else:
            self.change_parameter(action.parameter, action.new_value, sync=True)
        if not action.is_applied(self.store.current.values):
            from .i18n import tr

            self.status.setText(tr(
                "The edit does not match all suggested targets.",
                "当前参数与全部建议目标不一致。",
            ))
            return False
        self.agent_memory.mark_last_applied(
            action.label,
            photo_id=self.store.current.photo_id,
            session_id=self.store.current.session_id,
        )
        has_local = action.parameter == "local_gradients" or any(p == "local_gradients" for p, _ in changes)
        if has_local:
            lg_val = self.store.current.local_gradients
            target_id = action.focus_control.partition(".")[2] if action.focus_control.startswith("local_gradients.") else (
                lg_val[-1].id if lg_val else None)
            self.local_gradients.set_values(lg_val, selected_id=target_id)
            self.local_controller.locate(target_id)
        elif action.focus_control:
            self._locate_control(action.focus_control)
        from .coach_view import _display_action_label
        from .i18n import get_language, tr

        shown_label = _display_action_label(action.label, get_language() == "zh")
        if applied_counts is not None and applied_counts[0] < applied_counts[1]:
            self.status.setText(native_shortcut_text(tr(
                f"Applied {applied_counts[0]}/{applied_counts[1]} selected coach edits: {shown_label} · Use Undo (Ctrl+Z) to compare.",
                f"已应用 {applied_counts[0]}/{applied_counts[1]} 项教练建议：{shown_label} · 可按撤销 (Ctrl+Z) 对比。",
            )))
        else:
            self.status.setText(native_shortcut_text(tr(
                f"Applied coach suggestion: {shown_label} · Use Undo (Ctrl+Z) to compare.",
                f"已应用教练建议：{shown_label} · 可按撤销 (Ctrl+Z) 对比。",
            )))
        eff_scene_tag = scene_tag
        if eff_scene_tag is None:
            fb_rep = getattr(self.coach_text._feedback, "agent_report", None)
            eff_scene_tag = classify_scene_tag(getattr(fb_rep, "current_preview", None))
        try:
            self.style_memory.record_applied_edit(
                before_values, self.store.current.values, self.store.current.goal,
                history_entry=self.store.undo_stack[-1] if self.store.undo_stack else None,
                scene_tag=eff_scene_tag,
            )
        except (OSError, ValueError):
            self._style_save_warning()
        return True

    def _request_trial_before_reference(self, source_id: str) -> None:
        state = self.store.current
        feedback = self.coach_text._feedback
        if (
            self._closing
            or self._exporting
            or state is None
            or feedback is None
            or (feedback.photo_id, feedback.session_id, feedback.state_version)
            != (state.photo_id, state.session_id, state.revision)
            or source_id not in ("camera_as_shot", "raw_baseline")
        ):
            return
        cancel = threading.Event()
        self._queue(
            Job(
                "trial_before_ref",
                self._generation,
                lambda s=state, rm=source_id, c=cancel: self.engine.render_trial_reference(
                    s, ref_mode=rm, cancel=c
                ),
                state,
                coach_token=self._coach_generation,
                cancel=cancel,
                trial_feedback=weakref.ref(feedback),
                trial_source=source_id,
            )
        )

    def _request_trial_subset_preview(self, selected_ids: tuple[str, ...]) -> None:
        state = self.store.current
        feedback = self.coach_text._feedback
        if (
            self._closing
            or self._exporting
            or state is None
            or feedback is None
            or not self.exposure_slider.isEnabled()
            or not feedback.actions
            or (feedback.photo_id, feedback.session_id, feedback.state_version)
            != (state.photo_id, state.session_id, state.revision)
            or self.question.text() != feedback.question
            or self.coach_text.reference_revision is not None
            or self.coach_text._superseded_question
            or self.coach_text._superseded_coach
            or self.coach_text._question_changed()
        ):
            return
        from .coach_actions import MaskCapacityError, compose_action_subset

        sel_action, sel_report, trial_idx = self.coach_response.selected_trial_action()
        base_action = sel_action if sel_action is not None else feedback.actions[0]
        base_report = sel_report if sel_report is not None else feedback.agent_report
        try:
            subset_action = compose_action_subset(base_action, selected_ids, state.values)
        except (ValueError, MaskCapacityError) as exc:
            self.coach_response.set_trial_subset_preview_error(tuple(selected_ids), str(exc), trial_index=trial_idx)
            return
        if subset_action is None or base_report is None or base_report.current_preview is None:
            self._cancel_trial_previews("trial_subset")
            self.coach_response.set_trial_subset_preview_error(
                tuple(selected_ids), "No change or missing reference", trial_index=trial_idx
            )
            return
        candidate = self.coach_response.active_trial_candidate()
        plan = candidate.plan if candidate is not None else feedback.agent_plan
        if plan is None:
            return
        changes = subset_action.changes or ((subset_action.parameter, subset_action.new_value),)
        candidate_values = replace(state.values, **dict(changes))
        cancel_ev = threading.Event()
        source_size = base_report.source_size or (self.preview.source_size if all(self.preview.source_size) else None)
        question = feedback.question

        def check_selection():
            # Use the original current edit, never the switchable comparison
            # reference. Render just the newly selected values on the serial worker.
            before = base_report.current_preview
            request = build_request(state, state, [], before, before, question,
                                    source_size=source_size, roi=base_report.roi)
            pixels = self.engine.render_trial_values(state, candidate_values, source_size=source_size, cancel=cancel_ev)
            report, _ = evaluate_trial_candidate(
                request, plan, (subset_action,), lambda values: before if values == state.values else pixels,
                cancel=cancel_ev, allow_detail=base_report.detail_inspected, allow_ca=base_report.corner_inspected,
            )
            return report

        self._queue(
            Job(
                "trial_subset",
                self._generation,
                check_selection,
                state,
                self._coach_generation,
                cancel=cancel_ev,
                trial_feedback=weakref.ref(feedback),
                trial_subset_ids=tuple(selected_ids),
                trial_index=trial_idx,
            )
        )

    def _apply_coach_subset_suggestion(
        self,
        index: int,
        selected_item_ids: tuple[str, ...],
        allow_previewed_override: bool,
    ) -> bool:
        return self._apply_coach_suggestion(
            index,
            allow_previewed_override=allow_previewed_override,
            selected_item_ids=selected_item_ids,
        )

    def _build_foreground_conflict_dialog(self, conflict) -> QMessageBox:
        from .i18n import get_language

        zh = get_language() == "zh"

        def _pct(before: float, delta: float) -> str:
            if before > 1e-6:
                pct = (delta / before) * 100.0
                return f"{pct:+.1f}%".replace("-", "\u2212")
            return f"{delta:+.4f}".replace("-", "\u2212")

        box_pct = _pct(conflict.box_before, conflict.box_delta)
        fg_pct = _pct(conflict.fg_before, conflict.fg_delta)
        dialog = QMessageBox(self.coach_response.trial if self.coach_response.trial.isVisible() else self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        if zh:
            dialog.setWindowTitle("确认覆盖暗部冲突")
            dialog.setText("选区变亮了，但暗部更暗。请检查人物亮度。")
            dialog.setInformativeText(
                f"选区整体亮度：{box_pct}\n"
                f"暗部亮度：{fg_pct}\n\n"
                "确认后将应用当前预览的所选调整（可一步撤销）。"
            )
            apply_btn = dialog.addButton("仍要应用", QMessageBox.ButtonRole.AcceptRole)
            cancel_btn = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        else:
            dialog.setWindowTitle("Confirm dark foreground override")
            dialog.setText("Selected region brightened overall, while its dark foreground darkened. Check whether the subject got darker.")
            dialog.setInformativeText(
                f"Whole region brightness: {box_pct}\n"
                f"Dark foreground brightness: {fg_pct}\n\n"
                "Confirming applies this exact previewed selection as one undoable edit."
            )
            apply_btn = dialog.addButton("Apply anyway", QMessageBox.ButtonRole.AcceptRole)
            cancel_btn = dialog.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_btn)
        dialog.setEscapeButton(cancel_btn)
        dialog._apply_button = apply_btn
        dialog._cancel_button = cancel_btn
        return dialog

    def _confirm_foreground_conflict_override(
        self,
        *,
        state,
        feedback,
        index: int,
        base_action,
        base_report,
        selected_item_ids: tuple[str, ...] | None,
    ) -> bool:
        from .i18n import get_language

        zh = get_language() == "zh"
        gen = self._generation
        coach_gen = self._coach_generation
        state_id = (state.photo_id, state.session_id, state.revision)
        question = self.question.text()
        live_roi = self.preview.coach_roi
        report_roi = getattr(base_report, "roi", None)
        if getattr(base_report, "foreground_conflict", None) is not None and live_roi != report_roi:
            self.status.setText(
                "当前选区与已复核结果不一致，未打开应用确认。"
                if zh
                else "Active region no longer matches the reviewed result; nothing was applied."
            )
            return False
        sel_ids = tuple(selected_item_ids) if selected_item_ids is not None else self.coach_response.selected_action_item_ids()
        cand_idx = self.coach_response.selected_trial_action()[2] if index == 0 else None
        sel_epoch = getattr(self.coach_response, "_selection_epoch", 0)
        roi_epoch = getattr(self, "_coach_roi_epoch", 0)
        q_epoch = getattr(self, "_question_epoch", 0)

        dialog = self._build_foreground_conflict_dialog(base_report.foreground_conflict)
        self._reviewing = True
        self._update_coach_status()
        try:
            dialog.exec()
            accepted = dialog.clickedButton() is getattr(dialog, "_apply_button", None)
        finally:
            self._reviewing = False
            dialog.deleteLater()
            self._update_coach_status()

        if not accepted:
            self.status.setText("已取消应用，未修改照片。" if zh else "Override cancelled; no edit was applied.")
            return False

        cur_state = self.store.current
        cur_feedback = self.coach_text._feedback
        still_valid = (
            not self._closing
            and not self._exporting
            and not self.coach.paused
            and self.exposure_slider.isEnabled()
            and not self.store.gesture_active
            and self._network_active is None
            and self._generation == gen
            and self._coach_generation == coach_gen
            and cur_state is state
            and cur_state is not None
            and (cur_state.photo_id, cur_state.session_id, cur_state.revision) == state_id
            and cur_feedback is feedback
            and self.question.text() == question
            and not self.coach_text._superseded_question
            and not self.coach_text._superseded_coach
            and self.coach_text.reference_revision is None
            and self.preview.coach_roi == live_roi
            and getattr(self, "_coach_roi_epoch", 0) == roi_epoch
            and getattr(self, "_question_epoch", 0) == q_epoch
            and getattr(self.coach_response, "_selection_epoch", 0) == sel_epoch
        )
        if still_valid and index == 0:
            cur_action, _, cur_idx = self.coach_response.selected_trial_action()
            cur_sel_ids = self.coach_response.selected_action_item_ids()
            cur_report = self.coach_response.selection_report()
            still_valid = (
                cur_idx == cand_idx
                and cur_action == base_action
                and cur_report is base_report
                and getattr(cur_report, "roi", None) == report_roi
                and cur_sel_ids == sel_ids
                and self.coach_response.can_apply_selection(selected_item_ids)
            )
        elif still_valid:
            still_valid = (
                cur_feedback.agent_report is base_report
                and getattr(base_report, "roi", None) == report_roi
            )
        if not still_valid:
            self.status.setText(
                "确认期间选区或照片状态已变化，未应用任何修改。"
                if zh
                else "Selection or photo state changed during confirmation; nothing was applied."
            )
            return False
        return True

    def _apply_coach_suggestion(
        self,
        index: int = 0,
        *,
        allow_previewed_override: bool = False,
        selected_item_ids: tuple[str, ...] | None = None,
    ) -> bool:
        state = self.store.current
        feedback = self.coach_text._feedback
        if state is None or feedback is None or self._exporting or not self.exposure_slider.isEnabled():
            return False
        if ((feedback.photo_id, feedback.session_id, feedback.state_version) !=
                (state.photo_id, state.session_id, state.revision) or self.question.text() != feedback.question
                or self.coach_text._superseded_question or self.coach_text._superseded_coach or self.store.gesture_active or self.coach_text.reference_revision is not None):
            return False
        actions = feedback.actions
        if bool(feedback.action_notice) or (feedback.agent_plan is not None and feedback.agent_plan.decision != "recommend"):
            return False
        if not (0 <= index < len(actions)) or (selected_item_ids is not None and index != 0):
            return False
        if index == 0:
            if not self.coach_response.can_apply_selection(selected_item_ids):
                return False
            sel_action, _, _ = self.coach_response.selected_trial_action()
            base_action = sel_action if sel_action is not None else actions[index]
            base_report = self.coach_response.selection_report()
        else:
            base_action = actions[index]
            base_report = feedback.agent_report
        if feedback.agent_plan:
            if not allow_previewed_override:
                if not base_report or not base_report.can_apply:
                    return False
            else:
                if not base_report or base_report.trial_preview is None:
                    return False
                if not base_report.can_apply and getattr(base_report, "foreground_conflict", None) is not None:
                    if not self._confirm_foreground_conflict_override(
                        state=state,
                        feedback=feedback,
                        index=index,
                        base_action=base_action,
                        base_report=base_report,
                        selected_item_ids=selected_item_ids,
                    ):
                        return False
                    self.coach_response.trial.hide()
        if selected_item_ids is not None:
            from .coach_actions import MaskCapacityError, compose_action_subset, extract_action_items

            all_items = extract_action_items(base_action, state.values)
            try:
                subset_action = compose_action_subset(base_action, selected_item_ids, state.values)
            except (ValueError, MaskCapacityError) as exc:
                self.status.setText(str(exc))
                return False
            if subset_action is None or subset_action.is_applied(state.values):
                return False
            ok = self.apply_coach_action(subset_action, applied_counts=(len(selected_item_ids), len(all_items)))
            if ok:
                self.coach_text.mark_applied_subset(subset_action, len(selected_item_ids), len(all_items))
                self.coach_response._sync_reader()
                self._update_coach_status()
            return ok
        if base_action.is_applied(state.values):
            return False
        ok = self.apply_coach_action(base_action)
        if ok and base_action != actions[index]:
            from .coach_actions import extract_action_items

            total_items = len(extract_action_items(base_action, state.values)) or 1
            self.coach_text.mark_applied_subset(base_action, total_items, total_items)
            self.coach_response._sync_reader()
            self._update_coach_status()
        return ok

    def _apply_lighting_recipe(self, recipe_id: str) -> bool:
        from .coach_actions import make_lighting_action
        state = self.store.current
        if state is None or self._exporting or not self.exposure_slider.isEnabled():
            return False
        try:
            action = make_lighting_action(recipe_id, state.values, preview=self.coach_text._preview_pixels,
                                         source_size=self.preview.source_size)
        except ValueError as error:
            self.status.setText(str(error))
            return False
        return self.apply_coach_action(action)

    def toggle_language(self, checked: bool = False) -> None:
        from .i18n import get_language
        new_lang = "zh" if get_language() == "en" else "en"
        self.set_language(new_lang)

    def set_language(self, lang: str) -> None:
        from .i18n import apply_workspace_language
        apply_workspace_language(self, lang)
        self._refresh_history()
        self._update_coach_status()

    def test_text_only(self) -> None:
        if self._coach_busy():
            return
        if (not self.api_settings or self.api_settings.config.protocol != "gemini" or
                self.coach_mode.currentIndex() != 1 or self.coach.paused or self._closing or
                self._network_active is not None or self._reviewing or self._exporting):
            return
        if self.api_budget.blocked_reason:
            self.coach_text.show_diagnostic_notice(
                **build_budget_shortfall_notice(
                    self.api_budget.blocked_reason,
                    cancelled=False,
                    is_local=False,
                    is_text_probe=True,
                )
            )
            self._update_coach_status()
            return
        settings = self.api_settings
        effective_cfg = (replace(settings.config, max_output_tokens=8192)
                         if settings.config.protocol == "gemini" and settings.config.max_output_tokens <= 1500
                         and settings.config.model.startswith(("gemini-3.", "gemini-4"))
                         else settings.config)
        job = Job("text_probe", self._generation, lambda: None, coach_token=self._coach_generation)
        self._reviewing = True
        self._update_coach_status()
        try:
            dialog = TextProbeReviewDialog(self, effective_cfg, self.api_budget)
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            dialog.deleteLater()
        finally:
            self._reviewing = False
            self._update_coach_status()
        if not accepted:
            self.coach_text.setPlainText("Text test cancelled before sending. No API attempt was made.", kind="cancelled")
            return
        if (self._closing or self.coach.paused or self._exporting or self.api_settings is not settings or
                self.coach_mode.currentIndex() != 1 or job.coach_token != self._coach_generation or
                job.generation != self._generation or self._network_active is not None):
            self.coach_text.setPlainText("Settings or session changed during review. No text test was sent.")
            return
        try:
            key = resolve_api_key(settings, self.credentials)
            ApiCoach(effective_cfg, key)  # Validate credentials before reserving an attempt.
            ticket = self.api_budget.reserve()
        except BudgetExceeded as error:
            self.coach_text.show_diagnostic_notice(
                **build_budget_shortfall_notice(
                    str(error),
                    cancelled=False,
                    is_local=False,
                    is_text_probe=True,
                )
            )
            self._update_coach_status()
            return
        except (ApiError, ValueError, RuntimeError) as error:
            self.coach_text.setPlainText(str(error), kind="error")
            self._update_coach_status()
            return
        cancel, progress = threading.Event(), TransportProgress()
        worker = Worker(lambda: run_text_probe(effective_cfg, key, cancel, progress=progress))
        worker.signals.done.connect(self._network_done)
        self._network_active = (worker, job, cancel, ticket)
        self._network_progress = (progress, settings.config.timeout_seconds)
        self._update_network_progress()
        self._network_timer.start()
        self._update_coach_status()
        self.network_pool.start(worker)

    def _enqueue_agent_tool(self, payload) -> None:
        snapshot, coach_token, fn, box, done_event, cancel_event = payload
        if (self._closing or cancel_event.is_set() or self.coach.paused or
                coach_token != self._coach_generation or not self.store.accepts(snapshot)):
            box.append((None, CancelledError()))
            done_event.set()
            return

        def wrapped():
            try:
                box.append((fn(), None))
            except Exception as exc:
                box.append((None, exc))
            finally:
                done_event.set()

        self._queue(Job("agent_tool", self._generation, wrapped, snapshot, coach_token, cancel=cancel_event))

    def _run_serial_agent_tool(self, snapshot, coach_token: int, cancel_event: threading.Event, fn):
        if cancel_event.is_set() or self._closing or coach_token != self._coach_generation:
            raise CancelledError()
        box: list = []
        done_event = threading.Event()
        payload = (snapshot, coach_token, fn, box, done_event, cancel_event)
        if threading.get_ident() == self._gui_thread_id:
            self._enqueue_agent_tool(payload)
            app = QApplication.instance()
            while not done_event.wait(0.01):
                if app is not None:
                    app.processEvents()
                if cancel_event.is_set() or self._closing or coach_token != self._coach_generation:
                    raise CancelledError()
        else:
            self._agentToolRequested.emit(payload)
            while not done_event.wait(0.025):
                if cancel_event.is_set() or self._closing or coach_token != self._coach_generation:
                    raise CancelledError()
        if not box:
            raise CancelledError()
        res, err = box[0]
        if err is not None:
            raise err
        return res

    def _confirm_budget_shortfall(self, budget: SessionBudget, requested_turns: int, reason: str) -> int | None:
        """Explicitly notify the user when remaining session budget cannot cover requested_turns (never silently downgrade)."""
        from .i18n import get_language, tr

        localized_reason = localize_budget_reason(reason, zh=get_language() == "zh")
        affordable = 0
        for candidate in range(requested_turns - 1, 0, -1):
            if budget.can_authorize_turns(candidate) is None:
                affordable = candidate
                break
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Session budget insufficient for turn limit", "当前会话预算不足"))
        if affordable >= 1:
            detail = tr(
                f"{localized_reason}\n\n"
                f"PhotoCoach will not silently downgrade your {requested_turns}-turn verification budget. "
                f"You can run explicitly with up to {affordable} turn(s), raise your session budget, or cancel.",
                f"{localized_reason}\n\n"
                f"PhotoCoach 不会静默降级你请求的 {requested_turns} 轮验证上限。"
                f"你可以明确选择以剩余 {affordable} 轮运行、先提高会话预算，或取消本次请求。",
            )
        else:
            detail = tr(
                f"{localized_reason}\n\nRaise your session budget in AI settings or cancel.",
                f"{localized_reason}\n\n请在 AI 设置中提高当前会话预算，或取消本次请求。",
            )
        box.setText(detail)
        use_affordable_btn = None
        if affordable >= 1:
            use_affordable_btn = box.addButton(
                tr(f"Run with {affordable} turn(s)", f"以 {affordable} 轮运行"),
                QMessageBox.ButtonRole.AcceptRole,
            )
        adjust_btn = box.addButton(tr("Adjust budget…", "调整预算…"), QMessageBox.ButtonRole.ActionRole)
        cancel_btn = box.addButton(tr("Cancel", "取消"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if use_affordable_btn is not None and clicked is use_affordable_btn:
            return affordable
        if clicked is adjust_btn:
            QTimer.singleShot(0, self._open_coach_budget_settings)
        return None

    def _save_agent_preferences(self, prefs: dict[str, object]) -> None:
        self._agent_preferences = dict(prefs)
        if self.ui_settings_store is not None:
            try:
                self.ui_settings_store.save_agent_preferences(self._agent_preferences)
            except SettingsError:
                pass

    def review_api_request(self, request, job) -> None:
        if (self._closing or self._network_active or self._reviewing or not self.api_settings or
                self.coach_mode.currentIndex() != 1 or self.coach.paused or self._exporting or
                job.coach_token != self._coach_generation or not self.store.accepts(job.snapshot)):
            return
        budget = self._coach_budget()
        is_local_proto = bool(self.api_settings and self.api_settings.config.protocol == "ollama")
        if budget.blocked_reason:
            self.coach_text.show_diagnostic_notice(
                **build_budget_shortfall_notice(
                    budget.blocked_reason,
                    cancelled=False,
                    is_local=is_local_proto,
                    show_diagnostics_link=bool(self.trace_store.load_recent(limit=1)),
                )
            )
            self._update_coach_status()
            return
        settings = self.api_settings
        if settings.config.protocol == "ollama":
            local_out = 0 if settings.config.max_output_tokens in (0, 4096, 8192) else settings.config.max_output_tokens
            effective_cfg = replace(
                settings.config,
                endpoint=self.local_config.endpoint,
                model=self.local_config.model,
                max_output_tokens=local_out,
            )
        elif settings.config.protocol == "gemini" and (
            settings.config.max_output_tokens <= 1500 or settings.config.timeout_seconds <= 60
        ):
            effective_cfg = replace(
                settings.config,
                max_output_tokens=max(settings.config.max_output_tokens, 8192),
                timeout_seconds=max(settings.config.timeout_seconds, 90),
            )
        else:
            effective_cfg = settings.config
        # Snapshot the text sources before review, so a later dispatch uses the same edit history.
        scene_tag = classify_scene_tag(getattr(request, "current_preview", None))
        style_snippet = self.style_memory.prompt_snippet(scene_tag=scene_tag)
        style_prof = self.style_memory.style_profile(scene_tag=scene_tag) if self.style_memory.enabled else None
        active_style_profile = (
            style_prof
            if (style_prof and style_prof.get("sample_count", 0) >= 2 and style_prof.get("axes"))
            else None
        )
        working_snippet = self.agent_memory.prompt_snippet()
        traj_digest = self.agent_memory.trajectory_digest(
            job.snapshot.values,
            events=self.store.project_events(),
            photo_id=job.snapshot.photo_id,
            session_id=job.snapshot.session_id,
        )
        active_traj_digest = (
            traj_digest
            if (traj_digest["snapshots_analyzed"] >= 2 or traj_digest["risk_level"] != "low" or traj_digest["undo_count"] > 0)
            else None
        )
        agent_context_options = {
            "playbook": self.playbook,
            "working_memory_snippet": working_snippet,
            "style_memory_snippet": style_snippet,
            "trajectory_digest": active_traj_digest,
        }
        skip_session = False
        turn_policy = str(self._agent_preferences.get("turn_policy") or "auto")
        max_turns = auto_turn_limit_for_protocol(effective_cfg.protocol)
        max_trials: int | None = None
        retouch_mode = str(self._agent_preferences.get("retouch_mode") or "full_retouch")
        self._reviewing = True
        self._update_coach_status()
        try:
            if self._review_settings is settings:
                accepted = True
                include_before = self._review_include_before
                turn_policy = getattr(self, "_review_turn_policy", "auto")
                max_turns = getattr(self, "_review_max_turns", max_turns)
                max_trials = getattr(self, "_review_max_trials", None)
                retouch_mode = getattr(self, "_review_retouch_mode", "full_retouch")
            else:
                try:
                    dialog = SendReviewDialog(
                        self, request, effective_cfg, budget, agent_preferences=self._agent_preferences,
                        agent_context_builder=partial(agent_request_context, request, **agent_context_options),
                    )
                except TypeError:
                    dialog = SendReviewDialog(self, request, effective_cfg, budget)
                accepted = dialog.exec() == QDialog.DialogCode.Accepted
                include_before = dialog.include_before.isChecked()
                skip_session = dialog.skip_session.isChecked()
                if hasattr(dialog, "selected_turn_policy"):
                    turn_policy = dialog.selected_turn_policy()
                else:
                    turn_policy = "custom"
                max_turns = getattr(dialog, "selected_max_turns", lambda: 1)()
                max_trials = getattr(dialog, "selected_max_trials", lambda: None)()
                retouch_mode = getattr(dialog, "selected_retouch_mode", lambda: "full_retouch")()
                if accepted and hasattr(dialog, "agent_preferences_snapshot"):
                    self._save_agent_preferences(dialog.agent_preferences_snapshot())
                dialog.deleteLater()
        finally:
            self._reviewing = False
            self._update_coach_status()
        if not accepted:
            self.coach_text.setPlainText("Request cancelled before sending. No API attempt was made.", kind="cancelled")
            return
        if (self._closing or self.coach.paused or self._exporting or self.api_settings is not settings or
                self.coach_mode.currentIndex() != 1 or job.coach_token != self._coach_generation or
                not self.store.accepts(job.snapshot)):
            self.coach_text.setPlainText("The edit or question changed during review. Analyze again; nothing was sent.")
            return
        if skip_session:
            self._review_settings = settings
            self._review_include_before = include_before
            self._review_turn_policy = turn_policy
            self._review_max_turns = max_turns
            self._review_max_trials = max_trials
            self._review_retouch_mode = retouch_mode
        if max_turns > 1:
            shortfall = budget.can_authorize_turns(max_turns)
            if shortfall is not None:
                chosen = self._confirm_budget_shortfall(budget, max_turns, shortfall)
                if chosen is None:
                    self.coach_text.show_diagnostic_notice(
                        **build_budget_shortfall_notice(
                            shortfall,
                            cancelled=True,
                            is_local=effective_cfg.protocol == "ollama",
                            show_diagnostics_link=bool(self.trace_store.load_recent(limit=1)),
                        )
                    )
                    self._update_coach_status()
                    return
                max_turns = chosen
                turn_policy = "custom"
        if max_turns <= 1:
            retouch_mode = "coach"
        try:
            # Credentials are read only for a user-confirmed request, never logged or serialized.
            key = resolve_api_key(settings, self.credentials)
            adapter = ApiCoach(effective_cfg, key)
            if effective_cfg.protocol == "ollama":
                if not getattr(self.local_config, "supports_tools", True):
                    adapter.supports_tools = False
                if not getattr(adapter, "supports_tools", False):
                    max_turns = 1
                    retouch_mode = "coach"
            if effective_cfg.protocol == "ollama" and self._local_dialog and self._local_dialog.busy:
                raise ApiError("busy")
            ticket = budget.reserve()
        except BudgetExceeded as error:
            self.coach_text.show_diagnostic_notice(
                **build_budget_shortfall_notice(
                    str(error),
                    cancelled=False,
                    is_local=effective_cfg.protocol == "ollama",
                    show_diagnostics_link=bool(self.trace_store.load_recent(limit=1)),
                )
            )
            self._update_coach_status()
            return
        except (ApiError, ValueError, RuntimeError) as error:
            self.coach_text.setPlainText(str(error), kind="error")
            self._update_coach_status()
            return
        cancel = threading.Event()
        use_agent_loop = (max_turns > 1 and getattr(adapter, "supports_tools", False) and hasattr(adapter, "step"))
        run_budget = resolve_run_budget(
            effective_cfg.protocol,
            turn_policy=turn_policy,
            custom_max_turns=max_turns if turn_policy == "custom" else None,
            custom_max_trials=max_trials if turn_policy == "custom" else None,
            timeout_seconds=effective_cfg.timeout_seconds,
            retouch_mode=retouch_mode,
        )
        progress = AgentProgress(run_budget.max_llm_turns) if use_agent_loop else TransportProgress()
        if effective_cfg.protocol == "ollama":
            progress.advance("local_preparing")
        job.coach_request = request
        local_config = self.local_config
        user_presets_snap = tuple(self._presets)
        snapshots_snap = tuple(self.store.snapshots)

        def run_coach_call():
            if not use_agent_loop:
                return adapter.analyze(request, cancel_event=cancel, include_before=include_before, progress=progress)
            runtime = AgentRuntime(
                adapter,
                build_default_tool_registry(),
                run_budget=run_budget,
                session_budget=budget,
                **agent_context_options,
                style_profile=active_style_profile,
                compactor=compact_conversation,
            )
            return runtime.run(
                request,
                state=job.snapshot,
                include_before=include_before,
                initial_ticket=ticket,
                render_trial=lambda values: self._run_serial_agent_tool(
                    job.snapshot, job.coach_token, cancel,
                    lambda: self.engine.render_trial_values(
                        job.snapshot, values, source_size=request.source_size, cancel=cancel),
                ),
                render_crop_100pct=lambda x, y, s, apply_current_edits=True: self._run_serial_agent_tool(
                    job.snapshot, job.coach_token, cancel,
                    lambda: self.engine.inspect_region_100pct(
                        job.snapshot, x, y, s, apply_current_edits=apply_current_edits, cancel=cancel),
                ),
                inspect_cfa=lambda x, y, p: self._run_serial_agent_tool(
                    job.snapshot, job.coach_token, cancel,
                    lambda: self.engine.inspect_raw_headroom(job.snapshot, x, y, p),
                ),
                user_presets=user_presets_snap,
                snapshots=snapshots_snap,
                cancel=cancel,
                progress=progress,
                stale_check=lambda: (
                    self._closing or cancel.is_set() or self.coach.paused
                    or job.generation != self._generation or job.coach_token != self._coach_generation
                ),
            )

        def analyze():
            if effective_cfg.protocol == "ollama":
                try:
                    self.local_runtime.ensure_ready(local_config, cancel)
                except Exception as exc:
                    raise ApiError("configuration", local_detail=str(exc)) from None
                if not self.local_runtime.inference_lock.acquire(blocking=False):
                    raise ApiError("busy")
                try:
                    from .ollama_client import model_supports_tools
                    if use_agent_loop and not model_supports_tools(effective_cfg.model, port=local_config.port):
                        adapter.supports_tools = False
                        return adapter.analyze(request, cancel_event=cancel, include_before=include_before, progress=progress)
                    return run_coach_call()
                finally:
                    self.local_runtime.inference_lock.release()
            return run_coach_call()

        worker = Worker(analyze)
        worker.signals.done.connect(self._network_done)
        self._network_active = (worker, job, cancel, ticket)
        self._network_budget = budget
        self._network_progress = (progress, effective_cfg.timeout_seconds)
        self._update_network_progress()
        self._network_timer.start()
        self._update_coach_status()
        self.network_pool.start(worker)

    def _update_network_progress(self) -> None:
        if self._network_active is None or self._network_progress is None:
            return
        _, job, cancel, _ = self._network_active
        if (self._closing or cancel.is_set() or self.coach.paused or self.coach_mode.currentIndex() != 1 or
                job.generation != self._generation or job.coach_token != self._coach_generation or
                (job.kind != "text_probe" and not self.store.accepts(job.snapshot))):
            return
        progress, limit = self._network_progress
        limit = round(progress.attempt_timeout or limit, 1)
        stage, elapsed = progress.snapshot()
        from .i18n import AGENT_FINALIZING, AGENT_REASONING, get_language, tr
        zh = get_language() == "zh"
        context = (tr("Text-only test · No photo or edit data", "纯文本测试 · 不含照片或编辑数据")
                   if job.kind == "text_probe" else tr("State", "状态") + f" v{job.snapshot.revision}")
        connection_hint = (transport_stage_label(stage, zh=zh) + " · " +
                           tr(f"{limit:g}s total connection limit", f"连接总限时 {limit:g}s") + " · " + context)
        caption = tr("Text-only test", "纯文本测试") if job.kind == "text_probe" else tr("Analyzing selected previews", "正在分析所选预览")
        local = bool(self.api_settings and self.api_settings.config.protocol == "ollama" and job.kind != "text_probe")
        if local:
            caption = (tr("Preparing local model…", "正在准备本地模型…") if stage == "local_preparing" else
                       tr("Loading local model / analyzing photo…", "正在加载本地模型或分析照片…"))
        loading_notice = tr("First use may take longer while the model loads into memory. You can cancel.",
                            "首次使用可能需要较长时间将模型加载到内存或显存，请稍候；也可取消。")
        hint = loading_notice if local else connection_hint
        timer = f" · {elapsed:.1f} / {limit:g}s"
        if job.kind == "text_probe":
            self.coach_text.setPlainText(caption + timer)
        elif isinstance(progress, AgentProgress):
            turn, max_turns, step_label, active_detail, spans = progress.live_trace_snapshot()
            active_step, stage_hint = format_live_agent_step(
                turn, max_turns, step_label, active_detail, stage, zh=zh,
            )
            # Between transfers, the previous socket's stage and clock are obsolete.
            if step_label and step_label not in (AGENT_REASONING, AGENT_FINALIZING) and step_label not in TRANSPORT_STAGES:
                timer = ""
                hint = active_step
            self.coach_text.show_live_progress(
                caption + timer,
                spans=spans,
                active_step=active_step,
                stage_hint=stage_hint,
                notice=loading_notice if local and timer else "",
                zh=zh,
            )
        else:
            _, stage_hint = format_live_agent_step(0, 1, "", "", stage, zh=zh)
            self.coach_text.show_live_progress(
                caption + timer,
                active_step=stage_hint + ("…" if stage_hint and not stage_hint.endswith("…") else ""),
                notice=loading_notice if local else "",
                zh=zh,
            )
        self.coach_hint.setText(hint)
        self._sync_coach_presentation()

    def _record_coach_advice(self, feedback: CoachFeedback, values: EditValues | None, *, spans=()) -> None:
        plan = getattr(feedback, "agent_plan", None)
        actions = tuple(getattr(feedback, "actions", ()) or ())
        self.agent_memory.record(
            feedback.photo_id,
            feedback.session_id,
            TurnSummary(
                state_version=feedback.state_version,
                question=feedback.question,
                decision=plan.decision if plan else "legacy",
                objective=plan.objective if plan else (feedback.answer or feedback.main_change)[:120],
                tools_used=tuple(
                    s.name for s in spans if getattr(s, "node", "") in ("tool_call", "trial_render")
                ),
                action_label=actions[0].label if actions else "",
                applied=bool(actions) and values is not None and all(a.is_applied(values) for a in actions),
                parameters=values.to_dict() if values is not None else None,
                proposed_actions=tuple(a.label for a in actions[:6]),
                next_step=feedback.next_step_or_stop,
                watch_stop=feedback.observe_and_stop_when,
                goal=values.goal if values is not None else "",
            ),
        )

    def _network_done(self, result, error) -> None:
        if self._network_active is None:
            return
        _, job, cancel, ticket = self._network_active
        self._network_active = None
        self._network_timer.stop()
        self._network_progress = None
        active_budget = self._network_budget or self.api_budget
        is_agent_run = isinstance(result, AgentRunResult)
        success = error is None and isinstance(
            result, TextProbeResult if job.kind == "text_probe" else (ApiResult, AgentRunResult)
        )
        if not active_budget.is_settled(ticket):
            in_tok = result.total_input_tokens if is_agent_run else (result.input_tokens if success else None)
            out_tok = result.total_output_tokens if is_agent_run else (result.output_tokens if success else None)
            active_budget.settle(ticket, in_tok if success else None, out_tok if success else None, success=success)
        self._network_budget = None
        valid = (not self._closing and not cancel.is_set() and not self.coach.paused and
                 self.coach_mode.currentIndex() == 1 and job.generation == self._generation and
                 job.coach_token == self._coach_generation and
                 (job.kind == "text_probe" or self.store.accepts(job.snapshot)))
        if valid:
            if success and job.kind == "text_probe":
                self.coach_text.setPlainText(result.text())
            elif success and (result.feedback.photo_id, result.feedback.session_id, result.feedback.state_version) == (
                    job.snapshot.photo_id, job.snapshot.session_id, job.snapshot.revision):
                if is_agent_run:
                    request = job.coach_request
                    try:
                        if request is not None:
                            lits = forbidden_trace_literals(job.snapshot, request)
                            self.trace_store.record_run(
                                request.request_id,
                                result.to_record(request),
                                forbidden_literals=lits,
                            )
                            if self.coach_response.reader.isVisible() and self.coach_response.diagnostics_visible:
                                self.coach_response.refresh_diagnostics()
                            export_otel_spans(request.request_id, result.spans, {
                                "turns_used": result.turns_used,
                                "tool_calls_used": result.tool_calls_used,
                                "protocol": result.protocol,
                            }, forbidden_literals=lits)
                    except Exception:
                        pass
                    if result.feedback.agent_plan is not None and result.feedback.agent_report is None:
                        request = job.coach_request
                        if request is None:
                            self.coach_text.setPlainText("The analysis snapshot is unavailable. Analyze again; no edit was applied.", kind="error")
                        else:
                            from .i18n import tr
                            self.coach_text.setPlainText(tr("Rendering and checking the proposed edit…", "正在生成并检查试调…"))
                            trial_cancel = threading.Event()
                            pending_feedback = replace(result.feedback, agent_trace=result.spans)
                            self._queue(Job("coach_check", self._generation,
                                lambda: self.engine.check_coach_trial(job.snapshot, request, pending_feedback, cancel=trial_cancel),
                                job.snapshot, job.coach_token, cancel=trial_cancel))
                    else:
                        self._pending_candidate_refinement = None
                        self._record_coach_advice(result.feedback, job.snapshot.values, spans=result.spans)
                        self.coach_text.show_feedback(result.feedback)
                elif result.feedback.agent_plan is not None:
                    request = job.coach_request
                    if request is None:
                        self.coach_text.setPlainText("The analysis snapshot is unavailable. Analyze again; no edit was applied.", kind="error")
                    else:
                        from .i18n import tr
                        self.coach_text.setPlainText(tr("Rendering and checking the proposed edit…", "正在生成并检查试调…"))
                        trial_cancel = threading.Event()
                        self._queue(Job("coach_check", self._generation,
                            lambda: self.engine.check_coach_trial(job.snapshot, request, result.feedback, cancel=trial_cancel),
                            job.snapshot, job.coach_token, cancel=trial_cancel))
                else:
                    self._pending_candidate_refinement = None
                    self._record_coach_advice(result.feedback, job.snapshot.values)
                    self.coach_text.show_feedback(result.feedback)
                if (result.live_photo_response and self.api_settings and self.api_settings.config.model
                        and self.api_settings.remember_settings):
                    try:
                        if self.model_catalog_store:
                            self.model_catalog_store.mark_model_verified(self.api_settings.config.model,
                                provider=infer_provider(self.api_settings.config), scope=credential_target(self.api_settings.config))
                    except CatalogError:
                        self.coach_catalog_status.setText('Photo reply received; local verification record could not be saved.')
            else:
                # Never display arbitrary provider/transport exception bodies.
                proto = self.api_settings.config.protocol if self.api_settings else ""
                model = self.api_settings.config.model if self.api_settings else ""
                lits = forbidden_trace_literals(job.snapshot, job.coach_request)
                notice = build_single_photo_error_notice(
                    error,
                    protocol=proto,
                    is_text_probe=job.kind == "text_probe",
                    forbidden_literals=lits,
                )
                if not (success and error is None):
                    self._record_aborted_trace(
                        job,
                        error,
                        protocol=proto,
                        model=model,
                        safe_reason=notice["detail_en"],
                    )
                self.coach_text.show_diagnostic_notice(**notice)
        self._update_coach_status()
        if self._closing:
            QTimer.singleShot(0, self.close)

    def _auto_binding(self):
        state = self.store.current
        return None if state is None else (state.photo_id, state.session_id, state.revision, self._coach_generation)

    def _auto_edit_key(self):
        state = self.store.current
        return None if state is None else (state.session_id, replace(state.values, goal=""))

    def _cancel_auto_coach(self, *_):
        self.auto_schedule.cancel()
        self._auto_timer.stop()
        if hasattr(self, "auto_status"):
            self._update_auto_status()

    def _auto_mode_changed(self, enabled):
        self._cancel_auto_coach()
        self._auto_observed = self._auto_edit_key()
        # Invalidate a running local result when opt-out changes.
        self._invalidate_coach("Automatic local mock enabled. Make an edit to begin." if enabled else
                               "Automatic local mock off. Manual analysis remains available.", keep_reference=True)
        self._update_coach_status()

    def _auto_timing_changed(self, *_):
        self.auto_schedule.idle_seconds = self.auto_idle.value()
        self.auto_schedule.interval_seconds = self.auto_interval.value()
        self.auto_schedule.released()

    def _auto_note_edit(self):
        key = self._auto_edit_key()
        changed = key != self._auto_observed
        self._auto_observed = key
        if (changed and key is not None and self.auto_mock.isChecked()
                and self.coach_mode.currentIndex() == 0 and not self.coach.paused and not self._closing):
            self.auto_schedule.offer(self._auto_binding())
            self._auto_timer.start()
        self._update_auto_status()

    def _update_auto_status(self):
        if not self.auto_mock.isChecked():
            message = "Auto mock off"
        elif self.coach.paused:
            message = "Auto mock paused"
        elif self.auto_schedule.pending is not None:
            message = "Auto mock waiting for idle / available worker"
        elif self._active and self._active[1].kind == "coach":
            message = "Auto mock analyzing"
        else:
            message = "Auto mock ready · waiting for an image edit"
        self.auto_status.setText(message)

    def _poll_auto_coach(self):
        if (not self.auto_mock.isChecked() or self.coach_mode.currentIndex() != 0
                or self.coach.paused or self._closing or not self.store.current):
            self._cancel_auto_coach()
            return
        blocked = (self.store.gesture_active or self._active is not None or self._pending is not None
                   or self._pending_detail is not None or self._pending_backdrop is not None
                   or self._pending_compare is not None
                   or bool(self._protected_jobs) or self._exporting
                   or self._network_active is not None or self._reviewing or self._render_timer.isActive()
                   or self._settle_timer.isActive()
                   or not self.analyze_button.isEnabled() or QApplication.activeModalWidget() is not None
                   or self.goal.hasFocus() or self.question.hasFocus())
        if self.auto_schedule.take(self._auto_binding(), blocked=blocked):
            self._auto_timer.stop()
            if self.coach.calls >= self.coach.limit:
                self.auto_mock.setChecked(False)
                self.coach_text.setPlainText("Auto mock stopped: local analysis limit reached. Editing remains available.")
                return
            self.analyze(automatic=True)
        elif self.auto_schedule.pending is None:
            self._auto_timer.stop()
        self._update_auto_status()

    def analyze(self, *, automatic=False, follow_up: bool = False) -> None:
        if self._coach_busy() or self._reviewing or self._closing:
            return
        if automatic and (not self.auto_mock.isChecked() or self.coach_mode.currentIndex() != 0):
            return
        if (not automatic and self.coach_mode.currentIndex() == 1 and self.api_settings is None
                and not self.coach.paused and not self._exporting and not self._closing):
            self._show_coach_selection()
            return
        if (self.coach_mode.currentIndex() == 1 and self.api_settings and
                classify_model(infer_provider(self.api_settings.config), self.api_settings.config.model) == 'unsupported'):
            self.coach_text.setPlainText('This model is not suitable for photo coaching. Choose an image-analysis model. No request was sent.', kind="error")
            return
        if not self.store.current or self.coach.paused or self._exporting or not self.analyze_button.isEnabled():
            return
        want_follow_up = (not automatic) and (follow_up or self._pending_follow_up)
        self._pending_follow_up = False
        self._finish_gesture()
        self.change_goal()
        self._coach_cancel_requested = False
        self.auto_schedule.started()
        self._auto_timer.stop()
        self._render_timer.stop()
        state = self.store.current
        before = self.store.before_last_edit()
        events = self.store.project_events()
        follow_up_ctx = None
        if want_follow_up:
            prior = self.agent_memory.last_advice_for(state.photo_id, state.session_id)
            if prior is not None:
                follow_up_ctx = self.agent_memory.follow_up_context(events, state)
                if prior.parameters is not None:
                    before = replace(
                        state.with_values(EditValues.from_dict(prior.parameters)),
                        revision=prior.state_version,
                        compare_baseline=False,
                        compare_snapshot=None,
                    )
        question = self.question.text()
        roi = self.preview.coach_roi
        token = self._coach_generation
        req_kwargs: dict[str, Any] = {}
        if follow_up_ctx is not None:
            req_kwargs["follow_up"] = follow_up_ctx
        if roi is not None:
            req_kwargs["roi"] = roi
        if (not automatic) and (not want_follow_up) and self._pending_candidate_refinement is not None:
            ref_key, ref_headers, ref_ctx = self._pending_candidate_refinement
            first_line = question.split("\n", 1)[0]
            header_ok = (not ref_headers) or any(first_line.startswith(h) for h in ref_headers)
            if ref_key == (state.photo_id, state.session_id, state.revision) and header_ok:
                req_kwargs["candidate_refinement"] = copy.deepcopy(ref_ctx)
            else:
                self._clear_pending_candidate_refinement()
        from .i18n import tr
        self.coach_text.setPlainText(tr("Preparing matching previews…", "正在准备匹配的预览…"))
        if self.coach_mode.currentIndex() == 1:
            if self.api_settings is None:
                if self.dev_mode:
                    self.coach_text.setPlainText("Configure an endpoint and model first. Mock remains available without a key.")
                else:
                    self.coach_text.setPlainText("Set up AI coach to ask questions. No request was sent.")
                self.request_preview()
                if not self.dev_mode:
                    self.configure_api()
                return
            self._queue(Job("api_prepare", self._generation,
                lambda kw=dict(req_kwargs): self.engine.coach_request(state, before, events, question, **kw),
                state, token))
            return
        def analyze_current():
            request = self.engine.coach_request(state, before, events, question, **req_kwargs)
            return self.engine.check_coach_trial(state, request, self.coach.analyze(request))
        self._queue(Job("coach", self._generation, analyze_current, state, token, automatic=automatic))

    def _batch_connection_summary(self) -> tuple[bool, bool, str, str, bool]:
        settings = self.api_settings
        if settings is None:
            return False, False, "ollama", "", True
        cfg = settings.config
        if cfg.protocol == "ollama":
            from .ollama_client import model_supports_tools

            model = self.local_config.model
            host = urlsplit(self.local_config.endpoint).hostname or "127.0.0.1"
            supports_tools = bool(getattr(self.local_config, "supports_tools", True)) and model_supports_tools(
                model, port=self.local_config.port
            )
            return True, False, "ollama", f"{model} · {host}", supports_tools
        host = urlsplit(cfg.endpoint).hostname or cfg.protocol
        return True, True, cfg.protocol, f"{cfg.model} · {host}", True

    def _build_batch_runtime_preparer(self, api_cfg: ApiConfig):
        return self._local_ai.build_batch_preparer(api_cfg)

    def _build_batch_adapter(self) -> tuple[ApiCoach, Any]:
        settings = self.api_settings
        if settings is None:
            raise ValueError("Configure an AI Coach connection first.")
        if settings.config.protocol == "ollama":
            if self._local_ai.is_dialog_busy():
                raise ApiError("busy")
            local_out = 0 if settings.config.max_output_tokens in (0, 4096, 8192) else settings.config.max_output_tokens
            effective_cfg = replace(
                settings.config,
                endpoint=self.local_config.endpoint,
                model=self.local_config.model,
                max_output_tokens=local_out,
            )
            adapter = ApiCoach(effective_cfg, "")
            if not getattr(self.local_config, "supports_tools", True):
                adapter.supports_tools = False
            return adapter, effective_cfg
        effective_cfg = (
            replace(
                settings.config,
                max_output_tokens=max(settings.config.max_output_tokens, 8192),
                timeout_seconds=max(settings.config.timeout_seconds, 90),
            )
            if settings.config.protocol == "gemini"
            and (settings.config.max_output_tokens <= 1500 or settings.config.timeout_seconds <= 60)
            else settings.config
        )
        key = resolve_api_key(settings, self.credentials)
        return ApiCoach(effective_cfg, key), effective_cfg

    def _open_batch_review_target(self, target: Path) -> None:
        if self._closing or self._exporting or not self.open_button.isEnabled():
            return
        path = Path(target)
        if not path.is_file() or not self._allow_discard():
            return
        if path.suffix.lower() == ".photocoach":
            self.open_project(path)
        else:
            self.open_raw(path)
        self.raise_()
        self.activateWindow()

    def open_batch_retouch(self) -> None:
        if self._closing:
            return
        from .batch_ui import BatchRetouchDialog
        from .i18n import get_language

        if self._batch_dialog is None:
            self._batch_dialog = BatchRetouchDialog(
                self,
                adapter_factory=self._build_batch_adapter,
                connection_summary_provider=self._batch_connection_summary,
                runtime_preparer_factory=self._build_batch_runtime_preparer,
                inference_lock=self.local_runtime.inference_lock,
                user_presets=self._presets,
                playbook=self.playbook,
                style_snapshot_provider=lambda: (
                    self.style_memory.scene_snapshot() if self.style_memory.enabled else None
                ),
                initial_export_options=self._last_export_options,
                initial_export_format=self._last_export_format,
                agent_preferences=self._agent_preferences,
                lang=get_language(),
            )
            self._batch_dialog.openReviewRequested.connect(self._open_batch_review_target)
            self._batch_dialog.configure_button.clicked.connect(self._show_coach_selection)
            self._batch_dialog.configure_button.show()
        else:
            self._batch_dialog.set_user_presets(self._presets)
            self._batch_dialog.set_language(get_language())
            self._batch_dialog.refresh_connection_status()
        self._batch_dialog.show()
        self._batch_dialog.raise_()
        self._batch_dialog.activateWindow()

    def closeEvent(self, event) -> None:
        self.local_controller.layer.finish()
        self.spots_controller.layer.finish()
        self.curve.finish()
        if not self._close_approved:
            if self.isVisible() and not self._allow_discard():
                event.ignore()
                return
            self._close_approved = True
        self.coach_response.reader.hide()
        self.coach_response.trial.hide()
        self.coach_selection.hide()
        self.shortcuts_dialog.hide()
        self.photo_info.hide()
        self.preview_details.hide()
        if self._batch_dialog is not None:
            self._batch_dialog.close()
        if self._composition_dialog is not None:
            self._closing = True
            self._composition_dialog.reject()
            if self._composition_dialog._worker is not None:
                event.ignore()
                QTimer.singleShot(100, self.close)
                return
        if self._local_dialog and self._local_dialog.busy:
            self._closing = True
            self._local_dialog.reject()
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        self._stop_detail()
        self._settle_timer.stop()
        self._cancel_obsolete_render(force_all=True)
        self._cancel_auto_coach()
        if self._active and self._active[1].kind in ("coach", "coach_check", "api_prepare", "agent_tool") and self._active[1].cancel is not None:
            self._active[1].cancel.set()
        self._notice_timer.stop()
        for pending in self._protected_jobs:
            if pending.cancel is not None:
                pending.cancel.set()
        self._protected_jobs.clear()
        self._wb_sampling = False
        if self._active is not None or self._network_active is not None:
            self._closing = True
            if self._network_active is not None:
                self._network_active[2].set()
            self._pending = None
            self._pending_backdrop = None
            self._pending_compare = None
            self._cancel_trial_previews()
            self._render_timer.stop()
            self._set_controls(False)
            self.open_button.setEnabled(False)
            self.open_project_button.setEnabled(False)
            self.status.setText("Waiting for the current background operation to finish before closing…")
            event.ignore()
        else:
            self._closing = True
            self._render_timer.stop()
            self._local_ai.stop()
            super().closeEvent(event)


def configure_appearance(app: QApplication) -> None:
    """Compatibility entry point shared with visual QA and installed launchers."""
    from .theme import configure_appearance as apply_theme
    apply_theme(app)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PhotoCoach offline RAW editor")
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--dev", action="store_true",
                        help="Developer mode: expose the local mock coach (also PHOTOCOACH_DEV=1)")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    configure_appearance(app)
    window = MainWindow(dev_mode=True if args.dev else None)
    window.show()
    if args.source:
        opener = window.open_raw if is_supported_raw_suffix(args.source) else window.open_project
        QTimer.singleShot(0, lambda: opener(args.source))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

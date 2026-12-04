"""Lateral chromatic aberration (Red/Cyan & Blue/Yellow) engine, schema 15, Coach, and UI tests."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from photocoach.adjustments import render_edit, render_photo
from photocoach.agent_memory import PlaybookRAG, summarize_parameter_deltas
from photocoach.api_coach import AGENT_INSTRUCTIONS, COACH_INSTRUCTIONS, build_payload, request_context
from photocoach.app import MainWindow, PreviewEngine, display_render_spec
from photocoach.coach import MockCoach, build_request
from photocoach.coach_actions import resolve_actions
from photocoach.coach_view import CONTROL_NAMES, related_control
from photocoach.color_grading import ColorGrading, ColorWheel
from photocoach.composition import Composition, output_size
from photocoach.detail import DetailControls
from photocoach.gradients import LinearGradient, RadialGradient, RenderGeometry
from photocoach.histogram import sampled_histogram
from photocoach.imaging import DecodedPhoto, RawOptions, quantize_srgb
from photocoach.lens import (
    CA_LIMIT,
    CA_MAX_SCALE,
    LensCorrections,
    apply_chromatic_aberration,
    ca_channel_scale,
)
from photocoach.preview import DetailRequest, render_region
from photocoach.project import (
    SCHEMA_VERSION,
    read_project,
    snapshot_project,
    upgrade_project,
    validate_project,
    write_project,
)
from photocoach.safe_io import sha256_file
from photocoach.settings import SettingsStore
from photocoach.spots import SpotRemoval
from photocoach.state import EDIT_PIPELINE_VERSION, EditValues, StateStore


def _make_store(tmp_path: Path, name: str = "fixture.ARW") -> StateStore:
    source = tmp_path / name
    source.write_bytes(b"readonly raw fixture bytes")
    store = StateStore()
    store.activate(source, sha256_file(source), base_rendering="natural_v1")
    return store


def _synthetic_fringe_image(w: int = 360, h: int = 240, *, r_scale: float = 1.003, b_scale: float = 0.9975) -> tuple[np.ndarray, np.ndarray]:
    """Generate a high-contrast radial bar target and an injected lateral-CA version."""
    yy, xx = np.mgrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0

    def _target(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
        # Smoothly anti-aliased high-contrast checkerboard / concentric edges near corners & perimeter.
        dx = (sx + 0.5) - cx
        dy = (sy + 0.5) - cy
        ring = 0.5 + 0.45 * np.tanh(3.2 * np.sin(0.28 * np.hypot(dx, dy)))
        bars = 0.5 + 0.45 * np.tanh(3.2 * np.sin(0.22 * dx)) * np.tanh(3.2 * np.sin(0.22 * dy))
        val = 0.04 + 0.72 * (0.5 * ring + 0.5 * bars)
        return val.astype(np.float32)

    g = _target(xx, yy)
    clean = np.stack([g, g, g], axis=-1).astype(np.float32)
    r = _target(cx + (xx + 0.5 - cx) / r_scale - 0.5, cy + (yy + 0.5 - cy) / r_scale - 0.5)
    b = _target(cx + (xx + 0.5 - cx) / b_scale - 0.5, cy + (yy + 0.5 - cy) / b_scale - 0.5)
    fringed = np.stack([r, g, b], axis=-1).astype(np.float32)
    return clean, fringed


@pytest.mark.parametrize("field", ("ca_red", "ca_blue"))
@pytest.mark.parametrize("bad", (True, False, None, "0", float("nan"), float("inf"), -100.01, 100.01))
def test_ca_parameter_validation_and_immutability(field, bad):
    with pytest.raises(ValueError):
        LensCorrections(**{field: bad})
    lens = LensCorrections(-25, 0.5, 40, -60)
    assert lens.has_ca and lens.active
    assert not LensCorrections().has_ca and not LensCorrections().active
    assert LensCorrections(12, -0.4) == LensCorrections(12.0, -0.4, 0.0, 0.0)
    assert LensCorrections.from_dict(lens.to_dict()) == lens
    assert set(lens.to_dict()) == {"distortion", "vignetting_ev", "ca_red", "ca_blue"}
    with pytest.raises(FrozenInstanceError):
        lens.ca_red = 0.0  # type: ignore[misc]
    for malformed in (
        {"distortion": 0.0, "vignetting_ev": 0.0},
        {"distortion": 0.0, "vignetting_ev": 0.0, "ca_red": 0.0},
        dict(lens.to_dict(), extra=1.0),
    ):
        with pytest.raises(ValueError):
            LensCorrections.from_dict(malformed)


def test_apply_ca_neutral_bypass_channel_isolation_symmetry_and_edge_sizes():
    rng = np.random.default_rng(19)
    linear = rng.uniform(0.05, 0.85, (145, 211, 3)).astype(np.float32)
    linear.setflags(write=False)
    before = linear.copy()
    geo = RenderGeometry.full((211, 145), Composition(), (211, 145))

    # Zero-allocation neutral bypass
    assert apply_chromatic_aberration(linear, geo, 0.0, 0.0) is linear

    # R-only preserves G bit-for-bit and B bit-for-bit; B-only preserves G and R.
    r_only = apply_chromatic_aberration(linear, geo, 75.0, 0.0)
    assert r_only is not linear and r_only.dtype == np.float32
    np.testing.assert_array_equal(r_only[..., 1], linear[..., 1])
    np.testing.assert_array_equal(r_only[..., 2], linear[..., 2])
    assert not np.array_equal(r_only[..., 0], linear[..., 0])

    b_only = apply_chromatic_aberration(linear, geo, 0.0, -75.0)
    np.testing.assert_array_equal(b_only[..., 0], linear[..., 0])
    np.testing.assert_array_equal(b_only[..., 1], linear[..., 1])
    assert not np.array_equal(b_only[..., 2], linear[..., 2])
    np.testing.assert_array_equal(linear, before)

    # Radial symmetry & optical center zero-shift on odd-sized symmetric pattern
    yy, xx = np.mgrid[:65, :81]
    sym = np.stack([
        ((xx - 40) ** 2 + (yy - 32) ** 2) / 3000.0,
        np.full((65, 81), 0.3, dtype=np.float32),
        ((xx - 40) ** 2 + (yy - 32) ** 2) / 2500.0,
    ], axis=-1).astype(np.float32)
    sym_geo = RenderGeometry.full((81, 65), Composition(), (81, 65))
    sym_out = apply_chromatic_aberration(sym, sym_geo, 80.0, -80.0)
    np.testing.assert_allclose(sym_out, sym_out[::-1, ::-1], atol=1e-6)
    assert sym_out[32, 40, 0] == pytest.approx(sym[32, 40, 0], abs=1e-6)
    assert sym_out[32, 40, 2] == pytest.approx(sym[32, 40, 2], abs=1e-6)

    # 1x5 degenerate strip boundary safety
    thin = rng.uniform(0.1, 0.8, (5, 1, 3)).astype(np.float32)
    thin_geo = RenderGeometry.full((1, 5), Composition(), (1, 5))
    thin_out = apply_chromatic_aberration(thin, thin_geo, 100.0, -100.0)
    assert thin_out.shape == (5, 1, 3) and np.isfinite(thin_out).all()

    # Non-contiguous float32/float64 fallback matches C-contiguous float32 fast path bit-for-bit
    contig = rng.uniform(0.05, 0.85, (140, 200, 3)).astype(np.float32)
    padded = np.zeros((142, 202, 3), dtype=np.float32)
    padded[1:-1, 1:-1] = contig
    non_contig_f32 = padded[1:-1, 1:-1]
    non_contig_f64 = np.asfortranarray(contig.astype(np.float64))
    assert not non_contig_f32.flags.c_contiguous and not non_contig_f64.flags.c_contiguous
    g_test = RenderGeometry.full((200, 140), Composition((0.1, 0.1, 0.9, 0.9), angle=3.0), (120, 90), distortion=12.0)
    from photocoach.composition import sample_composition
    patched = sample_composition(contig, g_test.composition, target_size=(120, 90), distortion=12.0)
    fast_out = apply_chromatic_aberration(patched, g_test, 55.0, -45.0, source_linear=contig)
    slow_f32 = apply_chromatic_aberration(patched, g_test, 55.0, -45.0, source_linear=non_contig_f32)
    slow_f64 = apply_chromatic_aberration(patched, g_test, 55.0, -45.0, source_linear=non_contig_f64)
    np.testing.assert_array_equal(fast_out, slow_f32)
    np.testing.assert_array_equal(fast_out, slow_f64)

    # Cropped / distorted regions require explicit source_linear
    crop_geo = RenderGeometry.full((211, 145), Composition((0.1, 0.1, 0.9, 0.9)), (100, 80))
    with pytest.raises(ValueError):
        apply_chromatic_aberration(np.zeros((80, 100, 3), np.float32), crop_geo, 40.0, 0.0)

    # Monotonic scale mapping
    assert ca_channel_scale(-CA_LIMIT) == pytest.approx(1.0 - CA_MAX_SCALE)
    assert ca_channel_scale(0.0) == pytest.approx(1.0)
    assert ca_channel_scale(CA_LIMIT) == pytest.approx(1.0 + CA_MAX_SCALE)


def test_synthetic_corner_defringe_reduces_channel_fringe_error_over_85pct():
    _, fringed = _synthetic_fringe_image(900, 600, r_scale=1.003, b_scale=0.9975)
    # Corner regions (top-left & bottom-right outer 25%) carry peak lateral CA.
    corner_mask = np.zeros((600, 900), dtype=bool)
    corner_mask[:150, :225] = True
    corner_mask[-150:, -225:] = True

    before_srgb = render_photo(fringed, EditValues())
    after_srgb = render_photo(fringed, EditValues(lens_corrections=LensCorrections(ca_red=60.0, ca_blue=-50.0)))

    before_rg = float(np.abs(before_srgb[..., 0] - before_srgb[..., 1])[corner_mask].mean())
    before_bg = float(np.abs(before_srgb[..., 2] - before_srgb[..., 1])[corner_mask].mean())
    after_rg = float(np.abs(after_srgb[..., 0] - after_srgb[..., 1])[corner_mask].mean())
    after_bg = float(np.abs(after_srgb[..., 2] - after_srgb[..., 1])[corner_mask].mean())

    assert before_rg > 0.03 and before_bg > 0.03
    assert after_rg < before_rg * 0.15
    assert after_bg < before_bg * 0.15

    # Verify linear-light channel error reduction as well.
    geo = RenderGeometry.full((900, 600), Composition(), (900, 600))
    after_lin = apply_chromatic_aberration(fringed, geo, 60.0, -50.0)
    lin_before_rg = float(np.abs(fringed[..., 0] - fringed[..., 1])[corner_mask].mean())
    lin_after_rg = float(np.abs(after_lin[..., 0] - after_lin[..., 1])[corner_mask].mean())
    assert lin_after_rg < lin_before_rg * 0.15


@pytest.mark.parametrize("mode", ("ca_only", "lens_geom", "full_combined"))
def test_zero_lsb_strip_and_roi_parity_8bit_and_16bit(mode):
    rng = np.random.default_rng(314)
    linear = rng.uniform(0.03, 0.85, (289, 377, 3)).astype(np.float32)
    linear.setflags(write=False)

    if mode == "ca_only":
        values = EditValues(
            base_rendering="natural_v1",
            lens_corrections=LensCorrections(ca_red=65.0, ca_blue=-55.0),
        )
    elif mode == "lens_geom":
        values = EditValues(
            base_rendering="natural_v1",
            composition=Composition((0.08, 0.11, 0.94, 0.96), angle=6.25),
            lens_corrections=LensCorrections(distortion=-42.0, vignetting_ev=0.45, ca_red=-50.0, ca_blue=70.0),
        )
    else:
        values = EditValues(
            base_rendering="natural_v1",
            exposure_ev=0.3,
            highlights=-0.2,
            shadows=0.25,
            composition=Composition((0.06, 0.09, 0.95, 0.94), angle=-4.5),
            lens_corrections=LensCorrections(distortion=35.0, vignetting_ev=-0.35, ca_red=55.0, ca_blue=-45.0),
            spots=(SpotRemoval("sp1", (0.45, 0.52), (0.62, 0.52), radius=0.04, mode="heal"),),
            local_gradients=(
                RadialGradient(
                    "g1",
                    "Subject",
                    (0.25, 0.25),
                    (0.75, 0.75),
                    exposure_ev=0.35,
                    warmth=0.15,
                    luma_min=0.0,
                    luma_max=0.6,
                    luma_feather=0.12,
                    edge_aware=True,
                ),
            ),
            color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.25, 0.0)),
            detail=DetailControls(sharpening=40.0, masking=15.0, luminance_nr=12.0, chroma_nr=20.0),
        )

    full = render_photo(linear, values)
    size = (full.shape[1], full.shape[0])
    rect = (13, 19, size[0] - 11, size[1] - 9)

    for workers in (1, 4):
        roi_u8 = render_region(linear, values, DetailRequest(0, size, rect), workers=workers)
        np.testing.assert_array_equal(roi_u8, quantize_srgb(full)[rect[1]:rect[3], rect[0]:rect[2]])

    if mode != "full_combined":
        # Direct render_edit ROI without detail halo also matches 16-bit full export to 0 LSB.
        geo = RenderGeometry((377, 289), values.composition, rect, (rect[2] - rect[0], rect[3] - rect[1]), values.lens_corrections.distortion)
        from photocoach.adjustments import required_halo
        if required_halo(values) == 0:
            from photocoach.composition import sample_composition
            patch = sample_composition(linear, values.composition, rect=rect, distortion=values.lens_corrections.distortion)
            roi_f = render_edit(patch, values, geometry=geo, source_linear=linear)
            np.testing.assert_array_equal(
                quantize_srgb(roi_f, bits=16),
                quantize_srgb(full, bits=16)[rect[1]:rect[3], rect[0]:rect[2]],
            )

    # Histogram consistency check
    hist = sampled_histogram(linear, values, source_size=(377, 289))
    assert hist["samples"] > 0


def test_schema15_persistence_and_strict_v14_migration(tmp_path):
    store = _make_store(tmp_path, "ca_source.ARW")
    store.begin_drag("lens_corrections")
    store.set_parameter("lens_corrections", LensCorrections(distortion=-20.0, vignetting_ev=0.25, ca_red=45.0, ca_blue=-35.0))
    store.end_drag()
    snap = store.save_snapshot("CA Corrected")

    doc = snapshot_project(store)
    assert doc["schema_version"] == SCHEMA_VERSION == 15
    assert doc["pipeline_version"] == EDIT_PIPELINE_VERSION == "phase1-sdr-srgb-v15"

    path = tmp_path / "ca_v15.photocoach"
    write_project(path, doc)
    loaded = read_project(path)
    assert loaded.current.values == store.current.values
    assert loaded.snapshots == [snap]
    assert loaded.undo_stack == store.undo_stack
    assert not loaded.load_warnings

    # Schema 15 rejects missing ca_red/ca_blue
    broken_v15 = copy.deepcopy(doc)
    broken_v15["state"]["parameters"]["lens_corrections"].pop("ca_red")
    with pytest.raises(ValueError):
        validate_project(broken_v15)

    # Schema 16 rejected
    future = copy.deepcopy(doc)
    future["schema_version"] = 16
    with pytest.raises(ValueError):
        validate_project(future)

    # Build a rich Schema 14 project (with v14 edge_aware/luma_max mask, spots, snapshots, AND lens_corrections history)
    v14_store = _make_store(tmp_path, "legacy14.ARW")
    v14_store.begin_drag("lens_corrections")
    v14_store.set_parameter("lens_corrections", LensCorrections(distortion=15.0, vignetting_ev=-0.3))
    v14_store.end_drag()
    v14_store.set_parameter("spots", (SpotRemoval("s1", (0.3, 0.4), (0.5, 0.4)),))
    v14_store.set_parameter(
        "local_gradients",
        (RadialGradient("r1", "Sky Guard", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.4, luma_max=0.45, edge_aware=True),),
    )
    v14_store.save_snapshot("V14 Look")

    v14_doc = snapshot_project(v14_store)
    v14_doc["source"]["byte_length"] = v14_store.current.source_path.stat().st_size

    def _strip_v15_ca(node):
        if isinstance(node, dict):
            if set(node) == {"distortion", "vignetting_ev", "ca_red", "ca_blue"}:
                node.pop("ca_red")
                node.pop("ca_blue")
            for child in node.values():
                _strip_v15_ca(child)
        elif isinstance(node, list):
            for child in node:
                _strip_v15_ca(child)

    _strip_v15_ca(v14_doc)
    v14_doc["schema_version"] = 14
    v14_doc["pipeline_version"] = "phase1-sdr-srgb-v14"
    v14_orig = copy.deepcopy(v14_doc)

    upgraded = upgrade_project(v14_doc)
    assert v14_doc == v14_orig
    assert upgraded["schema_version"] == 15
    assert upgraded["pipeline_version"] == "phase1-sdr-srgb-v15"
    undo, redo = validate_project(upgraded)
    assert undo == v14_store.undo_stack and redo == v14_store.redo_stack

    v14_file = tmp_path / "legacy_v14.photocoach"
    v14_file.write_text(json.dumps(v14_doc), encoding="utf-8")
    v14_hash = sha256_file(v14_file)
    restored_v14 = read_project(v14_file)
    assert sha256_file(v14_file) == v14_hash
    assert restored_v14.current.values == v14_store.current.values
    assert restored_v14.snapshots == v14_store.snapshots
    assert "format v15" in restored_v14.load_warnings[0]

    # Reject smuggled ca_red/ca_blue across legacy Schema 8, 10, 13, and 14 (state, snapshot, or event)
    for legacy_ver, pipe_ver in ((8, "phase1-sdr-srgb-v8"), (10, "phase1-sdr-srgb-v10"), (13, "phase1-sdr-srgb-v13"), (14, "phase1-sdr-srgb-v14")):
        legacy_doc = copy.deepcopy(v14_doc)
        legacy_doc["schema_version"] = legacy_ver
        legacy_doc["pipeline_version"] = pipe_ver
        if legacy_ver <= 10:
            legacy_doc.pop("snapshots")
            legacy_doc["state"].pop("compare_snapshot_id")
        if legacy_ver <= 13:
            def _clean_legacy(node):
                if isinstance(node, dict):
                    if legacy_ver <= 12:
                        node.pop("spots", None)
                    if legacy_ver <= 9:
                        node.pop("color_grading", None)
                    if isinstance(node.get("local_gradients"), list):
                        for g in node["local_gradients"]:
                            for k in ("luma_min", "luma_max", "luma_feather", "edge_aware"):
                                g.pop(k, None)
                    for child in node.values():
                        _clean_legacy(child)
                elif isinstance(node, list):
                    for child in node:
                        _clean_legacy(child)
            _clean_legacy(legacy_doc)
        bad_state = copy.deepcopy(legacy_doc)
        bad_state["state"]["parameters"]["lens_corrections"]["ca_red"] = 10.0
        with pytest.raises(ValueError):
            upgrade_project(bad_state)

    bad_v14_snap = copy.deepcopy(v14_doc)
    bad_v14_snap["snapshots"][0]["values"]["lens_corrections"]["ca_blue"] = -5.0
    with pytest.raises(ValueError):
        upgrade_project(bad_v14_snap)

    bad_v14_event = copy.deepcopy(v14_doc)
    lens_evt = next(e for e in bad_v14_event["history"]["events"] if e["parameter"] == "lens_corrections")
    lens_evt["after"]["ca_red"] = 5.0
    with pytest.raises(ValueError):
        upgrade_project(bad_v14_event)


def test_preview_engine_render_small_adjusting_and_detail_with_ca(tmp_path):
    rng = np.random.default_rng(77)
    full_lin = rng.uniform(0.05, 0.85, (240, 360, 3)).astype(np.float32)
    full_lin.setflags(write=False)
    src = tmp_path / "engine_ca.ARW"
    src.write_bytes(b"synthetic raw bytes")
    digest = sha256_file(src)

    def virtual_decode(path, options, *, half_size):
        px = full_lin[::2, ::2].copy() if half_size else full_lin
        px.setflags(write=False)
        return DecodedPhoto(
            px,
            {"sha256": digest, "photo_id": digest, "visible_size": [360, 240],
             "output_size": [px.shape[1], px.shape[0]], "orientation_flip": 0, "half_size": half_size},
            options,
            half_size,
            path,
        )

    with patch("photocoach.imaging.decode_raw", virtual_decode):
        engine = PreviewEngine()
        store = StateStore()
        store.activate(src, digest, base_rendering="natural_v1")
        store.set_parameter("lens_corrections", LensCorrections(ca_red=55.0, ca_blue=-45.0))
        # _render_small (via engine.render on half-size decode)
        small_px, _, _ = engine.render(store.current)
        assert small_px.shape == (120, 180, 3) and small_px.dtype == np.uint8

        # detail + adjusting with crop + distortion + CA
        store.set_parameter("composition", Composition((0.1, 0.1, 0.9, 0.9), angle=3.0))
        store.set_parameter("lens_corrections", LensCorrections(distortion=-20.0, vignetting_ev=0.3, ca_red=55.0, ca_blue=-45.0))
        out_sz = output_size((360, 240), store.current.composition)
        req = DetailRequest(1, out_sz, (0, 0, *out_sz), source_size=(360, 240))
        detail_px, _, _ = engine.detail(store.current, req)
        expected = quantize_srgb(render_photo(full_lin, store.current.values))
        np.testing.assert_array_equal(detail_px, expected)

        adj_px, _, _ = engine.adjusting(store.current, replace(req, step=2, adjusting_edge=180))
        assert adj_px.shape[2] == 3 and adj_px.dtype == np.uint8


def test_coach_actions_routing_memory_and_prompts(tmp_path):
    baseline = EditValues(base_rendering="natural_v1")
    actions = resolve_actions(
        [
            {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 42},
            {"operation": "add", "parameter": "lens_corrections.ca_blue", "value": -35},
        ],
        baseline,
    )
    assert len(actions) == 1
    edited = replace(baseline, **dict(actions[0].changes or ((actions[0].parameter, actions[0].new_value),)))
    assert edited.lens_corrections == LensCorrections(ca_red=42.0, ca_blue=-35.0)

    with pytest.raises(ValueError):
        resolve_actions([{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 150}], baseline)

    # Navigation routing in EN & ZH without colliding with Color Mixer / Color Grading / White Balance / Spots / Local masks
    assert related_control("Adjust CA Red/Cyan at the corners.") == "lens_corrections.ca_red"
    assert related_control("在镜头校正中调整红青色差或 ca_red。") == "lens_corrections.ca_red"
    assert related_control("Adjust CA Blue/Yellow to clean purple fringe.") == "lens_corrections.ca_blue"
    assert related_control("调整蓝黄色差消除边缘紫边。") == "lens_corrections.ca_blue"
    assert related_control("Adjust Red/Cyan fringe at the corners.") == "lens_corrections.ca_red"
    assert related_control("Check lateral chromatic aberration at 100% corners.") == "lens_corrections"
    assert related_control("Correct chromatic aberrations at the corners.") == "lens_corrections"
    assert related_control("Remove purple fringing at 100% corners.") == "lens_corrections"
    assert related_control("检查边缘色差与彩边。") == "lens_corrections"
    assert related_control("Adjust Color Grading for a blue-yellow split tone.") == "color_grading"
    assert related_control("Warm up the blue-yellow balance in White balance.") == "white_balance"
    assert related_control("Shift red-cyan tint in Color Mixer.") in ("color_mixer", "color_mixer.red")
    assert related_control("Adjust Color Mixer Red saturation.") == "color_mixer.red"
    assert related_control("Remove sensor dust using Spot removal.") == "spots"
    assert related_control("Add a warm spotlight on the subject.") == "local_gradients"
    assert CONTROL_NAMES["lens_corrections.ca_red"] == "CA Red/Cyan"
    assert CONTROL_NAMES["lens_corrections.ca_blue"] == "CA Blue/Yellow"

    # Delta summary + MockCoach + PlaybookRAG + Instructions
    deltas = summarize_parameter_deltas(baseline.to_dict(), edited.to_dict())
    assert {d["parameter"] for d in deltas} == {"lens_corrections.ca_red", "lens_corrections.ca_blue"}

    store = _make_store(tmp_path)
    before = store.current
    store.set_parameter("lens_corrections", LensCorrections(ca_red=50.0, ca_blue=-40.0))
    px = np.full((16, 16, 3), 120, dtype=np.uint8)
    req = build_request(store.current, before, store.events, px, px)
    reply = MockCoach().analyze(req)
    assert "CA Red/Cyan +50" in reply.main_change and "CA Blue/Yellow -40" in reply.main_change
    assert "100%" in reply.next_step_or_stop

    assert any(card["id"] == "pb_lens_corrections" for card in PlaybookRAG().search("chromatic aberration 紫边", top_k=3))
    assert "lens_corrections.ca_red" in COACH_INSTRUCTIONS and "lens_corrections.ca_blue" in AGENT_INSTRUCTIONS
    ctx = request_context(req)
    assert ctx["parameters"]["lens_corrections"]["ca_red"] == 50.0
    assert "ca_blue" in json.dumps(build_payload(
        __import__("photocoach.api_coach", fromlist=["ApiConfig"]).ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.5-flash", "gemini"),
        req,
    ))


def test_lens_ca_ui_double_click_baseline_zoom_preservation_and_i18n(tmp_path, monkeypatch):
    from test_progressive_preview import wait

    app = QApplication.instance() or QApplication([])
    w = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    try:
        state = w.store.activate(Path("synthetic.ARW"), "ca-ui")
        w.preview.configure_photo((300, 200))
        w.preview.display(np.zeros((200, 300, 3), np.uint8))
        w.store.mark_preview(state)
        w._set_controls(True)
        metadata = {"visible_size": [300, 200], "photo_id": "ca-ui"}
        monkeypatch.setattr(w.engine, "render", lambda st: (np.full((200, 300, 3), st.revision, np.uint8), 0.001, metadata))
        monkeypatch.setattr(w.engine, "detail", lambda st, req: (np.full((200, 300, 3), st.revision, np.uint8), 0.001, metadata))
        monkeypatch.setattr(w.engine, "adjusting", lambda st, req: (np.full((200, 300, 3), st.revision, np.uint8), 0.001, metadata))
        monkeypatch.setattr(w.preview, "needs_detail", lambda: False)
        monkeypatch.setattr(w.network_pool, "start", lambda *a: pytest.fail("No network allowed"))

        assert set(w.lens_editor.sliders) == {"distortion", "vignetting_ev", "ca_red", "ca_blue"}

        # Preserve zoom/pan & single-Undo drag
        w.preview.actual_size()
        w.preview.pan(12, 8)
        pose = (w.preview.center, w.preview.zoom)

        s_red = w.lens_editor.sliders["ca_red"]
        s_red.sliderPressed.emit()
        for val in (15, 35, 60):
            s_red.setValue(val)
        s_red.sliderReleased.emit()
        wait(app, lambda: w._active is None and not w._pending)
        assert w.store.current.lens_corrections == LensCorrections(ca_red=60.0)
        assert len(w.store.undo_stack) == 1
        assert (w.preview.center, w.preview.zoom) == pose

        # Baseline resets CA & vignetting while keeping distortion aligned; snapshot A/B keeps snapshot CA
        w.change_parameter("lens_corrections", LensCorrections(distortion=-25.0, vignetting_ev=0.5, ca_red=60.0, ca_blue=-50.0), sync=True)
        wait(app, lambda: w._active is None)
        snap = w.store.save_snapshot("CA Snap")
        w.compare.setChecked(True)
        _, base_spec = display_render_spec(w.store.current)
        assert base_spec.lens_corrections == LensCorrections(distortion=-25.0)
        w.compare.setChecked(False)
        w.store.set_compare_snapshot(snap.id)
        _, snap_spec = display_render_spec(w.store.current)
        assert snap_spec.lens_corrections == LensCorrections(distortion=-25.0, vignetting_ev=0.5, ca_red=60.0, ca_blue=-50.0)
        w.store.set_compare_snapshot(None)

        # Real thumb mouse press -> release -> dblclick -> release resets ONLY the targeted slider in 1 Undo step
        w.lens_section.set_expanded(True)
        w.show()
        app.processEvents()
        undo_before = len(w.store.undo_stack)
        # Compute handle center on slider at value=60 in [-100, 100]
        from PySide6.QtWidgets import QStyle, QStyleOptionSlider
        opt = QStyleOptionSlider()
        s_red.initStyleOption(opt)
        handle_rect = s_red.style().subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, s_red)
        pt = QPointF(handle_rect.center())
        for ev_type, btns in (
            (QMouseEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
            (QMouseEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            (QMouseEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
            (QMouseEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            ev = QMouseEvent(ev_type, pt, pt, Qt.MouseButton.LeftButton, btns, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(s_red, ev)
        wait(app, lambda: w._active is None)
        assert w.store.current.lens_corrections == LensCorrections(distortion=-25.0, vignetting_ev=0.5, ca_red=0.0, ca_blue=-50.0)
        assert len(w.store.undo_stack) == undo_before + 1

        # Second double-click on already-zero ca_red creates no extra Undo entry
        for ev_type, btns in (
            (QMouseEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
            (QMouseEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QApplication.sendEvent(s_red, QMouseEvent(ev_type, pt, pt, Qt.MouseButton.LeftButton, btns, Qt.KeyboardModifier.NoModifier))
        app.processEvents()
        assert len(w.store.undo_stack) == undo_before + 1

        # Reset lens_editor preserves zoom when distortion is already 0
        w.change_parameter("lens_corrections", LensCorrections(distortion=0.0, vignetting_ev=0.4, ca_red=30.0, ca_blue=-20.0), sync=True)
        wait(app, lambda: w._active is None)
        w.preview.actual_size()
        w.preview.pan(6, 4)
        pose2 = (w.preview.center, w.preview.zoom)
        w.lens_editor.reset.click()
        wait(app, lambda: w._active is None)
        assert w.store.current.lens_corrections == LensCorrections()
        assert (w.preview.center, w.preview.zoom) == pose2

        # Bilingual ZH/EN labels & _locate_control
        w.set_language("zh")
        app.processEvents()
        assert "红青色差" in w.lens_editor.labels["ca_red"].name.text()
        assert "蓝黄色差" in w.lens_editor.labels["ca_blue"].name.text()
        assert "横向色差" in w.lens_editor.note.text()
        w.set_language("en")
        app.processEvents()
        assert w.lens_editor.labels["ca_red"].name.text() == "CA Red/Cyan"
        assert w.lens_editor.labels["ca_blue"].name.text() == "CA Blue/Yellow"

        w.lens_section.set_expanded(False)
        before_state = w.store.current
        w._locate_control("lens_corrections.ca_blue")
        app.processEvents()
        assert w.lens_section.toggle.isChecked()
        assert w.store.current == before_state
        assert w.api_budget.attempts == 0
    finally:
        for timer in (w._render_timer, w._settle_timer, w._detail_timer):
            timer.stop()
        w._close_approved = True
        w.close()
        wait(app, lambda: w._active is None)
        w.deleteLater()

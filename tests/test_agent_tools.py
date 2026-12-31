"""Tests for Milestone 2 & 3 multimodal inspection tools, color/CFA diagnostics, and strict validation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from photocoach.agent_tools import (
    ToolCall,
    ToolContext,
    analyze_color_zones,
    build_default_tool_registry,
)
from photocoach.app import PreviewEngine
from photocoach.coach import build_request
from photocoach.composition import Composition
from photocoach.detail import DetailControls
from photocoach.imaging import DecodedPhoto, RawOptions
from photocoach.lens import LensCorrections
from photocoach.preview import DetailRequest, render_region
from photocoach.state import StateStore
from photocoach.white_balance import measure_cfa_headroom


def _synthetic_decoded(w=240, h=160):
    rng = np.random.default_rng(42)
    linear = rng.uniform(0.05, 0.35, size=(h, w, 3)).astype(np.float32)
    # Put a crisp vertical step edge in the center
    linear[:, w // 2 :, :] += 0.25
    linear.setflags(write=False)
    meta = {
        "sha256": "synthetic-photo-id",
        "photo_id": "synthetic-photo-id",
        "half_size": False,
        "output_size": (w, h),
        "visible_size": (w, h),
        "orientation_flip": 0,
    }
    return DecodedPhoto(linear, meta, RawOptions(), False, Path("synthetic.ARW"))


def test_inspect_region_100pct_matches_formal_render_region_under_crop_and_detail(monkeypatch):
    decoded = _synthetic_decoded(400, 300)
    store = StateStore()
    store.activate(Path("synthetic.ARW"), "synthetic-photo-id")
    store.set_parameter("composition", Composition((0.1, 0.1, 0.9, 0.9), 4.0))
    store.set_parameter("lens_corrections", LensCorrections(distortion=-12.0, vignetting_ev=-0.2))
    store.set_parameter("detail", DetailControls(sharpening=35.0, masking=10.0))
    state = store.current

    engine = PreviewEngine()
    monkeypatch.setattr(engine.cache, "get", lambda *a, **kw: decoded)
    patch, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=128, apply_current_edits=True)
    assert patch.shape == (128, 128, 3) and not patch.flags.writeable
    l, t, r, b = metrics["rect_px"]
    full = tuple(metrics["full_size"])
    expected = render_region(
        decoded.linear_rgb, state.values,
        DetailRequest(0, full, (l, t, r, b), 1, (400, 300), native_detail=True),
    )
    assert np.array_equal(patch, expected)
    assert metrics["edge_energy_mean"] > 0 and metrics["laplacian_sharpness"] > 0

    # Baseline inspection ignores tone/detail edits
    base_patch, _ = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=128, apply_current_edits=False)
    assert not np.array_equal(patch, base_patch)


def _engine_with_direct_patch(monkeypatch, patch_u8: np.ndarray):
    h, w = patch_u8.shape[:2]
    store = StateStore()
    state = store.activate(Path("synthetic-noise.ARW"), "synthetic-noise-id")
    engine = PreviewEngine()
    monkeypatch.setattr(engine, "_source_size", lambda snap, for_detail=True: (w, h))
    monkeypatch.setattr(engine, "detail", lambda snap, req, include_metadata=False: (patch_u8, {}))
    return engine, state


def test_inspect_region_100pct_flat_noise_ignores_global_contrast_and_gradients(monkeypatch):
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def to_rgb_u8(plane: np.ndarray) -> np.ndarray:
        u8 = np.clip(np.round(plane * 255.0), 0, 255).astype(np.uint8)
        return np.repeat(u8[..., None], 3, axis=2)

    constant = to_rgb_u8(np.full((h, w), 128.0 / 255.0, dtype=np.float32))
    two_tone = to_rgb_u8(np.where(xx < w // 2, 0.2, 0.8).astype(np.float32))
    grad_x = to_rgb_u8(np.broadcast_to(np.linspace(0.05, 0.95, w, dtype=np.float32)[None, :], (h, w)))
    diag_step = to_rgb_u8(np.where(xx + yy < (w + h) // 2, 0.2, 0.8).astype(np.float32))
    rn = np.hypot((xx - w / 2.0) / (w / 2.0), (yy - h / 2.0) / (h / 2.0))
    vignette = to_rgb_u8(np.clip(0.85 - 0.35 * (rn ** 2), 0.05, 0.95))

    for name, img, tol in (
        ("constant", constant, 0.0),
        ("two_tone", two_tone, 0.0),
        ("linear_gradient", grad_x, 0.0),
        ("diagonal_step", diag_step, 0.0),
        ("vignette", vignette, 0.003),
    ):
        engine, state = _engine_with_direct_patch(monkeypatch, img)
        patch, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=256)
        assert np.array_equal(patch, img)
        assert metrics["flat_patch_noise_std"] <= tol, (name, metrics["flat_patch_noise_std"])
        if name in ("two_tone", "diagonal_step"):
            assert metrics["laplacian_sharpness"] > 0.0


@pytest.mark.parametrize("sigma", [0.005, 0.01, 0.02, 0.04])
def test_inspect_region_100pct_flat_noise_unbiased_on_gaussian_noise(monkeypatch, sigma):
    rng = np.random.default_rng(12345 + int(round(sigma * 10000)))
    h, w = 256, 256
    plane = np.clip(0.5 + rng.normal(0.0, sigma, size=(h, w)).astype(np.float32), 0.0, 1.0)
    u8 = np.clip(np.round(plane * 255.0), 0, 255).astype(np.uint8)
    img = np.repeat(u8[..., None], 3, axis=2)
    actual_std = float((u8.astype(np.float32) / 255.0).std())

    engine, state = _engine_with_direct_patch(monkeypatch, img)
    _, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=256)
    rel_err = abs(metrics["flat_patch_noise_std"] - actual_std) / actual_std
    assert rel_err <= 0.12, (sigma, actual_std, metrics["flat_patch_noise_std"], rel_err)


def test_inspect_region_100pct_flat_noise_noisy_regions_and_tool_registry(monkeypatch):
    rng = np.random.default_rng(99)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    two_tone = np.where(xx < w // 2, 0.2, 0.8).astype(np.float32)
    grad_x = np.broadcast_to(np.linspace(0.05, 0.95, w, dtype=np.float32)[None, :], (h, w)).copy()
    tex_rows = int(round(h * 0.85))
    mixed = np.full((h, w), 0.5, dtype=np.float32)
    mixed[:tex_rows, :] = 0.25 + 0.5 * (((xx[:tex_rows].astype(np.int32) // 4) + (yy[:tex_rows].astype(np.int32) // 4)) % 2)

    reg = build_default_tool_registry()
    for name, base, sigma, tol in (
        ("noisy_two_tone", two_tone, 0.02, 0.004),
        ("noisy_gradient", grad_x, 0.02, 0.004),
        ("mixed_85pct_4px_checker", mixed, 0.01, 0.005),
    ):
        u8 = np.clip(np.round((base + rng.normal(0.0, sigma, size=(h, w)).astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)
        img = np.repeat(u8[..., None], 3, axis=2)
        engine, state = _engine_with_direct_patch(monkeypatch, img)
        patch, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=256)
        assert abs(metrics["flat_patch_noise_std"] - sigma) <= tol, (name, sigma, metrics["flat_patch_noise_std"])
        req = build_request(state, state, [], patch, patch, source_size=(w, h))
        ctx = ToolContext(
            request=req, state=state,
            render_crop_100pct=lambda x, y, s, apply_current_edits=True, _e=engine, _st=state: _e.inspect_region_100pct(
                _st, x, y, s, apply_current_edits=apply_current_edits
            ),
        )
        tres = reg.execute(ToolCall(f"n-{name}", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 256}), ctx)
        assert tres.ok and tres.payload["flat_patch_noise_std"] == metrics["flat_patch_noise_std"]


def test_inspect_region_100pct_flat_noise_rejects_nyquist_and_heavy_texture(monkeypatch):
    rng = np.random.default_rng(2026)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    tex_rows = int(round(h * 0.85))

    chk1 = np.full((h, w), 0.5, dtype=np.float32)
    chk1[:tex_rows, :] = 0.25 + 0.5 * ((xx[:tex_rows] + yy[:tex_rows]) % 2).astype(np.float32)
    chk1_u8 = np.repeat(np.clip(np.round(chk1 * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    eng, st = _engine_with_direct_patch(monkeypatch, chk1_u8)
    _, m_clean = eng.inspect_region_100pct(st, 0.5, 0.5, size_px=256)
    assert m_clean["flat_patch_noise_std"] == 0.0

    chk1_noisy = np.clip(chk1 + rng.normal(0.0, 0.01, size=(h, w)).astype(np.float32), 0.0, 1.0)
    chk1_n_u8 = np.repeat(np.clip(np.round(chk1_noisy * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    eng, st = _engine_with_direct_patch(monkeypatch, chk1_n_u8)
    _, m_noisy = eng.inspect_region_100pct(st, 0.5, 0.5, size_px=256)
    assert abs(m_noisy["flat_patch_noise_std"] - 0.01) <= 0.003, m_noisy["flat_patch_noise_std"]

    heavy = np.full((h, w), 0.5, dtype=np.float32)
    heavy[:tex_rows, :] = 0.5 + rng.normal(0.0, 0.15, size=(tex_rows, w)).astype(np.float32)
    heavy += rng.normal(0.0, 0.01, size=(h, w)).astype(np.float32)
    heavy_u8 = np.repeat(np.clip(np.round(heavy * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    eng, st = _engine_with_direct_patch(monkeypatch, heavy_u8)
    _, m_heavy = eng.inspect_region_100pct(st, 0.5, 0.5, size_px=256)
    assert abs(m_heavy["flat_patch_noise_std"] - 0.01) <= 0.003, m_heavy["flat_patch_noise_std"]


def test_inspect_region_100pct_flat_noise_tracks_luminance_nr_on_noisy_two_tone(monkeypatch):
    rng = np.random.default_rng(314)
    h, w = 256, 256
    xx = np.broadcast_to(np.arange(w)[None, :], (h, w))
    base_lin = np.where(xx < w // 2, 0.08, 0.45).astype(np.float32)
    noisy_lin = np.clip(base_lin + rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32), 0.0, 1.0)
    lin_rgb = np.repeat(noisy_lin[..., None], 3, axis=2)
    lin_rgb.setflags(write=False)
    meta = {
        "sha256": "syn-nr-two-tone",
        "photo_id": "syn-nr-two-tone",
        "half_size": False,
        "output_size": (w, h),
        "visible_size": (w, h),
        "orientation_flip": 0,
    }
    decoded = DecodedPhoto(lin_rgb, meta, RawOptions(), False, Path("syn-nr.ARW"))
    store = StateStore()
    state0 = store.activate(Path("syn-nr.ARW"), "syn-nr-two-tone")
    engine = PreviewEngine()
    monkeypatch.setattr(engine.cache, "get", lambda *a, **kw: decoded)

    _, m0 = engine.inspect_region_100pct(state0.with_values(state0.values.__class__(detail=DetailControls(luminance_nr=0.0))), 0.5, 0.5, size_px=256)
    _, m80 = engine.inspect_region_100pct(state0.with_values(state0.values.__class__(detail=DetailControls(luminance_nr=80.0))), 0.5, 0.5, size_px=256)
    assert m0["flat_patch_noise_std"] > 0.005
    assert m80["flat_patch_noise_std"] < m0["flat_patch_noise_std"] * 0.6, (m0["flat_patch_noise_std"], m80["flat_patch_noise_std"])


@pytest.mark.parametrize("shape", [(2, 2), (1, 5), (5, 1), (3, 3), (8, 8), (8, 12)])
def test_inspect_region_100pct_flat_noise_handles_tiny_patches(monkeypatch, shape):
    import math
    rng = np.random.default_rng(7)
    h, w = shape
    u8 = np.clip(np.round(rng.normal(0.5, 0.02, size=(h, w)) * 255.0), 0, 255).astype(np.uint8)
    img = np.repeat(u8[..., None], 3, axis=2)
    engine, state = _engine_with_direct_patch(monkeypatch, img)
    _, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=128)
    val = metrics["flat_patch_noise_std"]
    assert math.isfinite(val) and val >= 0.0
    if h < 3 or w < 3:
        assert val == 0.0 and metrics["laplacian_sharpness"] == 0.0


def test_measure_cfa_headroom_computes_ev_and_clipping_accurately():
    # Bayer RGGB pattern (40x40), black=512, white=16383
    colors = np.zeros((40, 40), dtype=np.uint8)
    colors[0::2, 0::2] = 0
    colors[0::2, 1::2] = 1
    colors[1::2, 0::2] = 3
    colors[1::2, 1::2] = 2
    black = [512.0, 512.0, 512.0, 512.0]
    white = 16383.0
    # Half-scale linear signal (norm = 0.25 -> ~2.0 EV headroom)
    val = int(512 + 0.25 * (white - 512))
    whole = np.full((40, 40), val, dtype=np.uint16)
    local = np.full((16, 16), val, dtype=np.uint16)
    stats = measure_cfa_headroom(whole, colors, local, colors[:16, :16], black, white)
    assert stats["whole_sensor_clipped_fraction"] == 0.0
    assert stats["whole_channels"]["g"]["headroom_ev"] == pytest.approx(2.0, abs=0.05)
    assert stats["is_reliable_neutral_candidate"] is True

    # Clipped sensor region rejects neutral candidate and reports ~0 EV headroom
    clipped = np.full((16, 16), 16300, dtype=np.uint16)
    stats2 = measure_cfa_headroom(clipped, colors[:16, :16], clipped, colors[:16, :16], black, white)
    assert stats2["patch_sensor_clipped_fraction"] == 1.0
    assert stats2["patch_channels"]["r"]["headroom_ev"] == 0.0
    assert stats2["is_reliable_neutral_candidate"] is False


@pytest.mark.parametrize("shift", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_inspect_raw_headroom_samples_all_bayer_sites(tmp_path, monkeypatch, shift):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import rawpy

    source = tmp_path / "sensor.NEF"
    source.write_bytes(b"synthetic sensor")
    state = StateStore().activate(source, hashlib.sha256(source.read_bytes()).hexdigest())
    pattern = np.roll(np.array([[0, 1], [3, 2]], dtype=np.uint8), shift, axis=(0, 1))
    colors = np.tile(pattern, (17, 21))[:33, :41]  # Incomplete cells at the bottom and right.
    # After black subtraction, R, G1, B and G2 are at 1/4, 1/2, 1/8 and full scale.
    raw = SimpleNamespace(
        raw_pattern=pattern, raw_colors_visible=colors,
        raw_image_visible=np.array([256, 520, 156, 1024], dtype=np.uint16)[colors],
        black_level_per_channel=[0, 16, 32, 48], white_level=1024,
        color_desc=b"RGBG", num_colors=3, camera_whitebalance=[1, 1, 1, 1],
        sizes=SimpleNamespace(flip=0),
    )
    monkeypatch.setattr(rawpy, "imread", lambda stream: nullcontext(raw))

    stats = PreviewEngine().inspect_raw_headroom(state, patch_px=16)
    channels = stats["whole_channels"]
    assert {c: channels[c]["mean"] for c in "rgb"} == {"r": 0.25, "g": 0.75, "b": 0.125}
    assert channels["b"]["headroom_ev"] == 3.0
    assert channels["g"]["clipped_fraction"] == 0.5
    assert stats["whole_sensor_clipped_fraction"] == 0.25
    assert stats["patch_sensor_clipped_fraction"] == round(float((colors[8:25, 12:29] == 3).mean()), 5)


def test_analyze_color_zones_and_registry_validation():
    neutral = np.full((30, 30, 3), 128, dtype=np.uint8)
    res_gray = analyze_color_zones(neutral, "whole")
    assert res_gray["neutral_fraction"] == 1.0
    assert abs(res_gray["lab_mean"]["a"]) < 0.5 and abs(res_gray["lab_mean"]["b"]) < 0.5

    sky = np.full((30, 30, 3), [70, 140, 230], dtype=np.uint8)
    res_sky = analyze_color_zones(sky, "center")
    assert res_sky["cool_blue_hue_fraction"] == 1.0
    assert res_sky["hue_bands"]["blue"]["fraction"] > 0.8

    store = StateStore()
    state = store.activate(Path("s.ARW"), "s-id")
    req = build_request(state, state, [], sky, sky)
    ctx = ToolContext(request=req, state=state)
    reg = build_default_tool_registry()

    # Rejects NaN, bool-as-number, unknown keys, out-of-range coordinates
    for bad_args in (
        {"x_norm": float("nan"), "y_norm": 0.5},
        {"x_norm": True, "y_norm": 0.5},
        {"x_norm": 1.2, "y_norm": 0.5},
        {"x_norm": 0.5, "y_norm": 0.5, "extra": 1},
    ):
        out = reg.execute(ToolCall("c1", "inspect_region_100pct", bad_args), ctx)
        assert not out.ok and out.error == "invalid_arguments"

    out_color = reg.execute(ToolCall("c2", "analyze_color_zones", {"region": "top_center"}), ctx)
    assert out_color.ok and out_color.payload["cool_blue_hue_fraction"] == 1.0


@pytest.mark.real_raw
def test_real_raw_active_inspection_is_strictly_readonly():
    raw_path = Path(r"sample.ARW")
    if not raw_path.is_file():
        pytest.skip("Real Sony A7C II sample not present.")
    try:
        before_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    except PermissionError:
        pytest.skip("Real Sony A7C II sample not readable under current permissions.")
    engine = PreviewEngine()
    photo, _ = engine.photo(raw_path, RawOptions())
    store = StateStore()
    state = store.activate(raw_path, photo.metadata["sha256"])
    crop, metrics = engine.inspect_region_100pct(state, 0.5, 0.5, size_px=256)
    headroom = engine.inspect_raw_headroom(state, 0.5, 0.5, patch_px=64)
    assert crop.shape == (256, 256, 3) and metrics["rect_px"][2] - metrics["rect_px"][0] == 256
    assert "whole_sensor_clipped_fraction" in headroom and "patch_channels" in headroom
    after_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert before_sha == after_sha


def test_lighting_target_uses_selected_box_and_separates_explicit_subjects():
    from dataclasses import replace
    from photocoach.agent_runtime import agent_request_context

    scene = np.full((180, 270, 3), 165, dtype=np.uint8)
    scene[72:143, 112:159] = 30
    state = StateStore().activate(Path("light.NEF"), "scene")
    box = (.07, .26, .22, .79)
    req = build_request(state, state, [], scene, scene, question="Spotlight the subject", roi=box)
    ctx = ToolContext(request=req, state=state)
    reg = build_default_tool_registry()
    def light(context, **kw):
        return reg.execute(ToolCall("l", "build_lighting_rig", dict(recipe="spotlight", **kw)), context)
    det = reg.execute(ToolCall("d", "detect_scene_lighting_anchors", {}), ctx)
    assert det.ok and det.payload["subject_candidates"]
    rig = light(ctx)
    assert rig.ok and rig.payload["subject_box"] == list(box)
    assert rig.payload["target_source"] == "selected_region" and rig.payload["subject_id"] is None
    assert det.payload["recommended_recipes"]["spotlight"] == rig.payload["actions"]
    assert det.payload["selected_subject_id"] is None
    initial = agent_request_context(req)["precomputed_lighting_anchors"]
    assert initial["selected_subject_id"] is None and initial["target_box"] == list(box)
    first = det.payload["subject_candidates"][0]["bbox"]
    on_subject = replace(ctx, request=replace(req, roi=tuple(first)))
    matched = reg.execute(ToolCall("d", "detect_scene_lighting_anchors", {}), on_subject)
    assert matched.payload["selected_subject_id"] == 1
    assert light(on_subject).payload["subject_box"] == first
    assert light(ctx, subject_id=1).payload["subject_box"] == first
    explicit = [.4, .4, .6, .7]
    assert light(ctx, target_box=explicit).payload["subject_box"] == explicit
    bare = replace(ctx, request=replace(req, roi=None))
    assert light(bare).payload["subject_box"] == first
    flat = replace(ctx, request=replace(req, current_preview=np.full_like(scene, 100)))
    assert light(flat, subject_id=1).error == "invalid_subject"
    assert light(flat).payload["subject_box"] == list(box)


def test_detect_lighting_som_overlay_build_rig_and_trial_comparison():
    from photocoach.adjustments import render_edit
    from photocoach.coach_actions import analyze_scene_lighting, resolve_actions
    from photocoach.imaging import quantize_srgb

    # Synthetic beach photo: warm bright sand (135) with dark foreground sea-lion ellipse (48) at center
    h, w = 180, 270
    scene = np.full((h, w, 3), 135, dtype=np.uint8)
    scene[:36, :] = [110, 92, 74]  # dark bluff top
    yy, xx = np.ogrid[:h, :w]
    seal_mask = ((xx - 135) / 36.0) ** 2 + ((yy - 104) / 16.0) ** 2 <= 1.0
    scene[seal_mask] = [52, 48, 44]

    anchors = analyze_scene_lighting(scene, question="Add an overhead spotlight on the sea lion")
    cands = anchors.get("subject_candidates", [])
    assert len(cands) >= 1
    assert cands[0]["is_dark_subject"] is True
    assert 0.35 <= cands[0]["center"][0] <= 0.65 and 0.42 <= cands[0]["center"][1] <= 0.72
    assert cands[0]["crest"][1] < cands[0]["center"][1]
    assert "spotlight" in anchors.get("recommended_recipes", {})

    store = StateStore()
    state = store.activate(Path("synthetic-beach.ARW"), "beach-id")
    req = build_request(state, state, [], scene, scene, question="Spotlight the center sea lion", source_size=(w, h))
    reg = build_default_tool_registry()

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((h, w, 3), 0.14, dtype=np.float32), values,
                                         geometry=None if not values.local_gradients else __import__(
                                             "photocoach.gradients", fromlist=["RenderGeometry"]
                                         ).RenderGeometry.full((w, h), values.composition, (w, h))))

    ctx = ToolContext(request=req, state=state, render_trial=render_trial)
    det = reg.execute(ToolCall("c1", "detect_scene_lighting_anchors", {}), ctx)
    assert det.ok and len(det.images) == 1
    assert det.images[0].pixels.shape[:2] == (h, w)

    rig = reg.execute(ToolCall("c2", "build_lighting_rig", {
        "recipe": "spotlight",
        "subject_id": 1,
        "light_direction": "overhead",
        "strength": "moderate",
    }), ctx)
    assert rig.ok and 2 <= len(rig.payload["actions"]) <= 3
    # Generated actions resolve cleanly through resolve_actions
    resolved = resolve_actions(rig.payload["actions"], state.values, (w, h))
    assert len(resolved) == 1

    # Proposing the generated rig produces a bounded Before/Trial comparison image
    trial_res = reg.execute(ToolCall("c3", "propose_and_preview_trial", {
        "actions": rig.payload["actions"],
        "workflow": {
            "version": 1,
            "decision": "recommend",
            "objective": "Overhead 3D spotlight on center dark subject.",
            "findings": [{
                "region": "center",
                "observation": "Dark subject blends into surrounding midtone sand.",
                "interpretation": "Overhead key beam + crest highlight lifts subject relief.",
                "category": "preference",
                "confidence": "high",
            }],
            "checks": rig.payload["suggested_workflow_checks"],
            "uncertainty": "Subject spotlight balance depends on visual preference.",
        },
    }), ctx)
    assert trial_res.ok and trial_res.payload["can_apply"] is True
    assert not trial_res.payload["reflexion"]["needs_repair"]
    assert len(trial_res.images) == 1 and max(trial_res.images[0].pixels.shape[:2]) <= 768


def test_build_lighting_rig_isolates_sky_backed_silhouette():
    from photocoach.coach_actions import analyze_scene_lighting, resolve_actions

    h, w = 180, 270
    scene = np.empty((h, w, 3), dtype=np.uint8)
    scene[:, :] = [64, 80, 104]  # twilight sky backdrop
    scene[55:145, 95:175] = [18, 16, 14]  # dark silhouette subject
    anchors = analyze_scene_lighting(scene, question="Relight the central silhouette")
    cands = anchors.get("subject_candidates", [])
    assert cands and cands[0]["sky_backed_silhouette"] is True

    store = StateStore()
    state = store.activate(Path("dusk.ARW"), "dusk-id")
    req = build_request(state, state, [], scene, scene, question="Relight subject", source_size=(w, h))
    reg = build_default_tool_registry()
    ctx = ToolContext(request=req, state=state, render_trial=lambda _: scene)
    rig = reg.execute(ToolCall("c1", "build_lighting_rig", {"recipe": "spotlight", "subject_id": 1}), ctx)
    assert rig.ok and rig.payload["sky_backed_silhouette"] is True
    assert len(rig.payload["actions"]) == 2  # No stacked 3rd positive crest orb
    key = rig.payload["actions"][0]
    assert key["edge_aware"] is True
    assert 0.16 <= key["luma_max"] <= 0.42
    assert key["warmth"] <= 0.12
    assert resolve_actions(rig.payload["actions"], state.values, (w, h))


def test_selected_region_bimodal_spotlight_lifts_dark_subject_without_halo_or_falloff_leak():
    """Tall/narrow selected ROI wrapping a dark subject + face midtones against bright sky lifts subject cleanly with zero halo bleed."""
    from dataclasses import replace
    from photocoach.adjustments import render_edit
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_grounding import _display_luminance, _roi_pixel_bounds
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb

    def _make_bimodal_scene(h: int, w: int, subj_box: tuple[float, float, float, float]):
        # Linear RGB sky backdrop (~0.74 sRGB) + dark foreground body (~0.06 sRGB) + face-sized midtone (~0.32 sRGB)
        lin = np.full((h, w, 3), np.array([0.45, 0.56, 0.72], dtype=np.float32), dtype=np.float32)
        y_lo = int(round(h * 0.70))
        lin[y_lo:, :] = np.array([0.08, 0.10, 0.11], dtype=np.float32)
        x0, y0, x1, y1 = _roi_pixel_bounds((h, w, 3), subj_box)
        sw, sh = x1 - x0, y1 - y0
        # Narrow torso/shoulders silhouette occupying ~60% of the rectangular ROI (sky visible in upper corners)
        tx0, tx1 = x0 + int(round(0.18 * sw)), x0 + int(round(0.82 * sw))
        ty0 = y0 + int(round(0.28 * sh))
        lin[ty0:y1, tx0:tx1] = np.array([0.0045, 0.0045, 0.005], dtype=np.float32)
        # Head silhouette + small face midtone patch
        hx0, hx1 = x0 + int(round(0.28 * sw)), x0 + int(round(0.72 * sw))
        hy0, hy1 = y0 + int(round(0.06 * sh)), ty0
        lin[hy0:hy1, hx0:hx1] = np.array([0.004, 0.004, 0.0045], dtype=np.float32)
        fx0, fx1 = x0 + int(round(0.35 * sw)), x0 + int(round(0.65 * sw))
        fy0, fy1 = y0 + int(round(0.12 * sh)), y0 + int(round(0.25 * sh))
        lin[fy0:fy1, fx0:fx1] = np.array([0.095, 0.072, 0.058], dtype=np.float32)
        # Extra unrelated bright contrast block for non-target control
        return lin, (tx0, ty0, tx1, y1), (fx0, fy0, fx1, fy1)

    reg = build_default_tool_registry()
    for label, (h, w), roi in (
        ("tall_left", (240, 320), (0.14, 0.24, 0.31, 0.78)),
        ("tall_right_larger", (200, 300), (0.58, 0.20, 0.79, 0.80)),
    ):
        lin, torso_px, face_px = _make_bimodal_scene(h, w, roi)
        state = StateStore().activate(Path(f"{label}.NEF"), f"bimodal-{label}")
        _render = lambda vals, _lin=lin, _sz=(w, h): quantize_srgb(
            render_edit(
                _lin,
                vals,
                geometry=RenderGeometry.full(_sz, vals.composition, _sz, vals.lens_corrections.distortion),
            )
        )
        before_u8 = _render(state.values)
        req = build_request(state, state, [], before_u8, before_u8, source_size=(w, h), roi=roi,
                            question="Spotlight the selected subject")
        ctx = ToolContext(request=req, state=state, render_trial=_render)
        det = reg.execute(ToolCall("d", "detect_scene_lighting_anchors", {}), ctx)
        rig = reg.execute(ToolCall("r", "build_lighting_rig", {"recipe": "spotlight"}), ctx)
        assert det.ok and rig.ok
        assert rig.payload["target_source"] == "selected_region"
        assert rig.payload["subject_box"] == list(roi)
        assert rig.payload["sky_backed_silhouette"] is True
        assert det.payload["recommended_recipes"]["spotlight"] == rig.payload["actions"]
        assert len(rig.payload["actions"]) == 1
        key = rig.payload["actions"][0]
        assert key["edge_aware"] is True and 0.16 <= key["luma_max"] <= 0.42

        wf = {
            "version": 1,
            "decision": "recommend",
            "objective": "Lift dark foreground subject without sky halo.",
            "findings": [{
                "region": "whole",
                "observation": "Subject sits darker than bright sky.",
                "interpretation": "Luminance-isolated key light lifts subject.",
                "category": "technical",
                "confidence": "medium",
            }],
            "checks": list(rig.payload["suggested_workflow_checks"]),
            "uncertainty": "Review visually.",
        }
        trial = reg.execute(ToolCall("t", "propose_and_preview_trial",
                                     {"actions": rig.payload["actions"], "workflow": wf}), ctx)
        assert trial.ok and trial.payload["can_apply"] is True
        assert trial.payload["score"]["halo_penalty"] == 0.0
        assert not (trial.payload.get("metrics_delta") or {}).get("warnings")
        after_u8 = ctx.last_trial[2].trial_preview
        lb0, lb1 = _display_luminance(before_u8), _display_luminance(after_u8)
        rx0, ry0, rx1, ry1 = _roi_pixel_bounds(before_u8.shape, roi)
        roi_d = float((lb1[ry0:ry1, rx0:rx1] - lb0[ry0:ry1, rx0:rx1]).mean())
        tx0, ty0, tx1, ty1 = torso_px
        fg_d = float((lb1[ty0:ty1, tx0:tx1] - lb0[ty0:ty1, tx0:tx1]).mean())
        fx0, fy0, fx1, fy1 = face_px
        face_d = float((lb1[fy0:fy1, fx0:fx1] - lb0[fy0:fy1, fx0:fx1]).mean())
        sky_mask = lb0[ry0:ry1, rx0:rx1] > 0.20
        assert int(sky_mask.sum()) >= 20
        bg_d = float((lb1[ry0:ry1, rx0:rx1][sky_mask] - lb0[ry0:ry1, rx0:rx1][sky_mask]).mean())
        assert roi_d > 0.0005, (label, roi_d)
        assert fg_d > 0.0005, (label, fg_d)
        assert face_d > 0.0005, (label, face_d)
        assert abs(bg_d) <= 0.01, (label, bg_d)
        assert resolve_actions(rig.payload["actions"], state.values, (w, h))

    # Non-target uniform bright ROI keeps default 2-mask spotlight behavior (no bimodal false positive)
    bright_lin = np.full((180, 270, 3), 0.35, dtype=np.float32)
    bright_u8 = quantize_srgb(bright_lin)
    bright_st = StateStore().activate(Path("bright.NEF"), "bright-id")
    bright_req = build_request(bright_st, bright_st, [], bright_u8, bright_u8, source_size=(270, 180),
                               roi=(0.30, 0.25, 0.70, 0.75), question="Spotlight center")
    bright_rig = reg.execute(ToolCall("b", "build_lighting_rig", {"recipe": "spotlight"}),
                             ToolContext(request=bright_req, state=bright_st))
    assert bright_rig.ok and len(bright_rig.payload["actions"]) == 2
    assert bright_rig.payload["sky_backed_silhouette"] is False

    # Non-spotlight recipes, explicit overrides, and unselected auto must keep exact original shared stats
    lin0, _, _ = _make_bimodal_scene(240, 320, (0.14, 0.24, 0.31, 0.78))
    st0 = StateStore().activate(Path("explicit.NEF"), "exp-id")
    u80 = quantize_srgb(render_edit(lin0, st0.values, geometry=RenderGeometry.full((320, 240), st0.values.composition, (320, 240), st0.values.lens_corrections.distortion)))
    req0 = build_request(st0, st0, [], u80, u80, source_size=(320, 240), roi=(0.14, 0.24, 0.31, 0.78),
                         question="Spotlight")
    ctx0 = ToolContext(request=req0, state=st0)
    det0 = reg.execute(ToolCall("d0", "detect_scene_lighting_anchors", {}), ctx0)
    assert det0.payload["lighting_target"]["sky_backed_silhouette"] is False
    assert det0.payload["lighting_target"]["subject_luma_p85"] > 0.35
    assert "spotlight_override" in det0.payload["lighting_target"]
    for non_sp in ("sunbeam", "rim_backlight", "mountain_beam"):
        r_non = reg.execute(ToolCall(f"ns_{non_sp}", "build_lighting_rig", {"recipe": non_sp}), ctx0)
        assert r_non.ok and r_non.payload["sky_backed_silhouette"] is False
        assert r_non.payload["actions"][0]["luma_max"] == 1.0
        assert r_non.payload["actions"][0]["luma_feather"] == 0.15
        assert r_non.payload["actions"][0]["warmth"] == 0.24
        if non_sp == "sunbeam":
            assert det0.payload["recommended_recipes"]["sunbeam"] == r_non.payload["actions"]
    r_win = reg.execute(ToolCall("ns_win", "build_lighting_rig", {"recipe": "window_light"}), ctx0)
    assert r_win.ok and len(r_win.payload["actions"]) == 2
    assert r_win.payload["actions"][0]["luma_max"] == 1.0
    assert len(reg.execute(ToolCall("e", "build_lighting_rig", {"recipe": "spotlight", "target_box": [0.4, 0.3, 0.7, 0.8]}), ctx0).payload["actions"]) == 2
    bare0 = replace(ctx0, request=replace(req0, roi=None))
    assert len(reg.execute(ToolCall("u", "build_lighting_rig", {"recipe": "spotlight"}), bare0).payload["actions"]) == 2


def test_render_trial_values_and_inspect_region_100pct_budget_and_isolation(monkeypatch):
    from concurrent.futures import CancelledError
    import threading
    from photocoach.state import EditValues

    decoded = _synthetic_decoded(2400, 1600)
    store = StateStore()
    store.activate(Path("C:/private/iso.ARW"), "synthetic-photo-id")
    snap = store.save_snapshot("Saved Look")
    store.set_compare_snapshot(snap.id)
    state_snap = store.current
    store.set_compare(True)
    state = store.current
    before_undo = tuple(store.undo_stack)
    before_values = state.values

    engine = PreviewEngine()
    monkeypatch.setattr(engine.cache, "get", lambda *a, **kw: decoded)

    trial_px = engine.render_trial_values(state, EditValues(exposure_ev=0.6), source_size=(2400, 1600))
    assert max(trial_px.shape[:2]) <= 768
    snap_px = engine.render_trial_values(state_snap, EditValues(exposure_ev=0.6), source_size=(2400, 1600))
    assert np.array_equal(trial_px, snap_px)
    assert store.current is state and store.current.values == before_values and tuple(store.undo_stack) == before_undo
    base_px = engine.render_trial_values(state, EditValues(), source_size=(2400, 1600))
    assert not np.array_equal(trial_px, base_px)

    # Boolean / non-finite / out-of-range / non-integer / cancellation guards on inspect_region_100pct
    for bad_x, bad_y, bad_size in (
        (True, 0.5, 128),
        (0.5, False, 128),
        (0.5, 0.5, True),
        (0.5, 0.5, np.bool_(True)),
        (0.5, 0.5, float("nan")),
        (0.5, 0.5, float("inf")),
        (0.5, 0.5, None),
        (0.5, 0.5, "256"),
        (0.5, 0.5, 128.5),
        (float("nan"), 0.5, 128),
        (0.5, float("inf"), 128),
        (-0.1, 0.5, 128),
        (0.5, 1.1, 128),
    ):
        with pytest.raises(ValueError):
            engine.inspect_region_100pct(state, bad_x, bad_y, size_px=bad_size)  # type: ignore[arg-type]

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        engine.inspect_region_100pct(state, 0.5, 0.5, size_px=128, cancel=cancel)
    with pytest.raises(CancelledError):
        engine.render_trial_values(state, EditValues(exposure_ev=0.3), cancel=cancel)

    # ToolContext trial_count & inspected_crops caps, plus center vs corner thresholds
    req = build_request(state, state, [], trial_px, trial_px, question="Check sharpening and CA.", source_size=(2400, 1600))
    render_calls = {"n": 0}

    def counted_trial(values):
        render_calls["n"] += 1
        delta = max(-50, min(50, int(round(values.exposure_ev * 40))))
        return np.clip(trial_px.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    reg = build_default_tool_registry()
    ctx = ToolContext(
        request=req,
        state=state,
        render_trial=counted_trial,
        render_crop_100pct=lambda x, y, s, apply_current_edits=True: engine.inspect_region_100pct(
            state, x, y, s, apply_current_edits=apply_current_edits
        ),
        max_trials=2,
    )

    wf = {
        "version": 1, "decision": "recommend", "objective": "Test trial caps.",
        "findings": [{"region": "center", "observation": "Dim.", "interpretation": "Test.",
                      "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Check visually."}],
        "uncertainty": "Reduced preview.",
    }
    # Blocked policy call (detail_requires_100pct) does not increment trial_count or invoke render_trial
    blocked_det = reg.execute(ToolCall("t0", "propose_and_preview_trial", {
        "actions": [{"operation": "set", "parameter": "detail.sharpening", "value": 30}], "workflow": wf,
    }), ctx)
    assert blocked_det.ok and blocked_det.payload["rendered"] is False and ctx.trial_count == 0 and render_calls["n"] == 0

    # Blocked over-budget (>18 actions) and no-op proposals do not increment trial_count
    too_many = [{"operation": "set", "parameter": "exposure_ev", "value": 0.1}] + [
        {"operation": "set", "parameter": "contrast", "value": 0.1}
    ] * 18
    r_many = reg.execute(ToolCall("t0b", "propose_and_preview_trial", {"actions": too_many, "workflow": wf}), ctx)
    assert not r_many.ok and r_many.error == "too_many_actions" and ctx.trial_count == 0
    r_noop = reg.execute(ToolCall("t0c", "propose_and_preview_trial", {
        "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.0}], "workflow": wf,
    }), ctx)
    assert not r_noop.ok and r_noop.error == "no_op" and ctx.trial_count == 0 and render_calls["n"] == 0

    # Center crops set inspected_100pct without unlocking corner CA; 5th crop caps inspected_crops at 4
    for i in range(4):
        c_res = reg.execute(ToolCall(f"c{i}", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}), ctx)
        assert c_res.ok and not c_res.images[0].pixels.flags.writeable
    assert ctx.inspected_100pct is True and ctx.inspected_corner_100pct is False and len(ctx.inspected_crops) == 4
    c_corner = reg.execute(ToolCall("c4", "inspect_region_100pct", {"x_norm": 0.08, "y_norm": 0.10, "size_px": 128}), ctx)
    assert c_corner.ok and ctx.inspected_corner_100pct is True and len(ctx.inspected_crops) == 4

    # 2 valid trials consume budget; 3rd returns trial_limit without extra render
    for idx, ev in enumerate((0.2, 0.4), 1):
        tr = reg.execute(ToolCall(f"tr{idx}", "propose_and_preview_trial", {
            "actions": [{"operation": "set", "parameter": "exposure_ev", "value": ev}], "workflow": wf,
        }), ctx)
        assert tr.ok and tr.payload["can_apply"] is True and tr.payload["trial_index"] == idx
    assert ctx.trial_count == 2
    before_calls = render_calls["n"]
    over = reg.execute(ToolCall("tr3", "propose_and_preview_trial", {
        "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.6}], "workflow": wf,
    }), ctx)
    assert not over.ok and over.error == "trial_limit" and render_calls["n"] == before_calls


def test_tool_registry_argument_fuzz_rejects_invalid_inputs_safely():
    store = StateStore()
    state = store.activate(Path("fuzz.ARW"), "fuzz-id")
    preview = np.full((32, 48, 3), 90, dtype=np.uint8)
    req = build_request(state, state, [], preview, preview, question="Fuzz tools", source_size=(48, 32))
    reg = build_default_tool_registry()
    ctx = ToolContext(request=req, state=state, render_trial=lambda _: preview,
                      render_crop_100pct=lambda *a, **k: (preview, {}), inspect_cfa=lambda *a, **k: {})

    for spec in reg.specs():
        for top_bad in ([], "str", 123, None):
            out = reg.execute(ToolCall("f", spec.name, top_bad), ctx)  # type: ignore[arg-type]
            assert not out.ok and out.error == "invalid_arguments"

    fuzz_cases = {
        "inspect_region_100pct": [
            {}, {"x_norm": 0.5}, {"x_norm": 0.5, "y_norm": 0.5, "size_px": 64},
            {"x_norm": 0.5, "y_norm": 0.5, "size_px": True}, {"x_norm": 0.5, "y_norm": 0.5, "apply_current_edits": "yes"},
        ],
        "inspect_raw_headroom": [
            {"x_norm": -0.1}, {"y_norm": float("inf")}, {"patch_px": 8}, {"patch_px": 256}, {"unknown": 1},
        ],
        "analyze_color_zones": [
            {"region": "invalid_zone"}, {"region": 123}, {"region": "whole", "extra": True},
        ],
        "detect_scene_lighting_anchors": [
            {"unexpected": 1},
        ],
        "build_lighting_rig": [
            {}, {"recipe": "laser_beam"}, {"recipe": "spotlight", "subject_id": 0},
            {"recipe": "spotlight", "target_box": [0.1, 0.2, 0.3]}, {"recipe": "spotlight", "strength": "extreme"},
        ],
        "search_editing_playbook": [
            {}, {"query": ""}, {"query": "q" * 301}, {"query": "shadows", "top_k": True}, {"query": "shadows", "top_k": 9},
        ],
        "propose_and_preview_trial": [
            {}, {"actions": "not-a-list", "workflow": {}}, {"actions": [], "workflow": {"extra": 1}},
        ],
        "inspect_region_diagnostics": [
            {"box": [0.1, 0.2, 0.3]},
            {"box": [-0.1, 0.2, 0.5, 0.6]},
            {"box": [0.1, 0.2, 0.5, 0.6], "include_overlay": "yes"},
            {"box": [0.1, 0.2, 0.5, 0.6], "extra": 1},
        ],
    }
    for name, bad_list in fuzz_cases.items():
        for bad in bad_list:
            out = reg.execute(ToolCall("fuzz", name, bad), ctx)
            assert not out.ok and out.error == "invalid_arguments", (name, bad, out)
    assert store.current is state


def test_validate_coach_roi_and_nearest_grid_region():
    from photocoach.coach import (
        MIN_COACH_ROI_SPAN,
        nearest_grid_region,
        selected_region_context,
        validate_coach_roi,
    )

    assert validate_coach_roi(None) is None
    assert validate_coach_roi((0.2, 0.3, 0.6, 0.7)) == (0.2, 0.3, 0.6, 0.7)
    for bad in (
        [],
        [0.1, 0.2, 0.3],
        (True, 0.2, 0.6, 0.7),
        (float("nan"), 0.2, 0.6, 0.7),
        (float("inf"), 0.2, 0.6, 0.7),
        (-0.01, 0.2, 0.6, 0.7),
        (0.1, 0.2, 1.01, 0.7),
        (0.6, 0.2, 0.4, 0.7),
        (0.2, 0.2, 0.2 + MIN_COACH_ROI_SPAN * 0.5, 0.7),
    ):
        with pytest.raises(ValueError):
            validate_coach_roi(bad)

    assert nearest_grid_region((0.05, 0.05, 0.25, 0.25)) == "top_left"
    assert nearest_grid_region((0.40, 0.40, 0.60, 0.60)) == "center"
    assert nearest_grid_region((0.75, 0.75, 0.95, 0.95)) == "bottom_right"

    ctx = selected_region_context((0.25, 0.20, 0.75, 0.70))
    assert ctx["coordinate_space"] == "normalized_current_preview"
    assert ctx["box"] == [0.25, 0.2, 0.75, 0.7]
    assert ctx["center"] == [0.5, 0.45]
    assert ctx["size"] == [0.5, 0.5]
    assert ctx["area_fraction"] == 0.25
    assert ctx["nearest_grid_region"] == "center"


def test_analyze_region_diagnostics_metrics_and_edge_cases():
    import numpy as np

    from photocoach.agent_tools import analyze_region_diagnostics

    # 1) Twilight dark silhouette against smooth twilight backdrop -> halo_risk == "high"
    twilight = np.full((100, 100, 3), [60, 68, 86], dtype=np.uint8)
    twilight[35:85, 34:66] = [14, 14, 16]
    before_twilight = np.full((100, 100, 3), [52, 60, 78], dtype=np.uint8)
    before_twilight[35:85, 34:66] = [8, 8, 10]

    diag = analyze_region_diagnostics(
        twilight,
        (0.34, 0.35, 0.66, 0.85),
        before_pixels=before_twilight,
        geometry_aligned=True,
    )
    patch_srgb = twilight[35:85, 34:66].astype(np.float32) / 255.0
    patch_lin = np.where(patch_srgb <= 0.04045, patch_srgb / 12.92, ((patch_srgb + 0.055) / 1.055) ** 2.4)
    expected_lin = float(np.mean(0.2126 * patch_lin[..., 0] + 0.7152 * patch_lin[..., 1] + 0.0722 * patch_lin[..., 2]))
    expected_perc = float(expected_lin ** (1.0 / 2.2))
    assert diag["halo_risk"] == "high"
    assert diag["backdrop_ring"]["available"] is True
    assert diag["backdrop_ring"]["contrast_delta_perceptual"] < -0.10
    assert diag["luminance_linear"]["mean"] == pytest.approx(expected_lin, abs=0.002)
    assert diag["luminance_perceptual"]["mean"] == pytest.approx(expected_perc, abs=0.002)
    assert diag["mask_anchors"]["suggested_edge_aware"] is True
    assert diag["mask_anchors"]["suggested_luma_max"] <= 0.20
    assert "before_delta" in diag and diag["before_delta"] is not None

    # 2) Highlight channel clipping + dominant hue bands + unaligned before suppression
    clipped = np.full((80, 100, 3), [64, 128, 254], dtype=np.uint8)
    clipped[10:40, 20:70] = [255, 184, 255]
    diag_clip = analyze_region_diagnostics(
        clipped,
        (0.20, 0.125, 0.70, 0.50),
        before_pixels=twilight,
        geometry_aligned=False,
    )
    assert diag_clip["channel_clipping"]["r"]["ceiling_fraction"] > 0.95
    assert diag_clip["channel_clipping"]["b"]["ceiling_fraction"] > 0.95
    assert diag_clip["dominant_hue_bands"]
    assert diag_clip["lab_mean"] and len(diag_clip["lab_mean"]) == 3
    assert "before_delta" not in diag_clip

    # 3) Full-frame ROI yields empty backdrop ring cleanly; 4x4 raster survives narrow edge slice
    full_diag = analyze_region_diagnostics(twilight, (0.0, 0.0, 1.0, 1.0))
    assert full_diag["backdrop_ring"]["available"] is False
    assert full_diag["backdrop_ring"]["pixels"] == 0
    tiny = np.full((4, 4, 3), 80, dtype=np.uint8)
    tiny_diag = analyze_region_diagnostics(tiny, (0.95, 0.0, 1.0, 0.05))
    assert tiny_diag["pixels"] >= 1


def test_inspect_region_diagnostics_tool_contract_and_overlay():
    from dataclasses import replace
    from pathlib import Path
    import numpy as np

    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach import build_request
    from photocoach.state import StateStore

    reg = build_default_tool_registry()
    spec = next(s for s in reg.specs() if s.name == "inspect_region_diagnostics")
    assert spec.read_only is True
    assert spec.consumes_trial is False

    store = StateStore()
    state = store.activate(Path("synthetic.ARW"), "photo-a")
    preview = np.full((96, 128, 3), [82, 97, 112], dtype=np.uint8)
    preview[24:72, 40:88] = [191, 140, 89]

    req_no_roi = build_request(state, state, [], preview, preview, question="Check this area")
    ctx_no_roi = ToolContext(state=state, request=req_no_roi)
    missing = reg.execute(ToolCall("t1", "inspect_region_diagnostics", {}), ctx_no_roi)
    assert not missing.ok and missing.error == "missing_box"

    for bad_box in ([0.5, 0.2, 0.5, 0.6], [0.1, 0.2, 0.11, 0.6]):
        invalid = reg.execute(ToolCall("t_bad", "inspect_region_diagnostics", {"box": bad_box}), ctx_no_roi)
        assert not invalid.ok and invalid.error == "invalid_box"

    explicit = reg.execute(
        ToolCall("t2", "inspect_region_diagnostics", {"box": [0.3125, 0.25, 0.6875, 0.75]}),
        ctx_no_roi,
    )
    assert explicit.ok and explicit.payload["source"] == "explicit_box"
    assert not explicit.images

    req_roi = build_request(
        state, state, [], preview, preview, question="Why is this dull?", roi=(0.3125, 0.25, 0.6875, 0.75)
    )
    ctx_roi = ToolContext(state=state, request=req_roi)
    overlay = reg.execute(
        ToolCall("t3", "inspect_region_diagnostics", {"include_overlay": True}),
        ctx_roi,
    )
    assert overlay.ok and overlay.payload["source"] == "user_canvas_roi"
    assert len(overlay.images) == 1
    assert overlay.images[0].pixels.dtype == np.uint8 and overlay.images[0].pixels.ndim == 3
    assert overlay.images[0].pixels.shape[2] == 3
    assert max(overlay.images[0].pixels.shape[:2]) <= 512
    assert state.revision == 0

    # Tiny 2x2 preview must still succeed with include_overlay=True without PIL rectangle bounds error
    tiny_px = np.full((2, 2, 3), 120, dtype=np.uint8)
    tiny_req = build_request(state, state, [], tiny_px, tiny_px, question="Check tiny preview", roi=(0.0, 0.0, 1.0, 1.0))
    tiny_out = reg.execute(ToolCall("t4", "inspect_region_diagnostics", {"include_overlay": True}), ToolContext(state=state, request=tiny_req))
    assert tiny_out.ok and len(tiny_out.images) == 1 and tiny_out.images[0].pixels.shape == (2, 2, 3)


def test_propose_trial_mask_bounds_guard_and_safe_coercion():
    from dataclasses import replace
    from pathlib import Path
    import numpy as np

    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach import build_request
    from photocoach.state import StateStore

    reg = build_default_tool_registry()
    store = StateStore()
    state = store.activate(Path("synthetic.ARW"), "photo-mask-guard")
    preview = np.full((64, 96, 3), 90, dtype=np.uint8)
    req = build_request(state, state, [], preview, preview, question="Dodge the sky cleanly")

    render_calls = 0

    def render_trial(values):
        nonlocal render_calls
        render_calls += 1
        return preview.copy()

    ctx = ToolContext(state=state, request=req, render_trial=render_trial, max_trials=5)
    wf = {
        "version": 1, "decision": "recommend", "objective": "Guard local mask geometry.",
        "findings": [{"region": "whole", "observation": "Bright sky.", "interpretation": "Linear grad.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Balanced."}],
        "uncertainty": "Reduced preview.",
    }

    def _mask(kind: str, name: str, start, end, **overrides):
        doc = {
            "operation": "create_mask",
            "kind": kind,
            "name": name,
            "start": start,
            "end": end,
            "exposure_ev": -0.35,
            "warmth": 0.0,
            "highlights": -0.1,
            "shadows": 0.0,
            "inverted": False,
            "angle": 0.0,
            "feather": 0.0,
            "luma_min": 0.0,
            "luma_max": 1.0,
            "luma_feather": 0.15,
            "edge_aware": False,
        }
        doc.update(overrides)
        return doc

    bad_masks = [
        _mask("linear", "PixelCoords", [420, 120], [900, 540]),
        _mask("linear", "FarOvershoot", [-0.45, 0.1], [0.5, 0.8]),
        _mask("radial", "Collapsed", [0.5, 0.5], [0.501, 0.501], feather=0.5),
        _mask("radial", "HugeAngle", [0.25, 0.25], [0.75, 0.75], angle=185.0, feather=0.5),
    ]
    for idx, bad_mask in enumerate(bad_masks):
        res = reg.execute(
            ToolCall(f"bad_{idx}", "propose_and_preview_trial", {"actions": [bad_mask], "workflow": wf}),
            ctx,
        )
        assert not res.ok and res.error == "mask_bounds"
        assert res.payload["code"] == "mask_bounds"
        assert res.payload["invalid_field"] and res.payload["recovery_hint"]
    assert render_calls == 0

    mild_actions = [
        _mask(
            "linear", "Clamped Sky", [-0.08, 0.04], [1.06, 0.52],
            angle=12.0, feather=0.25, luma_min=0.70, luma_max=0.25,
        ),
        _mask(
            "radial", "Clamped Subject", [0.22, 0.28], [0.78, 0.72],
            exposure_ev=0.25, highlights=0.0, angle=-105.0, feather=0.5, luma_min=0.60, luma_max=0.20,
        ),
    ]
    ok_res = reg.execute(
        ToolCall("ok_mild", "propose_and_preview_trial", {"actions": mild_actions, "workflow": wf}),
        ctx,
    )
    assert ok_res.ok and render_calls >= 1
    coercions = ok_res.payload.get("mask_coercions") or []
    assert len(coercions) >= 6
    coerced = ok_res.payload.get("coerced_actions") or []
    assert coerced[0]["start"] == [0.0, 0.04] and coerced[0]["end"] == [1.0, 0.52]
    assert coerced[0]["luma_min"] == 0.25 and coerced[0]["luma_max"] == 0.7
    assert coerced[0]["angle"] == 0.0 and coerced[0]["feather"] == 0.0
    assert coerced[1]["angle"] == -90.0
    assert coerced[1]["luma_min"] == 0.2 and coerced[1]["luma_max"] == 0.6


def test_inspect_presets_and_snapshots_read_only_redaction_and_filtering():
    import json
    from dataclasses import replace
    from pathlib import Path
    import numpy as np

    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach import build_request
    from photocoach.presets import create_preset
    from photocoach.snapshots import EditSnapshot
    from photocoach.state import EditValues, StateStore

    reg = build_default_tool_registry()
    spec = next(s for s in reg.specs() if s.name == "inspect_presets_and_snapshots")
    assert spec.read_only is True
    assert spec.consumes_trial is False

    store = StateStore()
    state = store.activate(Path(r"C:\Private\Shoot\7C209999.ARW"), "d" * 64)
    store.set_parameter("exposure_ev", 0.20)
    _, presets_list = create_preset(
        (),
        r"C:\Private\7C209999.ARW sk-secret123456 " + "a" * 34,
        EditValues(exposure_ev=0.35, contrast=0.10),
    )
    snap1 = store.save_snapshot(r"/Users/alice/Base_7C209999.ARW bearer abcdef1234567890123456")
    store.set_parameter("contrast", 0.25)
    snap2 = store.save_snapshot("Golden Boost")
    store.set_compare_snapshot(snap1.id)
    state = store.current
    assert state is not None
    rev_before = state.revision

    px = np.full((32, 48, 3), 100, dtype=np.uint8)
    req = build_request(state, state, store.events, px, px, question="Which preset or snapshot fits?")
    ctx = ToolContext(state=state, request=req, user_presets=presets_list, snapshots=store.snapshots)

    all_out = reg.execute(ToolCall("inv1", "inspect_presets_and_snapshots", {"scope": "all"}), ctx)
    assert all_out.ok
    assert all_out.payload["presets"]["builtin_count"] == 5
    assert all_out.payload["presets"]["user_count"] == 1
    assert all_out.payload["snapshots"]["count"] == 2
    assert all_out.payload["snapshots"]["compare_active"] is True
    snap_items = all_out.payload["snapshots"]["items"]
    assert snap_items[0]["is_compare_target"] is True
    assert snap_items[0]["diff_fields"] == ["contrast"]

    blob = json.dumps(all_out.payload)
    for secret in ("7C209999.ARW", "sk-secret", "Private", "alice", "d" * 32, "a" * 32, "abcdef1234567890123456"):
        assert secret not in blob

    limited = reg.execute(
        ToolCall("inv2", "inspect_presets_and_snapshots", {
            "scope": "presets", "include_builtin": False, "include_user": True, "max_items": 1,
        }),
        ctx,
    )
    assert limited.ok
    assert "snapshots" not in limited.payload
    assert limited.payload["presets"]["builtin"] == []
    assert len(limited.payload["presets"]["user"]) == 1
    assert store.current is state and store.current.revision == rev_before
    assert store.snapshots == [snap1, snap2]


def test_inspect_region_diagnostics_channel_clipping_and_before_deltas():
    import json
    import numpy as np
    from dataclasses import replace
    from pathlib import Path
    from photocoach.agent_tools import (
        ToolCall,
        ToolContext,
        analyze_region_diagnostics,
        build_default_tool_registry,
    )
    from photocoach.coach import build_request
    from photocoach.state import StateStore

    before = np.full((64, 64, 3), [60, 50, 40], dtype=np.uint8)
    before[4:20, 22:42] = [225, 130, 85]

    after_sunset = np.full((64, 64, 3), [75, 62, 50], dtype=np.uint8)
    after_sunset[4:20, 22:42] = [255, 165, 115]  # single-channel R clipping inside ROI

    box = [0.35, 0.07, 0.65, 0.31]
    direct = analyze_region_diagnostics(after_sunset, box, before_pixels=before)
    cc = direct["channel_clipping"]
    assert cc["all_channels_ceiling_fraction"] == 0.0
    assert cc["single_channel_ceiling_fraction"] > 0.9
    assert cc["dual_channel_ceiling_fraction"] == 0.0
    assert cc["any_channel_floor_fraction"] == 0.0
    assert all(cc[ch]["near_floor_fraction"] == 0.0 for ch in ("r", "g", "b"))
    assert cc["highlight_clip_kind"] == "single_channel"
    assert cc["clipped_channels"] == ["r"]
    assert cc["surviving_texture_channels"] == ["g", "b"]
    assert cc["histogram_percent"]["all_white_percent"] == 0.0
    assert cc["histogram_percent"]["white_percent"] > 90.0
    assert cc["histogram_percent"]["channel_white_percent"]["r"] > 90.0

    bd = direct["before_delta"]
    assert bd["all_channels_ceiling_delta"] == 0.0
    assert bd["single_channel_ceiling_delta"] > 0.9
    assert bd["dual_channel_ceiling_delta"] == 0.0
    assert bd["display_ceiling_delta"] > 0.9

    reg = build_default_tool_registry()
    roi_spec = next(s for s in reg.specs() if s.name == "inspect_region_diagnostics")
    assert "single-channel" in roi_spec.description.lower()
    assert "all-channel" in roi_spec.description.lower()

    store = StateStore()
    store.activate(Path("secret_sunset_7C20.arw"), "d" * 64)
    state = store.current
    rev_before = state.revision

    req_sunset = build_request(
        state, state, store.events, before, after_sunset,
        question="Check the sunset cloud highlights.",
        source_size=(64, 64),
        roi=box,
    )
    ctx_sunset = ToolContext(request=req_sunset, state=state)
    res_sunset = reg.execute(
        ToolCall("roi_clip_1", "inspect_region_diagnostics", {"box": box}),
        ctx_sunset,
    )
    assert res_sunset.ok
    assert res_sunset.payload["channel_clipping"]["highlight_clip_kind"] == "single_channel"
    assert res_sunset.payload["channel_clipping"]["surviving_texture_channels"] == ["g", "b"]
    blob = json.dumps(res_sunset.payload)
    assert "secret_sunset_7C20" not in blob and ("d" * 32) not in blob

    # True neutral blowout ROI
    after_neutral = after_sunset.copy()
    after_neutral[4:20, 22:42] = [255, 255, 255]
    req_neutral = build_request(
        state, state, store.events, before, after_neutral,
        question="Check the blown cloud ROI.",
        source_size=(64, 64),
        roi=box,
    )
    res_neutral = reg.execute(
        ToolCall("roi_clip_2", "inspect_region_diagnostics", {"box": box}),
        ToolContext(request=req_neutral, state=state),
    )
    assert res_neutral.ok
    nc = res_neutral.payload["channel_clipping"]
    assert nc["highlight_clip_kind"] == "neutral_blowout"
    assert nc["clipped_channels"] == ["r", "g", "b"]
    assert nc["surviving_texture_channels"] == []
    assert res_neutral.payload["before_delta"]["all_channels_ceiling_delta"] > 0.9
    assert store.current is state and store.current.revision == rev_before


def test_curve_diagnostics_and_invalid_curve_tool_validation():
    import json
    import numpy as np
    from dataclasses import replace
    from pathlib import Path
    from photocoach.adjustments import render_edit
    from photocoach.imaging import quantize_srgb
    from photocoach.agent_tools import (
        ToolCall,
        ToolContext,
        analyze_curve_diagnostics,
        build_default_tool_registry,
    )
    from photocoach.coach import build_request
    from photocoach.state import StateStore

    base_diag = analyze_curve_diagnostics(
        [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]],
        baseline_points=[[0.0, 0.0], [1.0, 1.0]],
        goal="Crisp tone curve punch.",
    )
    assert base_diag["status"] == "washed_black"
    assert base_diag["before_delta"]["status_changed"] is True
    assert abs(base_diag["before_delta"]["black_point_y_delta"] - 0.14) < 1e-4

    matte_diag = analyze_curve_diagnostics(
        [[0.0, 0.11], [0.25, 0.26], [0.75, 0.76], [1.0, 0.96]],
        goal="Faded film matte look",
    )
    assert matte_diag["status"] == "matte_film_intent" and matte_diag["matte_film_intent"] is True

    reg = build_default_tool_registry()
    trial_spec = next(s for s in reg.specs() if s.name == "propose_and_preview_trial")
    assert "rgb curve" in trial_spec.description.lower()
    assert "monotonicity" in trial_spec.description.lower()

    store = StateStore()
    store.activate(Path(r"C:\Users\bob\SecretCurve_991.arw"), "c" * 64)
    state = store.current
    assert state is not None
    lin_px = np.tile(np.linspace(0.02, 0.85, 64, dtype=np.float32), (64, 1))[:, :, None].repeat(3, axis=2)
    px = quantize_srgb(render_edit(lin_px, state.values))
    req = replace(
        build_request(state, state, store.events, px, px, question="Clean S-curve punch.", source_size=(64, 64)),
        goal="Clean S-curve punch.",
    )
    ctx = ToolContext(request=req, state=state, render_trial=lambda vals: quantize_srgb(render_edit(lin_px, vals)))

    wf_visual = {
        "version": 1, "decision": "recommend", "objective": "Test curve validation.",
        "findings": [{"region": "whole", "observation": "Ramp.", "interpretation": "Curve.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Balanced tone."}],
        "uncertainty": "Reduced preview.",
    }

    bad_x = reg.execute(
        ToolCall("bad_crv_1", "propose_and_preview_trial", {
            "actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.6, 0.5], [0.4, 0.8], [1.0, 1.0]]}],
            "workflow": wf_visual,
        }),
        ctx,
    )
    assert not bad_x.ok
    assert bad_x.payload["validation_field"] == "actions[0].points"
    assert bad_x.payload["validation_reason"] == "invalid_curve"
    assert ctx.trial_count == 0

    bad_end = reg.execute(
        ToolCall("bad_crv_2", "propose_and_preview_trial", {
            "actions": [{"operation": "set_curve", "points": [[0.1, 0.0], [1.0, 1.0]]}],
            "workflow": wf_visual,
        }),
        ctx,
    )
    assert not bad_end.ok
    assert bad_end.payload["validation_field"] == "actions[0].points"
    assert bad_end.payload["validation_reason"] == "invalid_curve"
    assert ctx.trial_count == 0

    washed_res = reg.execute(
        ToolCall("wash_crv", "propose_and_preview_trial", {
            "actions": [{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}],
            "workflow": wf_visual,
        }),
        ctx,
    )
    assert washed_res.ok and ctx.trial_count == 1
    assert washed_res.payload["curve_grounding"]["status"] == "washed_black"
    assert washed_res.payload["curve_grounding"]["guard_triggered"] is True

    clean_res = reg.execute(
        ToolCall("clean_crv", "propose_and_preview_trial", {
            "actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.22], [0.75, 0.78], [1.0, 1.0]]}],
            "workflow": wf_visual,
        }),
        ctx,
    )
    assert clean_res.ok and ctx.trial_count == 2
    assert clean_res.payload["curve_grounding"]["status"] == "clean"
    assert clean_res.payload["curve_grounding"]["guard_triggered"] is False
    blob = json.dumps({"b": bad_x.payload, "w": washed_res.payload, "c": clean_res.payload})
    assert "SecretCurve_991" not in blob and ("c" * 32) not in blob


def test_inspect_region_diagnostics_shadow_crush_and_before_deltas():
    """Verify Round 43 inspect_region_diagnostics shadow crush metrics, histogram parity, before_delta, and redaction."""
    import json
    from photocoach.agent_tools import analyze_region_diagnostics

    reg = build_default_tool_registry()
    spec = {s.name: s for s in reg.specs()}["inspect_region_diagnostics"]
    assert "shadow near-black/floor crush" in spec.description.lower()
    assert "surviving channels" in spec.description.lower()

    base_px = np.full((120, 160, 3), 92, dtype=np.uint8)
    blue_px = base_px.copy()
    blue_px[36:84, 48:112] = [0, 14, 52]
    nb_px = base_px.copy()
    nb_px[36:84, 48:112] = [3, 4, 2]
    blk_px = base_px.copy()
    blk_px[36:84, 48:112] = [0, 0, 0]

    box = [0.3, 0.3, 0.7, 0.7]
    diag_blue = analyze_region_diagnostics(blue_px, box, before_pixels=base_px)
    cc_b = diag_blue["channel_clipping"]
    assert cc_b["shadow_crush_kind"] == "single_channel_shadow"
    assert cc_b["shadow_chromatic_tone"] == "cool_blue_hour"
    assert cc_b["crushed_shadow_channels"] == ["r"]
    assert cc_b["surviving_shadow_channels"] == ["g", "b"]
    assert cc_b["histogram_percent"]["black_percent"] == 0.0
    assert cc_b["histogram_percent"]["single_channel_black_percent"] > 90.0

    diag_nb = analyze_region_diagnostics(nb_px, box, before_pixels=base_px)
    assert diag_nb["channel_clipping"]["shadow_crush_kind"] == "near_black_crush"
    assert diag_nb["channel_clipping"]["histogram_percent"]["black_percent"] == 0.0
    assert diag_nb["channel_clipping"]["histogram_percent"]["all_near_black_percent"] > 90.0
    assert diag_nb["before_delta"]["all_channels_floor_delta"] == 0.0
    assert diag_nb["before_delta"]["all_channels_near_floor_delta"] > 0.04

    store = StateStore()
    secret_path = Path("C:/private/SecretShadow_99/shoot_" + ("s" * 32) + ".ARW")
    store.activate(secret_path, "h" * 64)
    req = build_request(store.current, store.current, store.events, base_px, blk_px, source_size=(160, 120))
    ctx = ToolContext(request=req, state=store.current, max_trials=6)
    res = reg.execute(ToolCall("roi_sh", "inspect_region_diagnostics", {"box": box}), ctx)
    assert res.ok
    assert res.payload["channel_clipping"]["shadow_crush_kind"] == "blocked_blacks"
    assert res.payload["before_delta"]["all_channels_floor_delta"] > 0.02
    blob = json.dumps(res.payload)
    assert "SecretShadow_99" not in blob and ("s" * 32) not in blob


def test_inspect_region_diagnostics_color_balance_skin_neutral_and_trial_payload():
    """Verify inspect_region_diagnostics color_balance + before_delta and propose_and_preview_trial color_balance_grounding."""
    import json
    from photocoach.adjustments import render_edit
    from photocoach.agent_tools import analyze_region_diagnostics
    from photocoach.color_grading import ColorGrading, ColorWheel
    from photocoach.imaging import quantize_srgb
    from photocoach.state import EditValues

    reg = build_default_tool_registry()
    specs = {s.name: s for s in reg.specs()}
    assert "3-zone color balance" in specs["inspect_region_diagnostics"].description.lower()
    assert "3-way color grading" in specs["propose_and_preview_trial"].description.lower()

    lin_scene = np.full((120, 160, 3), (0.14, 0.14, 0.14), dtype=np.float32)
    lin_scene[36:84, 48:112] = (0.38, 0.20, 0.13)  # skin patch inside [0.3, 0.3, 0.7, 0.7]
    before_px = quantize_srgb(render_edit(lin_scene, EditValues(base_rendering="natural_v1")))
    green_vals = EditValues(
        base_rendering="natural_v1",
        color_grading=ColorGrading(midtones=ColorWheel(150.0, 0.42, 0.0)),
    )
    after_px = quantize_srgb(render_edit(lin_scene, green_vals))

    box = [0.3, 0.3, 0.7, 0.7]
    diag = analyze_region_diagnostics(after_px, box, before_pixels=before_px)
    cb = diag["color_balance"]
    assert cb["skin_tone"]["available"] is True
    assert cb["skin_tone"]["delta_a"] < -3.0
    assert diag["before_delta"]["skin_shift_ab"] > 4.0
    assert diag["before_delta"]["skin_delta_a"] < -3.0

    store = StateStore()
    secret_path = Path("C:/private/SecretColor_77/portrait_" + ("c" * 32) + ".ARW")
    store.activate(secret_path, "k" * 64, base_rendering="natural_v1")
    store.set_parameter("goal", "Preserve natural portrait skin tones")
    req = build_request(store.current, store.current, store.events, before_px, before_px, roi=tuple(box), source_size=(160, 120))
    ctx = ToolContext(
        request=req,
        state=store.current,
        render_trial=lambda ev: quantize_srgb(render_edit(lin_scene, ev)),
        max_trials=4,
    )

    diag_res = reg.execute(ToolCall("roi_cb", "inspect_region_diagnostics", {}), ctx)
    assert diag_res.ok and diag_res.payload["color_balance"]["skin_tone"]["available"] is True

    # Parity between inspect_region_diagnostics and evidence_context.roi_color_balance under creative grading + goal
    from photocoach.coach_agent import evidence_context as _evidence_ctx

    base_st = store.current
    store.set_parameter("goal", "Cinematic split-tone shadows and warm highlights")
    store.set_parameter(
        "color_grading",
        ColorGrading(shadows=ColorWheel(200.0, 0.25, 0.0), highlights=ColorWheel(36.0, 0.25, 0.0)),
    )
    cg_st = store.current
    cg_after = quantize_srgb(render_edit(lin_scene, cg_st.values))
    req_cg = build_request(cg_st, base_st, store.events, before_px, cg_after, roi=tuple(box), source_size=(160, 120))
    ctx_cg = ToolContext(request=req_cg, state=cg_st, max_trials=4)
    res_cg = reg.execute(ToolCall("roi_cg", "inspect_region_diagnostics", {}), ctx_cg)
    ev_cg = _evidence_ctx(req_cg, include_before=False)
    assert res_cg.ok
    assert ev_cg["roi_color_balance"]["color_balance_kind"] == "creative_grade_intent"
    assert res_cg.payload["color_balance"]["color_balance_kind"] == "creative_grade_intent"

    wf_vis = {
        "version": 1, "decision": "recommend", "objective": "Preserve skin tones.",
        "findings": [{"region": "center", "observation": "Portrait ROI.", "interpretation": "Keep skin clean.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "center", "metric": "visual", "direction": "visual", "expectation": "Skin stays natural."}],
        "uncertainty": "Reduced preview.",
    }
    bad_trial = reg.execute(ToolCall("tr_bad", "propose_and_preview_trial", {
        "actions": [
            {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 150.0},
            {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.42},
        ],
        "workflow": wf_vis,
    }), ctx)
    assert bad_trial.ok
    assert bad_trial.payload["color_balance_grounding"]["guard_triggered"] is True
    assert "skin_tone_shift" in bad_trial.payload["color_balance_grounding"]["triggered_issues"]
    assert bad_trial.payload["reflexion"]["needs_repair"] is True

    blob = json.dumps({"d": diag_res.payload, "t": bad_trial.payload})
    assert "SecretColor_77" not in blob and ("c" * 32) not in blob


def test_tools_expose_roi_mask_stack_and_trial_stack_grounding():
    import json
    from photocoach.adjustments import render_edit
    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach import build_request
    from photocoach.gradients import RadialGradient, RenderGeometry
    from photocoach.imaging import quantize_srgb
    from photocoach.state import StateStore

    def _render_spatial(lin: np.ndarray, ev) -> np.ndarray:
        h, w = lin.shape[:2]
        geom = RenderGeometry.full((w, h), ev.composition, (w, h), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    store = StateStore()
    store.activate(Path("C:/private/SecretMask_88/shot_" + ("m" * 32) + ".ARW"), "m" * 64, base_rendering="natural_v1")
    lin_dark = np.full((140, 210, 3), (0.018, 0.020, 0.024), dtype=np.float32)
    lin_dark[42:98, 76:134] = (0.17, 0.145, 0.125)
    before_px = _render_spatial(lin_dark, store.current.values)
    base_st = store.current
    iso_g = RadialGradient(
        id="m0", name="Subject Iso", start=(0.30, 0.22), end=(0.70, 0.78),
        exposure_ev=0.40, feather=0.82, luma_min=0.28, luma_max=1.0, luma_feather=0.06, edge_aware=True,
    )
    store.set_parameter("local_gradients", (iso_g,))
    cur_st = store.current
    cur_px = _render_spatial(lin_dark, cur_st.values)
    req = build_request(cur_st, base_st, store.events, before_px, cur_px, roi=(0.30, 0.22, 0.70, 0.78), source_size=(210, 140))

    reg = build_default_tool_registry()
    assert "mask stack" in reg.get("inspect_region_diagnostics").description.lower()
    assert "stack overfill" in reg.get("propose_and_preview_trial").description.lower()

    ctx = ToolContext(
        request=req, state=cur_st,
        render_trial=lambda ev: _render_spatial(lin_dark, ev),
        max_trials=4,
    )
    diag = reg.execute(ToolCall("roi_ms", "inspect_region_diagnostics", {}), ctx)
    assert diag.ok and diag.payload["mask_stack"]["mask_stack_kind"] == "isolated_stack"
    assert diag.payload["mask_stack"]["roi_stack"]["active_mask_count_in_roi"] == 1

    wf = {
        "version": 1, "decision": "recommend", "objective": "Relight subject cleanly.",
        "findings": [{"region": "center", "observation": "Subject sits on dark backdrop.", "interpretation": "Keep backdrop dark.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "center", "metric": "visual", "direction": "visual", "expectation": "Backdrop stays clean."}],
        "uncertainty": "Reduced preview.",
    }
    bad = reg.execute(ToolCall("ms_bad", "propose_and_preview_trial", {
        "actions": [{
            "operation": "create_mask", "kind": "radial", "name": "Unisolated Key",
            "start": [0.16, 0.10], "end": [0.84, 0.90], "exposure_ev": 0.95,
            "warmth": 0.28, "highlights": 0.08, "shadows": 0.50,
            "inverted": False, "angle": 0.0, "feather": 0.72,
            "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
        }],
        "workflow": wf,
    }), ctx)
    assert bad.ok
    ms_tr = bad.payload["mask_stack_grounding"]
    assert ms_tr["guard_triggered"] is True
    assert "backdrop_halo_bleed" in ms_tr["triggered_issues"]
    assert ms_tr["backdrop_bleed_kind"] == "low_luma_backdrop"
    assert bad.payload["reflexion"]["needs_repair"] is True

    blob = json.dumps({"d": diag.payload, "b": bad.payload})
    assert "SecretMask_88" not in blob and ("m" * 32) not in blob


def test_propose_trial_blocks_severe_action_conflict_and_warns_moderate():
    store = StateStore()
    state = store.activate(Path("conflict-tool.ARW"), "hash-conflict-tool")
    px = np.full((48, 64, 3), 120, dtype=np.uint8)
    req = build_request(state, state, store.events, px, px, source_size=(64, 48))
    reg = build_default_tool_registry()
    render_calls = 0

    def _render_trial(ev):
        nonlocal render_calls
        render_calls += 1
        return px

    ctx = ToolContext(request=req, state=state, render_trial=_render_trial, max_trials=4)
    wf = {
        "version": 1, "decision": "recommend", "objective": "Test conflict pre-render gate.",
        "findings": [{"region": "center", "observation": "Flat midtones.", "interpretation": "Test balance.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "center", "metric": "visual", "direction": "visual", "expectation": "Balanced look."}],
        "uncertainty": "Synthetic.",
    }
    blocked = reg.execute(ToolCall("cf_block", "propose_and_preview_trial", {
        "actions": [
            {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
            {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
            {"operation": "set", "parameter": "saturation", "value": 0.0},
            {"operation": "set", "parameter": "vibrance", "value": 0.35},
        ],
        "workflow": wf,
    }), ctx)
    assert not blocked.ok and blocked.error == "action_conflict"
    assert render_calls == 0 and ctx.trial_count == 0
    assert {"exposure_curve_conflict", "monochrome_color_conflict"} <= set(blocked.payload["conflict_codes"])
    assert blocked.payload["repair_guidance"]

    warned = reg.execute(ToolCall("cf_warn", "propose_and_preview_trial", {
        "actions": [
            {"operation": "set_wb", "mode": "custom", "gains": [1.32, 1.0, 0.72]},
            {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 210.0},
            {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.45},
        ],
        "workflow": wf,
    }), ctx)
    assert warned.ok and render_calls == 2 and ctx.trial_count == 1
    warns = warned.payload.get("action_conflict_warnings") or []
    assert any(w.get("code") == "wb_grading_conflict" and w.get("severity") == "warn" for w in warns)


def test_propose_trial_reports_multiple_cancelling_mask_pairs_with_deduped_codes():
    store = StateStore()
    state = store.activate(Path("multi-mask-conflict.ARW"), "hash-multi-mask-conflict")
    px = np.full((48, 64, 3), 120, dtype=np.uint8)
    req = build_request(state, state, store.events, px, px, source_size=(64, 48))
    reg = build_default_tool_registry()
    render_calls = 0

    def _render_trial(ev):
        nonlocal render_calls
        render_calls += 1
        return px

    ctx = ToolContext(request=req, state=state, render_trial=_render_trial, max_trials=4)
    wf = {
        "version": 1, "decision": "recommend", "objective": "Test multi-pair mask cancellation.",
        "findings": [{"region": "center", "observation": "Flat midtones.", "interpretation": "Test balance.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "center", "metric": "visual", "direction": "visual", "expectation": "Balanced look."}],
        "uncertainty": "Synthetic.",
    }
    res = reg.execute(ToolCall("cf_multipair", "propose_and_preview_trial", {
        "actions": [
            {
                "operation": "create_mask", "kind": "linear", "name": "Lin +",
                "start": [0.50, 0.10], "end": [0.50, 0.55], "exposure_ev": 0.60,
                "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "linear", "name": "Lin -",
                "start": [0.50, 0.55], "end": [0.50, 0.10], "exposure_ev": -0.60,
                "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True,
                "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "radial", "name": "Warm +",
                "start": [0.05, 0.15], "end": [0.40, 0.85], "exposure_ev": 0.0,
                "warmth": 0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "radial", "name": "Warm -",
                "start": [0.06, 0.16], "end": [0.39, 0.84], "exposure_ev": 0.0,
                "warmth": -0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
        ],
        "workflow": wf,
    }), ctx)
    assert not res.ok and res.error == "action_conflict"
    assert render_calls == 0 and ctx.trial_count == 0
    assert res.payload["conflict_codes"] == ["local_mask_self_cancel"]
    assert len(res.payload["conflicts"]) == 2
    conflict_blob = " ".join(c["message"] for c in res.payload["conflicts"])
    for name in ("Lin +", "Lin -", "Warm +", "Warm -"):
        assert name in conflict_blob
    assert 0 < len(res.payload["repair_guidance"]) <= 420

    # Mixed codes preserve first-seen order while deduplicating repeated mask conflicts.
    mixed = reg.execute(ToolCall("cf_mixed", "propose_and_preview_trial", {
        "actions": [
            {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
            {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
            {
                "operation": "create_mask", "kind": "linear", "name": "ML +",
                "start": [0.50, 0.10], "end": [0.50, 0.55], "exposure_ev": 0.60,
                "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "linear", "name": "ML -",
                "start": [0.50, 0.55], "end": [0.50, 0.10], "exposure_ev": -0.60,
                "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True,
                "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "radial", "name": "MW +",
                "start": [0.05, 0.15], "end": [0.40, 0.85], "exposure_ev": 0.0,
                "warmth": 0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
            {
                "operation": "create_mask", "kind": "radial", "name": "MW -",
                "start": [0.06, 0.16], "end": [0.39, 0.84], "exposure_ev": 0.0,
                "warmth": -0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
                "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
                "luma_feather": 0.15, "edge_aware": False,
            },
        ],
        "workflow": wf,
    }), ctx)
    assert not mixed.ok and mixed.error == "action_conflict"
    assert mixed.payload["conflict_codes"] == ["exposure_curve_conflict", "local_mask_self_cancel"]
    assert len(mixed.payload["conflicts"]) == 3
    assert render_calls == 0 and ctx.trial_count == 0


@pytest.mark.parametrize("angle", [0.0, 30.0, -30.0, 45.0])
def test_trial_preview_radial_mask_outline_matches_rendered_rotation(angle):
    import math

    from photocoach.adjustments import render_edit
    from photocoach.agent_tools import (
        _render_single_trial_preview,
        _render_trial_comparison_image,
    )
    from photocoach.gradients import RadialGradient, RenderGeometry
    from photocoach.imaging import quantize_srgb
    from photocoach.state import EditValues

    w, h = 400, 300
    lin = np.full((h, w, 3), 0.18, dtype=np.float32)
    geom = RenderGeometry.full((w, h), Composition(), (w, h))
    mask = RadialGradient(
        id="rot-radial",
        name="Beam",
        start=(0.15, 0.35),
        end=(0.85, 0.65),
        exposure_ev=1.5,
        angle=angle,
        feather=0.0,
    )
    before = quantize_srgb(render_edit(lin, EditValues(), geometry=geom))
    after = quantize_srgb(render_edit(lin, EditValues(local_gradients=(mask,)), geometry=geom))

    cx = (mask.start[0] + mask.end[0]) * w / 2.0
    cy = (mask.start[1] + mask.end[1]) * h / 2.0
    rx = abs(mask.end[0] - mask.start[0]) * w / 2.0
    ry = abs(mask.end[1] - mask.start[1]) * h / 2.0
    rad = math.radians(angle)
    ca, sa = math.cos(rad), math.sin(rad)

    def _assert_outline_on_mask_edge(overlay, base, x_off=0, y_off=0, tag_rect=None):
        diff = np.abs(overlay.astype(np.int16) - base.astype(np.int16)).max(axis=2) > 0
        if tag_rect is not None:
            tx0, ty0, tx1, ty1 = tag_rect
            diff[ty0:ty1, tx0:tx1] = False
        ys, xs = np.nonzero(diff)
        assert xs.size > 100
        dx = (xs - x_off) - cx
        dy = (ys - y_off) - cy
        ell_r = np.hypot((ca * dx + sa * dy) / rx, (-sa * dx + ca * dy) / ry)
        on_edge = float(np.mean(np.abs(ell_r - 1.0) <= 0.08))
        assert on_edge >= 0.98, f"angle={angle}: mean_r={ell_r.mean():.3f}, on_edge={on_edge:.1%}"

    trial_img = _render_single_trial_preview(after, (mask,), 1)
    _assert_outline_on_mask_edge(trial_img, after, tag_rect=(0, 0, 80, 20))

    comp_img = _render_trial_comparison_image(before, after, (mask,))
    t_y = h + 4
    trial_panel = comp_img[t_y : t_y + h, :w]
    _assert_outline_on_mask_edge(trial_panel, after, tag_rect=(0, 0, 60, 20))


@pytest.mark.parametrize(
    "case_id,src_size,crop,comp_angle,base_dist,cand_dist,kind,start,end,mask_angle",
    [
        ("identity_radial", (400, 300), (0.0, 0.0, 1.0, 1.0), 0.0, 0.0, 0.0, "radial", [0.15, 0.30], [0.75, 0.70], 25.0),
        ("right_crop_radial", (400, 300), (0.5, 0.0, 1.0, 1.0), 0.0, 0.0, 0.0, "radial", [0.10, 0.25], [0.55, 0.65], 0.0),
        ("right_crop_linear", (400, 300), (0.5, 0.0, 1.0, 1.0), 0.0, 0.0, 0.0, "linear", [0.15, 0.30], [0.55, 0.70], 0.0),
        ("straighten_crop_radial", (400, 300), (0.2, 0.1, 0.9, 0.95), 12.0, 0.0, 0.0, "radial", [0.15, 0.25], [0.70, 0.65], 25.0),
        ("straighten_linear", (400, 300), (0.0, 0.0, 1.0, 1.0), -12.0, 0.0, 0.0, "linear", [0.15, 0.25], [0.75, 0.75], 0.0),
        ("downsized_right_crop_radial", (1200, 900), (0.5, 0.0, 1.0, 1.0), 0.0, 0.0, 0.0, "radial", [0.10, 0.25], [0.55, 0.65], 20.0),
        ("distortion_pos_radial", (400, 300), (0.0, 0.0, 1.0, 1.0), 0.0, 80.0, 80.0, "radial", [0.10, 0.20], [0.65, 0.70], 20.0),
        ("cand_distortion_changed_radial", (400, 300), (0.0, 0.0, 1.0, 1.0), 0.0, 0.0, 80.0, "radial", [0.10, 0.20], [0.65, 0.70], 20.0),
        ("off_axis_distortion_linear", (400, 300), (0.0, 0.0, 1.0, 1.0), 0.0, 100.0, 100.0, "linear", [0.05, 0.08], [0.95, 0.08], 0.0),
        ("partly_hidden_crop_radial", (400, 300), (0.5, 0.0, 1.0, 1.0), 0.0, 0.0, 0.0, "radial", [0.02, 0.15], [0.50, 0.70], 35.0),
    ],
)
def test_propose_trial_mask_outline_matches_composed_geometry(
    case_id, src_size, crop, comp_angle, base_dist, cand_dist, kind, start, end, mask_angle
):
    from dataclasses import replace
    import math

    from photocoach.adjustments import render_edit
    from photocoach.composition import output_size, sample_composition
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb
    from photocoach.state import EditValues

    w, h = src_size
    lin = np.full((h, w, 3), 0.18, dtype=np.float32)
    comp = Composition(crop=crop, angle=comp_angle)
    render_calls = 0

    def _render(values: EditValues) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        ow, oh = output_size(src_size, values.composition)
        scale = min(1.0, 768.0 / max(1, ow, oh))
        tw = max(16, min(768, int(round(ow * scale))))
        th = max(16, min(768, int(round(oh * scale))))
        geom = RenderGeometry.full(
            src_size, values.composition, (tw, th), distortion=values.lens_corrections.distortion
        )
        comp_lin = sample_composition(
            lin,
            values.composition,
            source_size=src_size,
            target_size=(tw, th),
            distortion=values.lens_corrections.distortion,
        )
        return quantize_srgb(render_edit(comp_lin, values, geometry=geom))

    baseline_vals = EditValues(composition=comp, lens_corrections=LensCorrections(distortion=base_dist))
    store = StateStore()
    store.activate(Path("synthetic.ARW"), "a" * 64)
    state = store.current.with_values(baseline_vals)
    before_px = _render(baseline_vals)
    render_calls = 0
    req = build_request(
        state, state, store.events, before_px, before_px,
        question="Place mask on preview.", source_size=src_size,
    )
    reg = build_default_tool_registry()
    ctx = ToolContext(request=req, state=state, render_trial=_render)
    actions = []
    if cand_dist != base_dist:
        actions.append({"operation": "set", "parameter": "lens_corrections.distortion", "value": cand_dist})
    actions.append({
        "operation": "create_mask",
        "kind": kind,
        "name": "Target",
        "start": start,
        "end": end,
        "exposure_ev": 1.5,
        "warmth": 0.0,
        "highlights": 0.0,
        "shadows": 0.0,
        "inverted": False,
        "angle": mask_angle,
        "feather": 0.0,
        "luma_min": 0.0,
        "luma_max": 1.0,
        "luma_feather": 0.15,
        "edge_aware": False,
    })
    wf = {
        "version": 1, "decision": "recommend", "objective": "Check mask outline placement.",
        "findings": [{"region": "whole", "observation": "Flat frame.", "interpretation": "Test.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Outline matches rendered mask."}],
        "uncertainty": "Synthetic.",
    }
    res = reg.execute(ToolCall(f"geom-{case_id}", "propose_and_preview_trial", {"actions": actions, "workflow": wf}), ctx)
    assert res.ok, res.payload
    assert render_calls == 2, f"{case_id}: expected 2 renders (before+after), got {render_calls}"
    resolved_actions, _plan, report = ctx.last_trial
    bare_trial = report.trial_preview
    overlay = res.images[0].pixels

    cand_vals = replace(baseline_vals, **dict(resolved_actions[0].changes))
    new_mask = cand_vals.local_gradients[0]

    diff = np.abs(overlay.astype(np.int16) - bare_trial.astype(np.int16)).max(axis=2) > 0
    diff[:20, :80] = False
    ys, xs = np.nonzero(diff)
    assert xs.size > 80

    ph, pw = overlay.shape[:2]
    geom = RenderGeometry.full(src_size, cand_vals.composition, (pw, ph), distortion=cand_vals.lens_corrections.distortion)
    sx, sy = geom.source_grid()
    psx, psy = sx[ys, xs], sy[ys, xs]

    if kind == "radial":
        cx = (new_mask.start[0] + new_mask.end[0]) * w / 2.0
        cy = (new_mask.start[1] + new_mask.end[1]) * h / 2.0
        rx = abs(new_mask.end[0] - new_mask.start[0]) * w / 2.0
        ry = abs(new_mask.end[1] - new_mask.start[1]) * h / 2.0
        dx, dy = psx - cx, psy - cy
        if new_mask.angle:
            rad = math.radians(new_mask.angle)
            ca, sa = math.cos(rad), math.sin(rad)
            dx, dy = ca * dx + sa * dy, -sa * dx + ca * dy
        ell_r = np.hypot(dx / rx, dy / ry)
        on_edge = float(np.mean(np.abs(ell_r - 1.0) <= 0.10))
        assert on_edge >= 0.96, f"{case_id}: mean_r={ell_r.mean():.3f}, on_edge={on_edge:.1%}"
        # Direct pixel-level check on the feather-free rendered mask edge (no formula circularity).
        base_luma = int(round(float(np.median(before_px[:, :, 0]))))
        trial_r = bare_trial[:, :, 0].astype(np.int16)
        straddling = 0
        for y_i, x_i in zip(ys, xs):
            patch = trial_r[max(0, y_i - 3) : min(ph, y_i + 4), max(0, x_i - 3) : min(pw, x_i + 4)]
            if int(patch.min()) <= base_luma + 5 and int(patch.max()) >= base_luma + 35:
                straddling += 1
        assert straddling / xs.size >= 0.96, f"{case_id}: straddling={straddling / xs.size:.1%}"
    else:
        ax, ay = new_mask.start[0] * w, new_mask.start[1] * h
        dx, dy = (new_mask.end[0] - new_mask.start[0]) * w, (new_mask.end[1] - new_mask.start[1]) * h
        len2 = dx * dx + dy * dy
        perp_frac = np.abs((psx - ax) * dy - (psy - ay) * dx) / len2
        t = ((psx - ax) * dx + (psy - ay) * dy) / len2
        tol = 0.015 if case_id == "off_axis_distortion_linear" else 0.04
        on_axis = float(np.mean((perp_frac <= tol) & (t >= -0.05) & (t <= 1.05)))
        assert on_axis >= 0.96, f"{case_id}: mean_perp={perp_frac.mean():.4f}, max_perp={perp_frac.max():.4f}, on_axis={on_axis:.1%}"
        if case_id == "off_axis_distortion_linear":
            # Confirm a straight chord between endpoints would miss the curved axis at the midpoint.
            mid_y_chord = ((start[1] + end[1]) * 0.5) * ph
            mid_mask = (xs >= pw * 0.45) & (xs <= pw * 0.55)
            assert mid_mask.any()
            assert abs(float(np.mean(ys[mid_mask])) - mid_y_chord) >= 5.0



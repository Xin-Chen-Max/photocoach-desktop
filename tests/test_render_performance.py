"""Round 11 performance & bit-exact parity regression tests across detail, masks, lens, and strip rendering."""
from __future__ import annotations

from concurrent.futures import CancelledError
import threading
import tracemalloc

import numpy as np
import pytest

from photocoach.adjustments import render_edit, render_photo, required_halo
from photocoach.color_grading import ColorGrading, ColorWheel
from photocoach.color_mixer import ColorMixer
from photocoach.composition import Composition, output_size, sample_composition
from photocoach.detail import (
    CAMERA_RAW_DETAIL,
    DETAIL_HALO_PX,
    DetailControls,
    _box_mean_plane,
    _box_mean_stack,
    _detail_patch,
    _guided_filter_pair,
    _sep_conv_3,
    _sep_conv_5,
    apply_detail,
)
from photocoach.gradients import (
    BrushMask,
    BrushStroke,
    LinearGradient,
    MASK_EDGE_HALO_PX,
    RadialGradient,
    RenderGeometry,
    _guided_filter_mask,
    local_mask_fields,
)
from photocoach.imaging import quantize_srgb
from photocoach.lens import LensCorrections, apply_chromatic_aberration, apply_vignetting, map_to_source
from photocoach.preview import DetailRequest, render_region
from photocoach.scratch import Scratch
from photocoach.spots import SpotRemoval
from photocoach.state import EditValues


def _assert_bit_exact_f32(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == np.float32 and expected.dtype == np.float32
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _naive_sep_conv_3(plane: np.ndarray) -> np.ndarray:
    p = np.pad(plane, ((1, 1), (1, 1)), mode="edge")
    h = (p[:, 0:-2] + np.float32(2.0) * p[:, 1:-1] + p[:, 2:]) * np.float32(0.25)
    v = (h[0:-2, :] + np.float32(2.0) * h[1:-1, :] + h[2:, :]) * np.float32(0.25)
    return v.astype(np.float32, copy=False)


def _naive_sep_conv_5(plane: np.ndarray) -> np.ndarray:
    p = np.pad(plane, ((2, 2), (2, 2)), mode="edge")
    h = (
        p[:, 0:-4]
        + np.float32(4.0) * p[:, 1:-3]
        + np.float32(6.0) * p[:, 2:-2]
        + np.float32(4.0) * p[:, 3:-1]
        + p[:, 4:]
    ) * np.float32(1.0 / 16.0)
    v = (
        h[0:-4, :]
        + np.float32(4.0) * h[1:-3, :]
        + np.float32(6.0) * h[2:-2, :]
        + np.float32(4.0) * h[3:-1, :]
        + h[4:, :]
    ) * np.float32(1.0 / 16.0)
    return v.astype(np.float32, copy=False)


def _naive_box_mean_stack(stack: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return stack
    _, h, w = stack.shape
    inv = np.float32(1.0 / (2 * radius + 1))
    px = np.pad(stack, ((0, 0), (0, 0), (radius, radius)), mode="edge")
    acc = px[:, :, :w].copy()
    for k in range(1, 2 * radius + 1):
        acc += px[:, :, k : k + w]
    acc *= inv
    py = np.pad(acc, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    out = py[:, :h, :].copy()
    for k in range(1, 2 * radius + 1):
        out += py[:, k : k + h, :]
    out *= inv
    return out


def _naive_guided_filter_pair(guide, src1, src2, radius, eps):
    if src2 is None:
        means = _naive_box_mean_stack(np.stack([guide, guide * guide, src1, guide * src1], axis=0), radius)
        mean_i, mean_ii, mean_p1, mean_ip1 = means
        var_i = np.maximum(np.float32(0.0), mean_ii - mean_i * mean_i)
        denom = var_i + eps + np.float32(1e-12)
        a1 = (mean_ip1 - mean_i * mean_p1) / denom
        b1 = mean_p1 - a1 * mean_i
        ab = _naive_box_mean_stack(np.stack([a1, b1], axis=0), radius)
        return (ab[0] * guide + ab[1]).astype(np.float32, copy=False), None, var_i
    means = _naive_box_mean_stack(
        np.stack([guide, guide * guide, src1, src2, guide * src1, guide * src2], axis=0),
        radius,
    )
    mean_i, mean_ii, mean_p1, mean_p2, mean_ip1, mean_ip2 = means
    var_i = np.maximum(np.float32(0.0), mean_ii - mean_i * mean_i)
    denom = var_i + eps + np.float32(1e-12)
    a1 = (mean_ip1 - mean_i * mean_p1) / denom
    b1 = mean_p1 - a1 * mean_i
    a2 = (mean_ip2 - mean_i * mean_p2) / denom
    b2 = mean_p2 - a2 * mean_i
    ab = _naive_box_mean_stack(np.stack([a1, b1, a2, b2], axis=0), radius)
    return (ab[0] * guide + ab[1]).astype(np.float32, copy=False), (ab[2] * guide + ab[3]).astype(np.float32, copy=False), var_i


@pytest.mark.parametrize("shape", [(1, 1), (5, 1), (1, 7), (37, 53), (131, 197)])
def test_detail_leaf_kernels_match_naive_bit_exact(shape):
    rng = np.random.default_rng(1101)
    plane = rng.uniform(0.0, 1.0, shape).astype(np.float32)
    sc = Scratch()

    _assert_bit_exact_f32(_sep_conv_3(plane), _naive_sep_conv_3(plane))
    _assert_bit_exact_f32(_sep_conv_3(plane, scratch=sc), _naive_sep_conv_3(plane))
    in_place_3 = plane.copy()
    _assert_bit_exact_f32(_sep_conv_3(in_place_3, scratch=sc, out=in_place_3), _naive_sep_conv_3(plane))
    _assert_bit_exact_f32(_sep_conv_5(plane), _naive_sep_conv_5(plane))
    _assert_bit_exact_f32(_sep_conv_5(plane, scratch=sc), _naive_sep_conv_5(plane))
    in_place_5 = plane.copy()
    _assert_bit_exact_f32(_sep_conv_5(in_place_5, scratch=sc, out=in_place_5), _naive_sep_conv_5(plane))

    stack = rng.uniform(-0.5, 1.0, (4, *shape)).astype(np.float32)
    for radius in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
        got_stack = _box_mean_stack(stack, radius, scratch=sc)
        ref_stack = _naive_box_mean_stack(stack, radius)
        np.testing.assert_allclose(got_stack, ref_stack, atol=5e-7, rtol=0.0)
        got_plane = _box_mean_plane(stack[0], radius, scratch=sc)
        got_no_sc = _box_mean_plane(stack[0], radius)
        _assert_bit_exact_f32(got_plane, got_no_sc)
        in_place_bm = stack[0].copy()
        _assert_bit_exact_f32(_box_mean_plane(in_place_bm, radius, scratch=sc, out=in_place_bm), got_plane)
        np.testing.assert_allclose(got_plane, ref_stack[0], atol=5e-7, rtol=0.0)
        _assert_bit_exact_f32(got_stack[0], got_plane)


def test_guided_filter_pair_self_and_dual_bit_exact_across_scratch_resizes():
    rng = np.random.default_rng(1102)
    sc = Scratch()
    for shape in ((128, 333), (7, 19), (296, 200), (1, 1), (5, 1)):
        guide = rng.uniform(0.0, 1.0, shape).astype(np.float32)
        src1 = rng.uniform(-0.3, 0.9, shape).astype(np.float32)
        src2 = rng.uniform(-0.3, 0.9, shape).astype(np.float32)
        eps = np.float32(0.0025)

        o1, o2, vi = _guided_filter_pair(guide, src1, src2, 3, eps, scratch=sc)
        d1, d2, dvi = _guided_filter_pair(guide, src1, src2, 3, eps)
        r1, r2, rv = _naive_guided_filter_pair(guide, src1, src2, 3, eps)
        assert o2 is not None and r2 is not None and d2 is not None
        _assert_bit_exact_f32(o1, d1)
        _assert_bit_exact_f32(o2, d2)
        _assert_bit_exact_f32(vi, dvi)
        np.testing.assert_allclose(o1, r1, atol=2e-6, rtol=0.0)
        np.testing.assert_allclose(o2, r2, atol=2e-6, rtol=0.0)
        np.testing.assert_allclose(vi, rv, atol=1e-6, rtol=0.0)

        # Self-guided fast path (src1 is guide, src2 is None)
        so1, so2, svi = _guided_filter_pair(guide, guide, None, 4, eps, scratch=sc)
        sd1, sd2, sdvi = _guided_filter_pair(guide, guide, None, 4, eps)
        sr1, sr2, srv = _naive_guided_filter_pair(guide, guide, None, 4, eps)
        assert so2 is None and sr2 is None and sd2 is None
        _assert_bit_exact_f32(so1, sd1)
        _assert_bit_exact_f32(svi, sdvi)
        np.testing.assert_allclose(so1, sr1, atol=2e-6, rtol=0.0)
        np.testing.assert_allclose(svi, srv, atol=1e-6, rtol=0.0)


def test_apply_detail_sliding_tail_matches_single_patch_and_bounds_memory(monkeypatch):
    import photocoach.detail as detail_mod

    rng = np.random.default_rng(1103)
    yy, xx = np.mgrid[0:600, 0:240].astype(np.float32)
    base = 0.25 + 0.35 * (0.5 + 0.5 * np.sin(xx * 0.08) * np.cos(yy * 0.07))
    srgb = np.clip(
        np.stack([base * 1.04, base, base * 0.96], axis=-1) + rng.normal(0.0, 0.015, (600, 240, 3)).astype(np.float32),
        0.0,
        1.0,
    ).astype(np.float32)
    heavy = DetailControls(sharpening=75.0, masking=65.0, luminance_nr=85.0, chroma_nr=90.0)

    # Full-buffer bit-exact float32 reference across multiple 256-row chunks (y=256 and y=512 seams)
    expected = _detail_patch(srgb, heavy, scratch=Scratch())
    actual = srgb.copy()
    apply_detail(actual, heavy, scratch=Scratch())
    _assert_bit_exact_f32(actual, expected)
    np.testing.assert_array_equal(quantize_srgb(actual, bits=8), quantize_srgb(expected, bits=8))
    np.testing.assert_array_equal(quantize_srgb(actual, bits=16), quantize_srgb(expected, bits=16))

    # Pre-strip and mid-strip cancellation (after chunk 0, during sliding-tail chunk 1)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        apply_detail(srgb.copy(), heavy, cancel=cancel)
    with pytest.raises(CancelledError):
        apply_detail(srgb[:280].copy(), heavy, cancel=cancel)

    mid_cancel = threading.Event()
    calls = 0
    orig_patch = detail_mod._detail_patch

    def cancel_after_first(patch_in, d, *, scratch=None):
        nonlocal calls
        calls += 1
        out = orig_patch(patch_in, d, scratch=scratch)
        if calls == 1:
            mid_cancel.set()
        return out

    monkeypatch.setattr(detail_mod, "_detail_patch", cancel_after_first)
    with pytest.raises(CancelledError):
        apply_detail(srgb.copy(), heavy, cancel=mid_cancel)
    assert calls == 1
    monkeypatch.undo()

    # Memory check: 640x480 sliding tail must not allocate a full-frame srgb copy (~34.9 MiB previously).
    mem_in = np.broadcast_to(srgb[:1, :1, :], (640, 480, 3)).copy()
    tracemalloc.start()
    apply_detail(mem_in, heavy)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 26 * 1024 * 1024


def test_shared_guide_mask_fields_and_single_grid_eval_in_render_edit(monkeypatch):
    rng = np.random.default_rng(1104)
    linear = rng.uniform(0.04, 0.85, (280, 340, 3)).astype(np.float32)
    linear.setflags(write=False)

    gradients = (
        LinearGradient("l1", "Sky", (0.5, 0.0), (0.5, 0.6), exposure_ev=-0.4, luma_min=0.2, luma_max=0.95, edge_aware=True),
        RadialGradient("r1", "Subject", (0.2, 0.25), (0.8, 0.85), feather=0.6, angle=18.0, exposure_ev=0.5, warmth=0.25, luma_min=0.05, luma_max=0.75, edge_aware=True),
        BrushMask("b1", "Brush", strokes=(BrushStroke(((0.3, 0.4), (0.7, 0.6)), radius=0.08, feather=0.5),), shadows=0.35, edge_aware=True),
    )
    geo = RenderGeometry.full((340, 280), Composition(), (340, 280), distortion=16.0)
    guide = np.clip(0.2126 * linear[..., 0] + 0.7152 * linear[..., 1] + 0.0722 * linear[..., 2], 0.0, 1.0).astype(np.float32)

    # Compare shared-guide Scratch evaluation against uncached path bit-for-bit.
    f_plain, w_plain = local_mask_fields(gradients, geo, 0.15, -0.15, guide_l=guide)
    f_sc, w_sc = local_mask_fields(gradients, geo, 0.15, -0.15, guide_l=guide, scratch=Scratch())
    for a, b in zip(f_sc, f_plain):
        _assert_bit_exact_f32(a, b)
    assert w_sc is not None and w_plain is not None
    _assert_bit_exact_f32(w_sc, w_plain)

    w_in = np.linspace(0.0, 1.0, 340, dtype=np.float32)[None, :].repeat(280, axis=0)
    _assert_bit_exact_f32(_guided_filter_mask(w_in, guide, scratch=Scratch()), _guided_filter_mask(w_in, guide))

    # RenderGeometry.source_grid must run ONLY ONCE per strip inside render_edit when CA + vignetting + masks are all active.
    calls = 0
    orig_grid = RenderGeometry.source_grid

    def counted_grid(self, *, scratch=None):
        nonlocal calls
        calls += 1
        return orig_grid(self, scratch=scratch)

    monkeypatch.setattr(RenderGeometry, "source_grid", counted_grid)
    vals_no_edge = EditValues(
        lens_corrections=LensCorrections(distortion=12.0, vignetting_ev=0.5, ca_red=25.0, ca_blue=-20.0),
        local_gradients=(
            RadialGradient("r2", "Plain", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.4),
        ),
    )
    render_edit(linear, vals_no_edge, geometry=geo, source_linear=linear)
    # 280 rows at 128 rows/strip => 3 strips => exactly 3 source_grid calls (not 9).
    assert calls == 3


def test_apply_vignetting_and_map_to_source_scratch_bit_exact():
    rng = np.random.default_rng(1105)
    linear = rng.uniform(0.05, 0.85, (140, 210, 3)).astype(np.float32)
    geo = RenderGeometry.full((210, 140), Composition((0.05, 0.05, 0.95, 0.95), angle=4.0), (210, 140), distortion=18.0)
    sc = Scratch()

    grid = geo.source_grid(scratch=sc)
    _assert_bit_exact_f32(
        apply_vignetting(linear, geo, 0.8, grid=grid, scratch=sc),
        apply_vignetting(linear, geo, 0.8),
    )

    sx_ref, sy_ref = map_to_source(grid[0], grid[1], (210, 140), 18.0)
    sx_sc, sy_sc = map_to_source(grid[0], grid[1], (210, 140), 18.0, scratch=sc)
    np.testing.assert_array_equal(sx_sc.view(np.uint64), sx_ref.view(np.uint64))
    np.testing.assert_array_equal(sy_sc.view(np.uint64), sy_ref.view(np.uint64))
    assert map_to_source(10.0, 20.0, (210, 140), 18.0, scratch=sc) == map_to_source(10.0, 20.0, (210, 140), 18.0)

    # Broadcastable unequal shapes with Scratch must match uncached broadcast output bit-for-bit.
    bx = np.linspace(0.0, 200.0, 7, dtype=np.float64)[None, :]
    by = np.linspace(0.0, 130.0, 5, dtype=np.float64)[:, None]
    bx_ref, by_ref = map_to_source(bx, by, (210, 140), 18.0)
    bx_sc, by_sc = map_to_source(bx, by, (210, 140), 18.0, scratch=sc)
    np.testing.assert_array_equal(bx_sc.view(np.uint64), bx_ref.view(np.uint64))
    np.testing.assert_array_equal(by_sc.view(np.uint64), by_ref.view(np.uint64))


def test_required_halo_adds_mask_and_detail_supports():
    assert required_halo(EditValues()) == 0
    assert required_halo(EditValues(detail=CAMERA_RAW_DETAIL)) == DETAIL_HALO_PX
    edge_mask = (RadialGradient("e1", "Edge", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, edge_aware=True),)
    assert required_halo(EditValues(local_gradients=edge_mask)) == MASK_EDGE_HALO_PX
    assert required_halo(EditValues(local_gradients=edge_mask, detail=CAMERA_RAW_DETAIL)) == DETAIL_HALO_PX + MASK_EDGE_HALO_PX


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_full_stack_256_halo_strip_and_roi_parity(step):
    rng = np.random.default_rng(1106)
    yy, xx = np.mgrid[0:320, 0:420].astype(np.float32)
    base = 0.20 + 0.35 * (0.5 + 0.5 * np.sin(xx * 0.06) * np.cos(yy * 0.05))
    linear = np.clip(
        np.stack([base * 1.05, base, base * 0.95], axis=-1) + rng.normal(0.0, 0.015, (320, 420, 3)).astype(np.float32),
        0.02,
        0.92,
    ).astype(np.float32)
    linear.setflags(write=False)

    values = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.25,
        highlights=-0.2,
        shadows=0.25,
        contrast=0.1,
        color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.3, -0.05), highlights=ColorWheel(40.0, 0.25, 0.05)),
        color_mixer=ColorMixer().with_value(0, 1, 15).with_value(5, 2, -10),
        composition=Composition((0.04, 0.04, 0.96, 0.96), angle=2.5),
        lens_corrections=LensCorrections(distortion=15.0, vignetting_ev=0.4, ca_red=25.0, ca_blue=-20.0),
        spots=(SpotRemoval("sp1", (0.35, 0.45), (0.55, 0.45), radius=0.025),),
        local_gradients=(
            RadialGradient("r1", "Radial", (0.2, 0.2), (0.8, 0.8), feather=0.6, angle=12.0, exposure_ev=0.4, edge_aware=True, luma_min=0.1, luma_max=0.85),
            BrushMask("b1", "Brush", strokes=(BrushStroke(((0.25, 0.5), (0.7, 0.55)), radius=0.07, feather=0.5),), exposure_ev=0.3, warmth=0.2, edge_aware=True),
        ),
        detail=CAMERA_RAW_DETAIL,
    )
    sz = output_size((420, 320), values.composition)
    req = DetailRequest(1, sz, (0, 0, *sz), step=step)
    serial = render_region(linear, values, req, workers=1)
    parallel = render_region(linear, values, req, workers=4)
    np.testing.assert_array_equal(serial, parallel)

    if step == 1:
        full_f32 = render_photo(linear, values)
        full_u8 = quantize_srgb(full_f32, bits=8)
        np.testing.assert_array_equal(serial, full_u8)

        # Compare stripped render_photo against unchunked full-frame render_edit (0 LSB in 8-bit and 16-bit).
        sampled = sample_composition(linear, values.composition, source_size=(420, 320), distortion=values.lens_corrections.distortion)
        unchunked = render_edit(sampled, values, geometry=RenderGeometry.full((420, 320), values.composition, sz, values.lens_corrections.distortion), source_linear=linear)
        np.testing.assert_array_equal(full_u8, quantize_srgb(unchunked, bits=8))
        np.testing.assert_array_equal(quantize_srgb(full_f32, bits=16), quantize_srgb(unchunked, bits=16))

        for roi_rect in ((32, 40, sz[0] - 28, sz[1] - 32), (16, 100, sz[0] - 12, 160), (0, 128, sz[0], sz[1])):
            roi_u8 = render_region(linear, values, DetailRequest(2, sz, roi_rect, step=1), workers=2)
            np.testing.assert_array_equal(roi_u8, full_u8[roi_rect[1]:roi_rect[3], roi_rect[0]:roi_rect[2]])


def test_sample_composition_1d_rot_and_non_contiguous_float64_parity():
    from reference_pipeline import reference_sample_composition

    rng = np.random.default_rng(1503)
    base = rng.uniform(0.02, 0.92, (480, 720, 3)).astype(np.float32)
    base.setflags(write=False)

    # 1. Angle=0 scaled/cropped 1D separable path vs reference_sample_composition (bit-exact float32).
    comp_scale = Composition((0.07, 0.11, 0.91, 0.89), angle=0.0)
    sc = Scratch()
    ref_scale = reference_sample_composition(base, comp_scale, source_size=(1440, 960), target_size=(313, 211))
    opt_scale = sample_composition(base, comp_scale, source_size=(1440, 960), target_size=(313, 211), scratch=sc)
    _assert_bit_exact_f32(opt_scale, ref_scale)

    # 2. Non-contiguous strided float32 and float64 bounded fallback parity & peak memory.
    strided = base[::2, ::2]
    assert not strided.flags.c_contiguous
    strided_contig = np.ascontiguousarray(strided, dtype=np.float32)
    comp_rot = Composition((0.05, 0.05, 0.95, 0.95), angle=4.5)
    for comp, dist, tgt in ((comp_scale, 0.0, (197, 131)), (comp_rot, 16.0, None)):
        ref = sample_composition(strided_contig, comp, target_size=tgt, distortion=dist)
        got_strided = sample_composition(strided, comp, target_size=tgt, distortion=dist, scratch=sc)
        got_f64 = sample_composition(strided.astype(np.float64), comp, target_size=tgt, distortion=dist, scratch=sc)
        _assert_bit_exact_f32(got_strided, ref)
        _assert_bit_exact_f32(got_f64, ref)

    big_f64 = np.broadcast_to(base[:1, :1, :].astype(np.float64), (600, 900, 3))
    tracemalloc.start()
    out_f64 = sample_composition(big_f64, comp_rot, rect=(20, 20, 320, 220), distortion=16.0, scratch=Scratch())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_f64.shape == (200, 300, 3) and out_f64.dtype == np.float32
    assert peak < 12 * 1024 * 1024


def test_render_srgb_oetf_branches_non_finite_and_base_rendering_bit_exact():
    from photocoach.imaging import apply_base_rendering, render_srgb
    from reference_pipeline import reference_render_srgb

    rng = np.random.default_rng(1504)
    sc = Scratch()

    # All-low, all-high, and mixed OETF strips must remain bit-exact to reference_render_srgb.
    low_src = rng.uniform(0.0, 0.0025, (32, 48, 3)).astype(np.float32)
    high_src = rng.uniform(0.01, 0.95, (32, 48, 3)).astype(np.float32)
    mix_src = np.concatenate([low_src, high_src], axis=0)
    for src in (low_src, high_src, mix_src):
        _assert_bit_exact_f32(render_srgb(src, 0.0, scratch=sc), reference_render_srgb(src, 0.0))

    # apply_base_rendering("natural_v1") matches einsum dot-product bit-for-bit including gamut compression.
    hdr = rng.uniform(0.0, 2.5, (64, 96, 3)).astype(np.float32)
    out = hdr.copy()
    apply_base_rendering(out, "natural_v1", sc)
    y_ref = np.einsum("ijk,k->ij", np.maximum(hdr, 0), np.array([0.2126, 0.7152, 0.0722], np.float32))
    gain_ref = np.float32(2.5) / (np.float32(1.0) + y_ref * np.float32(1.5))
    y_mapped = np.minimum(y_ref * gain_ref, np.float32(1.0))
    peak = np.maximum(np.maximum(hdr[..., 0], hdr[..., 1]), hdr[..., 2]) * gain_ref
    weight = np.clip((np.float32(1.0) - y_mapped) / np.maximum(peak - y_mapped, np.float32(1e-20)), 0.0, 1.0)
    gain_eff = np.where(np.any(peak > 1), gain_ref * weight, gain_ref)
    offset_eff = np.where(np.any(peak > 1), y_mapped * (np.float32(1.0) - weight), np.float32(0.0))
    expected = hdr * gain_eff[..., None] + offset_eff[..., None]
    _assert_bit_exact_f32(out, expected.astype(np.float32))

    # Non-finite rejection across NaN, +inf, -inf in image, local_fields, and local_warmth.
    valid_field = np.zeros((16, 16), dtype=np.float32)
    for bad in (np.nan, np.inf, -np.inf):
        bad_img = np.full((16, 16, 3), 0.2, dtype=np.float32)
        bad_img[5, 7, 1] = bad
        with pytest.raises(ValueError, match="non-finite"):
            render_srgb(bad_img)
        bad_field = valid_field.copy()
        bad_field[4, 4] = bad
        with pytest.raises(ValueError, match="Local tonal fields"):
            render_srgb(np.full((16, 16, 3), 0.2, np.float32), local_fields=(bad_field, valid_field, valid_field))
        with pytest.raises(ValueError, match="Local warmth field"):
            render_srgb(np.full((16, 16, 3), 0.2, np.float32), local_warmth=bad_field)


def test_quantize_srgb_scratch_parity_and_non_finite_rejection():
    rng = np.random.default_rng(1505)
    sc = Scratch()
    for dtype in (np.float32, np.float64):
        arr = rng.uniform(-0.05, 1.05, (280, 96, 3)).astype(dtype)
        for bits in (8, 16):
            ref = quantize_srgb(arr, bits=bits)
            got = quantize_srgb(arr, bits=bits, scratch=sc)
            np.testing.assert_array_equal(got, ref)
    for bad in (np.nan, np.inf, -np.inf):
        bad_arr = np.full((8, 8, 3), 0.3, dtype=np.float32)
        bad_arr[3, 4, 2] = bad
        with pytest.raises(ValueError, match="non-finite"):
            quantize_srgb(bad_arr, scratch=sc)


def test_1280x800_roi_parallel_vs_serial_full_stack_bit_exact():
    rng = np.random.default_rng(1506)
    linear = rng.uniform(0.05, 0.85, (900, 1400, 3)).astype(np.float32)
    linear.setflags(write=False)
    comp = Composition((0.02, 0.02, 0.98, 0.98), angle=3.25)
    sz = output_size((1400, 900), comp)
    values = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.2,
        composition=comp,
        lens_corrections=LensCorrections(distortion=18.0, vignetting_ev=0.35),
        spots=(SpotRemoval("sp1", (0.35, 0.45), (0.55, 0.45), radius=0.02),),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, edge_aware=True),),
        detail=CAMERA_RAW_DETAIL,
    )
    roi = (20, 20, min(sz[0], 1300), min(sz[1], 820))
    assert (roi[2] - roi[0]) * (roi[3] - roi[1]) > 500_000
    req = DetailRequest(1, sz, roi, step=1)
    serial = render_region(linear, values, req, workers=1)
    parallel = render_region(linear, values, req, workers=4)
    np.testing.assert_array_equal(serial, parallel)


def test_histogram_from_pixels_and_single_pass_sampled_histogram_bit_exact(monkeypatch):
    import photocoach.histogram as hist_mod
    from photocoach.histogram import histogram_from_pixels, sampled_histogram

    rng = np.random.default_rng(1901)
    px = rng.integers(0, 256, (173, 259, 3), dtype=np.uint8)
    px[0, 0] = [0, 0, 0]
    px[1, 1] = [255, 10, 20]
    px[2, 2] = [0, 255, 0]
    px[3, 3] = [10, 20, 255]

    for max_edge in (None, 512, 128):
        got = histogram_from_pixels(px, max_edge=max_edge)
        if max_edge is None:
            sub = px
            exp_stride = 1
        else:
            exp_stride = max(1, int(np.ceil(max(px.shape[:2]) / max_edge)))
            sub = px[::exp_stride, ::exp_stride]
        assert got["stride"] == exp_stride
        assert got["samples"] == sub.shape[0] * sub.shape[1]
        assert got["rgb"] == [np.bincount(sub[..., c].ravel(), minlength=256).tolist() for c in range(3)]
        assert got["black_percent"] == float(np.count_nonzero(np.all(sub == 0, axis=2)) * 100 / got["samples"])
        assert got["white_percent"] == float(np.count_nonzero(np.any(sub == 255, axis=2)) * 100 / got["samples"])

    for bad in (np.zeros((10, 10, 3), np.float32), np.zeros((10, 10), np.uint8), np.zeros((0, 10, 3), np.uint8)):
        with pytest.raises(ValueError):
            histogram_from_pixels(bad)
    with pytest.raises(ValueError):
        histogram_from_pixels(px, max_edge=True)

    linear = rng.uniform(0.02, 0.90, (320, 480, 3)).astype(np.float32)
    linear.setflags(write=False)
    values = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.25,
        composition=Composition((0.05, 0.05, 0.95, 0.95), angle=2.5),
        lens_corrections=LensCorrections(distortion=14.0, vignetting_ev=0.3, ca_red=18.0, ca_blue=-14.0),
        spots=(SpotRemoval("sp1", (0.35, 0.45), (0.55, 0.45), radius=0.02),),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, edge_aware=True),),
    )
    sample_calls = 0
    orig_sample = hist_mod.sample_composition

    def counted_sample(*args, **kwargs):
        nonlocal sample_calls
        sample_calls += 1
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(hist_mod, "sample_composition", counted_sample)
    got_hist = sampled_histogram(linear, values, source_size=(960, 640))
    assert sample_calls == 1
    monkeypatch.undo()

    # Exact bit-for-bit check against independent direct step sampling.
    sz = output_size((480, 320), values.composition)
    step = max(1, int(np.ceil(max(sz) / 512)))
    target = (int(np.ceil(sz[0] / step)), int(np.ceil(sz[1] / step)))
    direct_sampled = sample_composition(
        linear, values.composition, source_size=(960, 640), target_size=target,
        distortion=values.lens_corrections.distortion,
    )
    direct_px = quantize_srgb(render_edit(
        direct_sampled, values,
        geometry=RenderGeometry.full((960, 640), values.composition, (direct_sampled.shape[1], direct_sampled.shape[0]), values.lens_corrections.distortion),
        source_linear=linear,
    ))
    assert got_hist == histogram_from_pixels(direct_px, stride=step)

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        sampled_histogram(linear, values, cancel=cancel)


def test_preview_engine_reuses_display_buffers_for_histogram_and_coach_with_baseline_isolation(monkeypatch, tmp_path):
    import hashlib
    from dataclasses import replace
    import photocoach.app as desktop
    import photocoach.imaging as imaging
    from photocoach.coach_agent import measure_preview
    from photocoach.imaging import DecodedPhoto, RawOptions
    from photocoach.snapshots import EditSnapshot
    from photocoach.state import EditState

    rng = np.random.default_rng(1902)
    yy, xx = np.mgrid[0:1280, 0:1920].astype(np.float32)
    base = 0.22 + 0.35 * (0.5 + 0.5 * np.sin(xx * 0.015) * np.cos(yy * 0.012))
    full_linear = np.clip(
        np.stack([base * 1.05, base, base * 0.95], axis=-1)
        + rng.normal(0.0, 0.012, (1280, 1920, 3)).astype(np.float32),
        0.01,
        0.95,
    ).astype(np.float32)
    full_linear[:80, :120] = 0.0
    full_linear[-80:, -120:] = 1.0
    full_linear.setflags(write=False)
    half_linear = full_linear[::2, ::2].copy()
    half_linear.setflags(write=False)

    path = tmp_path / "reuse.ARW"
    path.write_bytes(b"reuse-raw")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def decode(source, options, *, half_size):
        from pathlib import Path

        arr = half_linear if half_size else full_linear
        file_digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        meta = {
            "sha256": file_digest,
            "photo_id": file_digest,
            "visible_size": [1920, 1280],
            "output_size": [arr.shape[1], arr.shape[0]],
            "half_size": half_size,
            "orientation_flip": 0,
        }
        return DecodedPhoto(arr, meta, options, half_size, source)

    monkeypatch.setattr(imaging, "decode_raw", decode)
    hist_calls = 0
    orig_sampled_hist = desktop.sampled_histogram

    def counted_sampled_hist(*args, **kwargs):
        nonlocal hist_calls
        hist_calls += 1
        return orig_sampled_hist(*args, **kwargs)

    monkeypatch.setattr(desktop, "sampled_histogram", counted_sampled_hist)
    import photocoach.adjustments as adj_mod
    render_edit_calls = 0
    orig_adj_render_edit = adj_mod.render_edit

    def counted_render_edit(*args, **kwargs):
        nonlocal render_edit_calls
        render_edit_calls += 1
        return orig_adj_render_edit(*args, **kwargs)

    monkeypatch.setattr(adj_mod, "render_edit", counted_render_edit)
    monkeypatch.setattr(desktop, "render_edit", counted_render_edit)
    import photocoach.preview as prev_mod
    monkeypatch.setattr(prev_mod, "render_edit", counted_render_edit)

    engine = desktop.PreviewEngine()
    _, load_px = engine.load(path)
    assert hist_calls == 0
    assert engine.histogram_reuse_hits == 1
    assert engine.preview_cache_bytes == load_px.nbytes
    assert engine.retained_bytes <= desktop.LINEAR_CACHE_BYTES

    rich = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.35,
        highlights=-0.25,
        shadows=0.30,
        contrast=0.12,
        composition=Composition((0.04, 0.04, 0.96, 0.96), angle=2.5),
        lens_corrections=LensCorrections(distortion=12.0, vignetting_ev=0.3, ca_red=15.0, ca_blue=-10.0),
        spots=(SpotRemoval("sp1", (0.35, 0.45), (0.55, 0.45), radius=0.02),),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.35, edge_aware=True),),
    )
    st0 = EditState(digest, path, "s1", revision=0, base_rendering="natural_v1")
    st1 = replace(st0.with_values(rich), revision=1)

    px_render, _, md_render = engine.render(st1)
    assert hist_calls == 0
    assert engine.histogram_reuse_hits == 2
    assert md_render["display_histogram"]["samples"] <= 512 * 512
    assert len(engine._preview_cache) == 2

    # Coach request after load + render reuses both cached frames with ZERO render_edit calls.
    re_before = render_edit_calls
    hits_before = engine.preview_cache_hits
    req = engine.coach_request(st1, st0, [], "Looks balanced?")
    assert render_edit_calls == re_before
    assert engine.preview_cache_hits == hits_before + 2
    assert max(req.before_preview.shape[:2]) <= 768 and max(req.current_preview.shape[:2]) <= 768
    expected_curr = quantize_srgb(render_photo(engine._small, rich, source_size=(1920, 1280), max_edge=768))
    m_got = measure_preview(req.current_preview)["whole"]
    m_exp = measure_preview(expected_curr)["whole"]
    assert abs(m_got["mean_luminance"] - m_exp["mean_luminance"]) < 0.005
    assert abs(m_got["display_ceiling_fraction"] - m_exp["display_ceiling_fraction"]) < 0.005

    # Goal-only difference still hits both preview and histogram caches.
    st1_goal = replace(st1, goal="Golden twilight")
    _ = engine.render(st1_goal)
    assert engine.histogram_reuse_hits == 3
    re_before = render_edit_calls
    _ = engine.coach_request(st1_goal, st1, [], "With goal?")
    assert render_edit_calls == re_before

    # Baseline / Compare A/B / render_reference / backdrop / overlay MUST stay isolated.
    snap = EditSnapshot("snap1", "Dark", "2026-11-28T00:00:00+00:00", replace(rich, exposure_ev=-1.5))
    baseline_state = replace(st1, compare_baseline=True)
    ab_state = replace(st1, compare_snapshot=snap)
    cache_keys_before = list(engine._preview_cache.keys())
    engine.render(baseline_state)
    engine.render(ab_state)
    engine.render_reference(st1)
    engine.backdrop(baseline_state)
    assert list(engine._preview_cache.keys()) == cache_keys_before

    # Overlays must never contaminate _preview_cache or _histogram_cache.
    from photocoach.gradients import OverlaySpec
    st2 = replace(st1, revision=2, exposure_ev=0.55)
    engine.overlay_spec = OverlaySpec("clipping")
    _, _, md_ov = engine.render(st2)
    engine.overlay_spec = None
    assert "display_overlay" in md_ov
    req_ov = engine.coach_request(st2, st1, [], "No overlay")
    assert req_ov.current_preview.shape == expected_curr.shape

    # Full-frame detail populates _preview_cache & reuses pixels for histogram; partial ROI does not.
    st_det = replace(st2, revision=3, detail=CAMERA_RAW_DETAIL)
    sz = output_size((1920, 1280), st_det.composition)
    fit_req = DetailRequest(1, sz, (0, 0, *sz), step=2, source_size=(1920, 1280))
    hist_calls_before = hist_calls
    engine.detail(st_det, fit_req)
    assert hist_calls == hist_calls_before
    re_before = render_edit_calls
    engine.coach_request(st_det, st2, [], "Detail check")
    assert render_edit_calls == re_before

    st_roi = replace(st_det, revision=4, contrast=0.25)
    partial_req = DetailRequest(2, sz, (200, 150, 700, 550), step=1, source_size=(1920, 1280))
    engine.detail(st_roi, partial_req)
    assert hist_calls == hist_calls_before + 1
    engine.detail(st_roi, DetailRequest(3, sz, (260, 180, 760, 580), step=1, source_size=(1920, 1280)))
    assert hist_calls == hist_calls_before + 1

    # Cold cache with before == state renders at most once (1 render_photo/render_edit pass, 2nd hits).
    engine.clear()
    assert engine.preview_cache_bytes == 0
    assert len(engine._histogram_cache) == 0
    re_cold = render_edit_calls
    req_same = engine.coach_request(st1, st1, [], "Cold same")
    assert render_edit_calls == re_cold + 1
    assert np.array_equal(req_same.before_preview, req_same.current_preview)

    # Source file modification detection still fires even on warm preview cache.
    path.write_bytes(b"modified-raw-bytes")
    with pytest.raises(RuntimeError, match="source changed"):
        engine.coach_request(st1, st1, [], "Tampered")


def test_decoded_cache_and_decode_raw_non_blocking_cancellation_and_eviction(monkeypatch, tmp_path):
    from pathlib import Path
    import sys
    from types import SimpleNamespace
    import photocoach.imaging as imaging
    from photocoach.imaging import DecodedCache, DecodedPhoto, RawOptions, decode_raw

    path = tmp_path / "cancel_test.ARW"
    path.write_bytes(b"synthetic raw bytes")
    other = tmp_path / "other.ARW"
    other.write_bytes(b"other raw bytes")

    # 1. Pre-cancelled DecodedCache.get must not call before_decode, evict entries, or decode.
    arr = np.full((32, 48, 3), 0.25, dtype=np.float32)
    arr.setflags(write=False)
    calls = []

    def fake_decode(source, options, *, half_size, cancel=None):
        calls.append((Path(source).name, options, half_size))
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        return DecodedPhoto(arr, {"sha256": Path(source).name, "half_size": half_size}, options, half_size, Path(source))

    monkeypatch.setattr(imaging, "decode_raw", fake_decode)
    monkeypatch.setattr(imaging, "_DEFAULT_DECODE_RAW", fake_decode)

    cache = DecodedCache(max_entries=2, max_bytes=arr.nbytes * 2)
    warm = cache.get(path)
    before_calls = []
    pre_cancel = threading.Event()
    pre_cancel.set()
    with pytest.raises(CancelledError):
        cache.get(other, before_decode=lambda: before_calls.append(True), cancel=pre_cancel)
    assert before_calls == []
    assert cache.eviction_count == 0
    assert cache.decode_count == 1
    assert cache.get(path) is warm

    # 2. Mid-decode cancellation before insertion preserves warm cache entries.
    mid_cancel = threading.Event()

    def cancel_during_decode(source, options, *, half_size, cancel=None):
        res = fake_decode(source, options, half_size=half_size, cancel=cancel)
        mid_cancel.set()
        return res

    monkeypatch.setattr(imaging, "decode_raw", cancel_during_decode)
    monkeypatch.setattr(imaging, "_DEFAULT_DECODE_RAW", cancel_during_decode)
    decodes_before_cancel = cache.decode_count
    with pytest.raises(CancelledError):
        cache.get(other, cancel=mid_cancel)
    assert cache.decode_count == decodes_before_cancel
    assert cache.eviction_count == 0
    assert cache.retained_bytes == arr.nbytes
    assert cache.get(path) is warm

    # 3. Stress multi-WB / multi-photo eviction never exceeds max_bytes or max_entries.
    monkeypatch.setattr(imaging, "decode_raw", fake_decode)
    monkeypatch.setattr(imaging, "_DEFAULT_DECODE_RAW", fake_decode)
    for i in range(6):
        opt = RawOptions("custom", (1.0 + i * 0.05, 1.0, 1.0))
        cache.get(path if i % 2 == 0 else other, opt, expected_bytes=arr.nbytes)
        assert len(cache._entries) <= cache.max_entries
        assert cache.retained_bytes <= cache.max_bytes

    # 4. Real decode_raw honors cancel between sha256 and rawpy.imread, and after raw.postprocess.
    monkeypatch.undo()
    postprocess_calls = 0
    imread_calls = 0

    class FakeRaw:
        sizes = SimpleNamespace(raw_width=8, raw_height=6, width=8, height=6, flip=0)
        camera_whitebalance = [512.0, 256.0, 384.0, 256.0]
        color_desc = b"RGBG"
        num_colors = 3
        black_level_per_channel = [0, 0, 0, 0]
        white_level = 16383

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            nonlocal postprocess_calls
            postprocess_calls += 1
            cancel_after_post.set()
            return np.zeros((6, 8, 3), dtype=np.uint16)

    def fake_imread(_stream):
        nonlocal imread_calls
        imread_calls += 1
        return FakeRaw()

    monkeypatch.setitem(sys.modules, "rawpy", SimpleNamespace(
        imread=fake_imread,
        libraw_version=(0, 21, 0),
        DemosaicAlgorithm=SimpleNamespace(AHD="AHD"),
        ColorSpace=SimpleNamespace(sRGB="sRGB"),
        HighlightMode=SimpleNamespace(Clip="clip"),
        FBDDNoiseReductionMode=SimpleNamespace(Off="off"),
    ))
    monkeypatch.setattr(imaging, "_shooting_metadata", lambda p: {})

    cancel_pre = threading.Event()
    cancel_pre.set()
    with pytest.raises(CancelledError):
        decode_raw(path, cancel=cancel_pre)
    assert imread_calls == 0

    cancel_mid = threading.Event()
    monkeypatch.setattr(imaging, "sha256_file", lambda p: (cancel_mid.set(), "deadbeef")[1])
    with pytest.raises(CancelledError):
        decode_raw(path, cancel=cancel_mid)
    assert imread_calls == 0
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "rawpy", SimpleNamespace(
        imread=fake_imread,
        libraw_version=(0, 21, 0),
        DemosaicAlgorithm=SimpleNamespace(AHD="AHD"),
        ColorSpace=SimpleNamespace(sRGB="sRGB"),
        HighlightMode=SimpleNamespace(Clip="clip"),
        FBDDNoiseReductionMode=SimpleNamespace(Off="off"),
    ))
    monkeypatch.setattr(imaging, "_shooting_metadata", lambda p: {})

    cancel_after_post = threading.Event()
    with pytest.raises(CancelledError):
        decode_raw(path, cancel=cancel_after_post)
    assert postprocess_calls == 1


def test_round23_box_mean_shift_invariance_and_wide_chunking_bit_exact():
    rng = np.random.default_rng(2301)
    plane = rng.uniform(-0.25, 1.25, (64, 96)).astype(np.float32)
    sc = Scratch()
    for radius in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
        full = _box_mean_plane(plane, radius, scratch=sc)
        if radius == 0:
            _assert_bit_exact_f32(full, plane)
            continue
        sub = plane[6 : 64 - 8, 9 : 96 - 11]
        sub_mean = _box_mean_plane(sub, radius, scratch=sc)
        _assert_bit_exact_f32(
            sub_mean[radius:-radius, radius:-radius],
            full[6 + radius : 64 - 8 - radius, 9 + radius : 96 - 11 - radius],
        )

    wide = rng.uniform(0.0, 1.0, (90, 2113)).astype(np.float32)
    _assert_bit_exact_f32(_sep_conv_3(wide, scratch=sc), _naive_sep_conv_3(wide))
    _assert_bit_exact_f32(_sep_conv_5(wide, scratch=sc), _naive_sep_conv_5(wide))
    wide_mean = _box_mean_plane(wide, 6, scratch=sc)
    wide_ref = _box_mean_plane(wide[:76, :256], 6, scratch=Scratch())
    _assert_bit_exact_f32(wide_mean[:70, :250], wide_ref[:70, :250])

    srgb = rng.uniform(0.05, 0.95, (48, 64, 3)).astype(np.float32)
    out_none = _detail_patch(srgb, CAMERA_RAW_DETAIL, scratch=sc)
    inplace = srgb.copy()
    _detail_patch(inplace, CAMERA_RAW_DETAIL, scratch=sc, out=inplace)
    _assert_bit_exact_f32(inplace, out_none)


def test_round23_guided_mask_constant_bypass_lazy_guide_and_reuse_outputs(monkeypatch):
    import photocoach.gradients as gradients_mod

    rng = np.random.default_rng(2302)
    guide = rng.uniform(0.05, 0.95, (40, 56)).astype(np.float32)
    zeros = np.zeros_like(guide)
    ones = np.ones_like(guide)
    sc = Scratch()

    calls = 0
    real_prepare = gradients_mod._prepare_guided_mask_guide

    def tracked_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(gradients_mod, "_prepare_guided_mask_guide", tracked_prepare)
    _assert_bit_exact_f32(_guided_filter_mask(zeros, guide, scratch=sc), zeros)
    _assert_bit_exact_f32(_guided_filter_mask(ones, guide, scratch=sc), ones)
    assert calls == 0
    with pytest.raises(ValueError, match="luminance guide"):
        _guided_filter_mask(zeros, None, scratch=sc)
    with pytest.raises(ValueError, match="luminance guide"):
        _guided_filter_mask(zeros, np.zeros((4, 4), dtype=np.float32), scratch=sc)

    far_mask = (LinearGradient("far", "Far", (0.0, 0.0), (0.05, 0.05), exposure_ev=0.5, edge_aware=True),)
    geo = RenderGeometry((120, 90), Composition(), (60, 45, 120, 90), (60, 45))
    sub_fields, sub_warmth = local_mask_fields(far_mask, geo, 0.0, 0.0, guide_l=np.ones((45, 60), np.float32), scratch=sc, reuse_outputs=True)
    assert calls == 0
    assert all(float(np.max(np.abs(f))) == 0.0 for f in sub_fields) and sub_warmth is None

    masks = (
        RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.35, warmth=0.2, edge_aware=True, luma_min=0.1, luma_max=0.9),
        BrushMask("b1", "B", strokes=(BrushStroke(((0.2, 0.5), (0.8, 0.5)), radius=0.08, feather=0.5),), exposure_ev=-0.2, edge_aware=True),
    )
    geo2 = RenderGeometry((120, 90), Composition(), (10, 12, 70, 52), (60, 40))
    gl = rng.uniform(0.1, 0.8, (40, 60)).astype(np.float32)
    f_std, w_std = local_mask_fields(masks, geo2, 0.2, -0.2, guide_l=gl, scratch=Scratch(), reuse_outputs=False)
    f_re, w_re = local_mask_fields(masks, geo2, 0.2, -0.2, guide_l=gl, scratch=sc, reuse_outputs=True)
    for a, b in zip(f_std, f_re):
        _assert_bit_exact_f32(b, a)
    assert w_std is not None and w_re is not None
    _assert_bit_exact_f32(w_re, w_std)


def test_round23_subrect_and_out_buffers_bit_exact_and_validation():
    from photocoach.imaging import render_srgb

    rng = np.random.default_rng(2303)
    src_lin = rng.uniform(0.05, 0.9, (120, 160, 3)).astype(np.float32)
    src_lin.setflags(write=False)
    comp = Composition((0.02, 0.02, 0.98, 0.98), angle=3.0)
    comp_w, comp_h = output_size((160, 120), comp)
    full_geo = RenderGeometry((160, 120), comp, (0, 0, comp_w, comp_h), (comp_w, comp_h), 8.0)
    sub_geo = full_geo.subrect(20, 15, 70, 55)
    sc = Scratch()
    gx_f, gy_f = full_geo.source_grid(scratch=sc)
    gx_s, gy_s = sub_geo.source_grid(
        scratch=sc,
        out=(np.empty((40, 50), dtype=np.float64), np.empty((40, 50), dtype=np.float64)),
    )
    np.testing.assert_array_equal(gx_s.view(np.uint64), gx_f[15:55, 20:70].view(np.uint64))
    np.testing.assert_array_equal(gy_s.view(np.uint64), gy_f[15:55, 20:70].view(np.uint64))

    composed = sample_composition(src_lin, comp, distortion=8.0, scratch=sc)
    comp_out = np.empty_like(composed)
    sample_composition(src_lin, comp, distortion=8.0, scratch=sc, out=comp_out)
    _assert_bit_exact_f32(comp_out, composed)
    with pytest.raises(ValueError, match="composition output"):
        sample_composition(src_lin, comp, out=np.empty((1, 1, 3), dtype=np.float32))
    mut_comp_src = rng.uniform(0.05, 0.9, (120, 160, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="composition output"):
        sample_composition(mut_comp_src, comp, out=mut_comp_src[:comp_h, :comp_w])

    # Native slice + non-rotated composition paths with out=
    native_out = np.empty_like(src_lin)
    sample_composition(src_lin, Composition(), out=native_out)
    _assert_bit_exact_f32(native_out, src_lin)

    ca_ref = apply_chromatic_aberration(composed, full_geo, 18.0, -14.0, source_linear=src_lin, scratch=sc)
    ca_out = np.empty_like(composed)
    apply_chromatic_aberration(composed, full_geo, 18.0, -14.0, source_linear=src_lin, scratch=sc, out=ca_out)
    _assert_bit_exact_f32(ca_out, ca_ref)
    with pytest.raises(ValueError, match="chromatic aberration output"):
        apply_chromatic_aberration(composed, full_geo, 18.0, -14.0, source_linear=src_lin, out=composed)
    with pytest.raises(ValueError, match="chromatic aberration output"):
        apply_chromatic_aberration(composed, full_geo, 18.0, -14.0, source_linear=src_lin, out=composed[:])
    with pytest.raises(ValueError, match="chromatic aberration output"):
        mut_src = src_lin.copy()
        apply_chromatic_aberration(composed, full_geo, 18.0, -14.0, source_linear=mut_src, out=mut_src[:comp_h, :comp_w])

    vig_ref = apply_vignetting(composed, full_geo, 0.35, scratch=sc)
    vig_out = np.empty_like(composed)
    apply_vignetting(composed, full_geo, 0.35, scratch=sc, out=vig_out)
    _assert_bit_exact_f32(vig_out, vig_ref)
    with pytest.raises(ValueError, match="vignetting output"):
        apply_vignetting(composed, full_geo, 0.35, out=np.empty((2, 2, 3), dtype=np.float32))
    shift_buf = np.empty((comp_h + 2, comp_w, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="vignetting output"):
        apply_vignetting(shift_buf[:-2], full_geo, 0.35, out=shift_buf[2:])

    wide_srgb_in = rng.uniform(0.05, 0.85, (10, 2100, 3)).astype(np.float32)
    srgb_ref = render_srgb(wide_srgb_in, 0.25, highlights=-0.2, shadows=0.3, base_rendering="natural_v1")
    srgb_out = np.empty_like(wide_srgb_in)
    render_srgb(wide_srgb_in, 0.25, highlights=-0.2, shadows=0.3, base_rendering="natural_v1", out=srgb_out)
    _assert_bit_exact_f32(srgb_out, srgb_ref)
    with pytest.raises(ValueError, match="sRGB output"):
        render_srgb(wide_srgb_in, 0.0, out=np.empty((10, 2100, 3), dtype=np.uint8))
    srgb_shift = np.empty((12, 2100, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="sRGB output"):
        render_srgb(srgb_shift[:-2], 0.0, out=srgb_shift[2:])


def test_round23_color_mixer_wide_chunking_and_render_edit_valid_rect_parity():
    from photocoach.color_mixer import apply_color_mixer

    rng = np.random.default_rng(2304)
    wide = rng.uniform(0.05, 0.95, (20, 2100, 3)).astype(np.float32)
    mixer = ColorMixer().with_value(0, 1, 20).with_value(5, 2, -15)
    got_wide = wide.copy()
    apply_color_mixer(got_wide, mixer, scratch=Scratch())
    ref_rows = []
    for row in range(wide.shape[0]):
        row_arr = wide[row : row + 1].copy()
        apply_color_mixer(row_arr, mixer, scratch=Scratch())
        ref_rows.append(row_arr[0])
    ref_narrow = np.stack(ref_rows, axis=0)
    _assert_bit_exact_f32(got_wide, ref_narrow)

    src_lin = rng.uniform(0.05, 0.85, (180, 220, 3)).astype(np.float32)
    src_lin.setflags(write=False)
    comp = Composition((0.02, 0.02, 0.98, 0.98), angle=2.0)
    ow, oh = output_size((220, 180), comp)
    vals = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.2,
        highlights=-0.2,
        shadows=0.25,
        whites=0.1,
        blacks=-0.05,
        contrast=0.1,
        saturation=1.1,
        vibrance=0.15,
        rgb_curve=((0.0, 0.0), (0.3, 0.28), (0.7, 0.76), (1.0, 1.0)),
        color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.2, 0.0)),
        color_mixer=mixer,
        composition=comp,
        lens_corrections=LensCorrections(distortion=6.0, vignetting_ev=0.3, ca_red=12.0, ca_blue=-10.0),
        spots=(SpotRemoval("s1", (0.4, 0.4), (0.6, 0.6), radius=0.03),),
        local_gradients=(RadialGradient("r1", "R", (0.25, 0.25), (0.75, 0.75), exposure_ev=0.3, edge_aware=True),),
        detail=CAMERA_RAW_DETAIL,
    )
    full_geo = RenderGeometry((220, 180), comp, (0, 0, ow, oh), (ow, oh), vals.lens_corrections.distortion)
    composed = sample_composition(src_lin, comp, distortion=vals.lens_corrections.distortion)
    ref_full = render_edit(composed, vals, geometry=full_geo, source_linear=src_lin, scratch=Scratch())

    v_rect = (24, 30, ow - 24, oh - 30)
    out_buf = np.empty((v_rect[3] - v_rect[1], v_rect[2] - v_rect[0], 3), dtype=np.float32)
    got_valid = render_edit(
        composed, vals, geometry=full_geo, source_linear=src_lin, scratch=Scratch(), valid_rect=v_rect, out=out_buf
    )
    assert got_valid is out_buf
    _assert_bit_exact_f32(got_valid, ref_full[v_rect[1] : v_rect[3], v_rect[0] : v_rect[2]])
    with pytest.raises(ValueError, match="valid_rect"):
        render_edit(composed, vals, geometry=full_geo, source_linear=src_lin, valid_rect=(0, 0, ow + 1, oh))
    with pytest.raises(ValueError, match="render output buffer"):
        render_edit(composed, vals, geometry=full_geo, source_linear=src_lin, out=np.empty((1, 1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="render output buffer"):
        render_edit(composed, vals, geometry=full_geo, source_linear=src_lin, out=composed)
    mut_lin_src = src_lin.copy()
    with pytest.raises(ValueError, match="render output buffer"):
        render_edit(composed, vals, geometry=full_geo, source_linear=mut_lin_src, out=mut_lin_src[:oh, :ow])


@pytest.mark.parametrize("step", [1, 2, 3, 5])
def test_round23_preview_sliding_window_and_monkeypatch_compat(monkeypatch, step):
    import photocoach.preview as preview_mod

    rng = np.random.default_rng(2305)
    # Height divisible by 1, 2, 3, 5 guarantees identical BOX reduction grid across strip boundaries.
    lin = rng.uniform(0.05, 0.85, (660, 960, 3)).astype(np.float32)
    lin.setflags(write=False)
    vals = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.15,
        lens_corrections=LensCorrections(distortion=6.0, vignetting_ev=0.25, ca_red=12.0, ca_blue=-8.0),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, edge_aware=True),),
        detail=DetailControls(sharpening=35.0, masking=20.0, luminance_nr=25.0, chroma_nr=30.0),
    )
    req = DetailRequest(1, (960, 660), (0, 0, 960, 660), step=step)
    s1 = render_region(lin, vals, req, workers=1)
    s4 = render_region(lin, vals, req, workers=4)
    np.testing.assert_array_equal(s1, s4)

    # Monkeypatched render_edit without valid_rect / out signature remains compatible.
    seen_calls = 0

    def legacy_render_edit(linear_rgb, edit_values, *, cancel=None, timer=None, scratch=None, geometry=None, source_linear=None):
        nonlocal seen_calls
        seen_calls += 1
        return preview_mod._DEFAULT_RENDER_EDIT(
            linear_rgb, edit_values, cancel=cancel, timer=timer, scratch=scratch, geometry=geometry, source_linear=source_linear
        )

    monkeypatch.setattr(preview_mod, "render_edit", legacy_render_edit)
    patched = render_region(lin, vals, DetailRequest(2, (960, 660), (0, 0, 960, 660), step=step), workers=2)
    np.testing.assert_array_equal(patched, s1)
    assert seen_calls >= 1

    monkeypatch.undo()
    cancel_ev = threading.Event()
    calls_before_cancel = 0

    def cancelling_edit(*args, **kwargs):
        nonlocal calls_before_cancel
        calls_before_cancel += 1
        cancel_ev.set()
        raise CancelledError()

    monkeypatch.setattr(preview_mod, "render_edit", cancelling_edit)
    with pytest.raises(CancelledError):
        render_region(lin, vals, DetailRequest(3, (960, 660), (0, 0, 960, 660), step=1), cancel=cancel_ev, workers=4)
    assert calls_before_cancel >= 1


def test_round27_parallel_render_photo_parity_validation_cancel_and_nested_deadlock_guard(monkeypatch):
    import photocoach.adjustments as adj_mod
    import photocoach.scratch as scratch_mod
    from photocoach.scratch import STRIP_POOL, in_strip_worker, resolve_strip_workers

    for bad_w in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValueError, match="Worker count"):
            resolve_strip_workers(bad_w)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Worker count"):
            render_photo(np.zeros((8, 8, 3), dtype=np.float32), EditValues(), workers=bad_w)  # type: ignore[arg-type]

    rng = np.random.default_rng(2702)
    yy, xx = np.mgrid[0:640, 0:900].astype(np.float32)
    base = 0.18 + 0.36 * (0.5 + 0.5 * np.sin(xx * 0.04) * np.cos(yy * 0.03))
    linear = np.clip(
        np.stack([base * 1.06, base, base * 0.94], axis=-1)
        + rng.normal(0.0, 0.015, (640, 900, 3)).astype(np.float32),
        0.02,
        0.92,
    ).astype(np.float32)
    linear.setflags(write=False)

    mixer = ColorMixer((
        (12.0, 20.0, -10.0), (-8.0, 15.0, 10.0), (5.0, -15.0, 20.0), (-10.0, 25.0, -15.0),
        (15.0, -20.0, 5.0), (-12.0, 30.0, -20.0), (8.0, -10.0, 15.0), (-5.0, 10.0, -5.0),
    ))
    common_kwargs = dict(
        base_rendering="natural_v1",
        exposure_ev=0.2,
        highlights=-0.2,
        shadows=0.25,
        whites=0.1,
        blacks=-0.08,
        contrast=0.12,
        saturation=1.1,
        vibrance=0.22,
        rgb_curve=((0.0, 0.0), (0.35, 0.30), (0.72, 0.78), (1.0, 1.0)),
        color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.25, -0.04), highlights=ColorWheel(40.0, 0.2, 0.04)),
        color_mixer=mixer,
        lens_corrections=LensCorrections(distortion=0.0, vignetting_ev=0.35, ca_red=18.0, ca_blue=-14.0),
        spots=(SpotRemoval("s1", (0.35, 0.45), (0.55, 0.45), radius=0.025),),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, edge_aware=True),),
        detail=CAMERA_RAW_DETAIL,
    )
    vals_id = EditValues(**common_kwargs)
    vals_comp = EditValues(
        **{
            **common_kwargs,
            "composition": Composition((0.03, 0.03, 0.97, 0.97), angle=2.25),
            "lens_corrections": LensCorrections(distortion=12.0, vignetting_ev=0.35, ca_red=18.0, ca_blue=-14.0),
        }
    )

    for label, vals in (("identity_comp", vals_id), ("transformed_comp", vals_comp)):
        out1 = render_photo(linear, vals, workers=1)
        out4 = render_photo(linear, vals, workers=4)
        _assert_bit_exact_f32(out4, out1)
        sz = output_size((900, 640), vals.composition)
        np.testing.assert_array_equal(
            quantize_srgb(out4, bits=8),
            render_region(linear, vals, DetailRequest(1, sz, (0, 0, *sz), step=1), workers=4),
        )
        if label == "identity_comp":
            unchunked = render_edit(
                linear,
                vals,
                geometry=RenderGeometry.full((900, 640), Composition(), (900, 640)),
                source_linear=linear,
            )
            np.testing.assert_array_equal(quantize_srgb(out4, bits=8), quantize_srgb(unchunked, bits=8))
            np.testing.assert_array_equal(quantize_srgb(out4, bits=16), quantize_srgb(unchunked, bits=16))

    # Pre-set cancellation raises without rendering; mid-flight cancellation aborts cleanly.
    pre_cancel = threading.Event()
    pre_cancel.set()
    with pytest.raises(CancelledError):
        render_photo(linear, vals_id, cancel=pre_cancel, workers=4)

    mid_cancel = threading.Event()
    mid_calls = 0

    def cancel_after_strip(lin_blk, edit_vals, *, cancel=None, **kwargs):
        nonlocal mid_calls
        mid_calls += 1
        out_blk = adj_mod._DEFAULT_RENDER_EDIT(lin_blk, edit_vals, cancel=cancel, **kwargs)
        mid_cancel.set()
        return out_blk

    monkeypatch.setattr(adj_mod, "render_edit", cancel_after_strip)
    with pytest.raises(CancelledError):
        render_photo(linear, vals_id, cancel=mid_cancel, workers=1)
    assert mid_calls == 1
    monkeypatch.undo()

    # Monkeypatched legacy render_edit (without valid_rect/out) + partial submit failure joining started strip.
    legacy_calls = 0

    def legacy_render_edit(lin_blk, edit_vals, *, cancel=None, timer=None, scratch=None, geometry=None, source_linear=None):
        nonlocal legacy_calls
        legacy_calls += 1
        return adj_mod._DEFAULT_RENDER_EDIT(
            lin_blk, edit_vals, cancel=cancel, timer=timer, scratch=scratch, geometry=geometry, source_linear=source_linear
        )

    monkeypatch.setattr(adj_mod, "render_edit", legacy_render_edit)
    patched = render_photo(linear, vals_id, workers=4)
    _assert_bit_exact_f32(patched, render_photo(linear, vals_id, workers=1))
    assert legacy_calls >= 3
    monkeypatch.undo()

    if scratch_mod.STRIP_WORKERS >= 2:
        started, finished = threading.Event(), threading.Event()
        import time as _time

        def slow_edit(lin_blk, edit_vals, **kwargs):
            started.set()
            _time.sleep(0.03)
            finished.set()
            return adj_mod._DEFAULT_RENDER_EDIT(lin_blk, edit_vals, **kwargs)

        monkeypatch.setattr(adj_mod, "render_edit", slow_edit)
        orig_submit = scratch_mod.STRIP_POOL.submit
        submits = 0

        def fail_second_submit(*args, **kwargs):
            nonlocal submits
            submits += 1
            if submits == 2:
                assert started.wait(2.0)
                raise RuntimeError("simulated render_photo submit failure")
            return orig_submit(*args, **kwargs)

        monkeypatch.setattr(scratch_mod.STRIP_POOL, "submit", fail_second_submit)
        with pytest.raises(RuntimeError, match="simulated render_photo submit failure"):
            render_photo(linear, vals_id, workers=4)
        assert finished.is_set()
        monkeypatch.undo()

    # Nested execution inside STRIP_POOL must stay serial via in_strip_worker() without deadlocking.
    from photocoach.imaging import apply_output_sharpening, resize_srgb_export

    assert in_strip_worker() is False

    def nested_check():
        with scratch_mod.strip_worker_scope():
            assert in_strip_worker() is True
            rp = render_photo(linear, vals_id)
            sz = output_size((900, 640), vals_id.composition)
            rr = render_region(linear, vals_id, DetailRequest(9, sz, (0, 0, *sz), step=2))
            q8 = quantize_srgb(rp, bits=8)
            rs = resize_srgb_export(rp, (450, 320))
            sh = apply_output_sharpening(rp, "screen")
            return rp.shape, rr.shape, q8.shape, rs.shape, sh.shape

    shapes = STRIP_POOL.submit(nested_check).result(timeout=15.0)
    assert shapes == ((640, 900, 3), (320, 450, 3), (640, 900, 3), (320, 450, 3), (640, 900, 3))
    assert in_strip_worker() is False


def test_round27_imaging_oetf_quantize_resize_and_sharpen_parallel_bit_exact():
    from photocoach.imaging import (
        _SRGB_LINEAR_CUTOFF,
        apply_output_sharpening,
        quantize_srgb,
        render_srgb,
        resize_srgb_export,
    )
    from reference_pipeline import reference_render_srgb

    rng = np.random.default_rng(2703)
    # Exact float32 OETF cutoff + neighbor probes across all-low, all-high, and mixed blocks.
    cutoff = _SRGB_LINEAR_CUTOFF
    probes = np.array(
        [
            0.0,
            np.nextafter(cutoff, np.float32(0.0)),
            cutoff,
            np.nextafter(cutoff, np.float32(1.0)),
            0.05,
            0.95,
        ],
        dtype=np.float32,
    )
    mix_blk = np.broadcast_to(probes[None, :, None], (20, len(probes), 3)).copy()
    low_blk = np.full((20, 12, 3), cutoff, dtype=np.float32)
    high_blk = np.full((20, 12, 3), np.nextafter(cutoff, np.float32(1.0)), dtype=np.float32)
    sc = Scratch()
    for blk in (low_blk, high_blk, mix_blk):
        _assert_bit_exact_f32(render_srgb(blk, 0.0, scratch=sc), reference_render_srgb(blk, 0.0))

    # quantize_srgb out= validation, alias guard, and >=1M px parallel vs serial parity.
    big = rng.uniform(-0.02, 1.02, (800, 1300, 3)).astype(np.float32)
    for bits in (8, 16):
        q1 = quantize_srgb(big, bits=bits, workers=1)
        q4 = quantize_srgb(big, bits=bits, workers=4)
        np.testing.assert_array_equal(q4, q1)
        q_out = np.empty_like(q1)
        ret = quantize_srgb(big, bits=bits, out=q_out, workers=4)
        assert ret is q_out
        np.testing.assert_array_equal(q_out, q1)

    q_f64_1 = quantize_srgb(big[:200].astype(np.float64), bits=16, workers=1)
    q_f64_4 = quantize_srgb(big.astype(np.float64), bits=16, workers=4)[:200]
    np.testing.assert_array_equal(q_f64_4, q_f64_1)

    with pytest.raises(ValueError, match="quantized sRGB output"):
        quantize_srgb(big[:10, :10], bits=8, out=np.empty((10, 10, 3), dtype=np.uint16))
    with pytest.raises(ValueError, match="quantized sRGB output"):
        quantize_srgb(big[:10, :10], bits=8, out=big[:10, :10])
    ro_out = np.empty((10, 10, 3), dtype=np.uint8)
    ro_out.setflags(write=False)
    with pytest.raises(ValueError, match="quantized sRGB output"):
        quantize_srgb(big[:10, :10], bits=8, out=ro_out)
    bad_nan = big.copy()
    bad_nan[750, 1000, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize_srgb(bad_nan, bits=8, workers=4)
    for bad_w in (0, True):
        with pytest.raises(ValueError, match="Worker count"):
            quantize_srgb(big[:10, :10], bits=8, workers=bad_w)
        with pytest.raises(ValueError, match="Worker count"):
            resize_srgb_export(big[:10, :10], (5, 5), workers=bad_w)
        with pytest.raises(ValueError, match="Worker count"):
            apply_output_sharpening(big[:10, :10], "screen", workers=bad_w)

    # resize_srgb_export & apply_output_sharpening workers=1 vs workers=4 0-ULP bit-exact parity.
    srgb_big = np.clip(big, 0.0, 1.0)
    srgb_big.setflags(write=False)
    _assert_bit_exact_f32(
        resize_srgb_export(srgb_big, (650, 400), workers=4),
        resize_srgb_export(srgb_big, (650, 400), workers=1),
    )
    for preset in ("screen", "print"):
        sh1 = apply_output_sharpening(srgb_big, preset, workers=1)
        sh4 = apply_output_sharpening(srgb_big, preset, workers=4)
        _assert_bit_exact_f32(sh4, sh1)
        mutable = srgb_big.copy()
        sh_ip = apply_output_sharpening(mutable, preset, in_place=True, workers=4)
        assert sh_ip is mutable
        _assert_bit_exact_f32(sh_ip, sh1)


def test_round34_tiled_color_grading_curve_tone_memory_and_strip_roi_parity():
    from photocoach.adjustments import _tone_block, apply_rgb_curve
    from photocoach.color_grading import apply_color_grading
    from photocoach.render_timing import StageTimer

    rng = np.random.default_rng(3412)
    # 1. Bounded memory under tracemalloc for large tiled apply_color_grading & _tone_block (no full-frame planes).
    large = rng.uniform(0.05, 0.95, (600, 1600, 3)).astype(np.float32)  # 2.88M floats per plane (~11 MiB/plane)
    grading = ColorGrading(
        shadows=ColorWheel(215.0, 0.4, -0.05),
        midtones=ColorWheel(38.0, 0.25, 0.04),
        highlights=ColorWheel(42.0, 0.35, 0.05),
        blend=0.55,
        balance=0.15,
    )
    tracemalloc.start()
    apply_color_grading(large, grading, scratch=Scratch(), in_place=True)
    _, cg_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert cg_peak < 16 * 1024 * 1024

    vals_tb = EditValues(whites=0.45, blacks=-0.35, contrast=0.15, saturation=1.1, vibrance=0.35)
    tracemalloc.start()
    _tone_block(large, vals_tb, scratch=Scratch())
    _, tb_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert tb_peak < 8 * 1024 * 1024

    curve16 = tuple((i / 15.0, min(1.0, max(0.0, (i / 15.0) ** 0.85))) for i in range(16))
    crv_sc = Scratch()
    apply_rgb_curve(large[:400], curve16, scratch=crv_sc, clamped=True)
    assert crv_sc.nbytes < 4 * 1024 * 1024

    # Bounded tracemalloc on render_srgb (with local_fields + warmth + natural_v1), apply_base_rendering, and fallback apply_rgb_curve.
    from photocoach.imaging import apply_base_rendering, render_srgb
    lin_mem = rng.uniform(0.001, 1.2, (600, 1600, 3)).astype(np.float32)
    f_mem = rng.uniform(-0.3, 0.5, (600, 1600)).astype(np.float32)
    tracemalloc.start()
    render_srgb(lin_mem, 0.2, highlights=-0.1, shadows=0.2, local_fields=(f_mem, f_mem, f_mem), local_warmth=f_mem, base_rendering="natural_v1", scratch=Scratch())
    _, srgb_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert srgb_peak < 18 * 1024 * 1024

    tracemalloc.start()
    apply_base_rendering(lin_mem[:400].copy(), "natural_v1", Scratch())
    _, base_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert base_peak < 14 * 1024 * 1024

    steep_curve = ((0.0, 0.0), (0.5, 0.2), (0.50001, 0.9), (1.0, 1.0))
    tracemalloc.start()
    apply_rgb_curve(large[:400].copy(), steep_curve, scratch=Scratch(), clamped=False)
    _, interp_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert interp_peak < 12 * 1024 * 1024

    # 2. Full-stack 16-pt curve + ColorGrading + Whites/Blacks + Vibrance + natural_v1 strip/ROI/parallel parity.
    yy, xx = np.mgrid[0:620, 0:880].astype(np.float32)
    base = 0.05 + 0.7 * (0.5 + 0.5 * np.sin(xx * 0.02) * np.cos(yy * 0.02))
    lin = np.clip(
        np.stack([base * 1.05, base, base * 0.95], axis=-1)
        + rng.normal(0.0, 0.015, (620, 880, 3)).astype(np.float32),
        0.001,
        1.1,
    ).astype(np.float32)
    lin.setflags(write=False)

    full_vals = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.25,
        highlights=-0.2,
        shadows=0.25,
        whites=0.15,
        blacks=-0.12,
        contrast=0.12,
        saturation=1.1,
        vibrance=0.25,
        rgb_curve=curve16,
        color_grading=grading,
        color_mixer=ColorMixer().with_value(0, 1, 20).with_value(5, 2, -15),
        composition=Composition((0.03, 0.03, 0.97, 0.97), angle=2.0),
        lens_corrections=LensCorrections(distortion=10.0, vignetting_ev=0.3, ca_red=15.0, ca_blue=-12.0),
        spots=(SpotRemoval("sp1", (0.35, 0.45), (0.55, 0.45), radius=0.025),),
        local_gradients=(RadialGradient("r1", "R", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.3, warmth=0.2, edge_aware=True),),
        detail=CAMERA_RAW_DETAIL,
    )
    timer = StageTimer()
    rp1 = render_photo(lin, full_vals, workers=1, timer=timer)
    rp4 = render_photo(lin, full_vals, workers=4)
    _assert_bit_exact_f32(rp4, rp1)
    assert {"tones", "color_grading", "hsl", "curve"} <= set(timer.milliseconds())

    sz = output_size((880, 620), full_vals.composition)
    full_u8 = quantize_srgb(rp4, bits=8)
    for step in (1, 2, 4):
        rr1 = render_region(lin, full_vals, DetailRequest(1, sz, (0, 0, *sz), step=step), workers=1)
        rr4 = render_region(lin, full_vals, DetailRequest(2, sz, (0, 0, *sz), step=step), workers=4)
        np.testing.assert_array_equal(rr4, rr1)
        if step == 1:
            np.testing.assert_array_equal(rr4, full_u8)
    roi = (48, 96, sz[0] - 40, sz[1] - 48)
    roi_u8 = render_region(lin, full_vals, DetailRequest(3, sz, roi, step=1), workers=4)
    np.testing.assert_array_equal(roi_u8, full_u8[roi[1] : roi[3], roi[0] : roi[2]])


def test_round40_scratch_stage_detail_composition_parallel_and_parity(monkeypatch):
    from concurrent.futures import CancelledError
    import threading
    import photocoach.composition as comp_mod
    import photocoach.detail as detail_mod
    import photocoach.lens as lens_mod
    import photocoach.preview as prev_mod
    from photocoach.detail_cache import DetailGeometryCache
    from photocoach.gradients import RenderGeometry
    from photocoach.lens import LensCorrections, map_to_source
    from photocoach.scratch import (
        Scratch,
        ScratchPool,
        _MAX_FREE_BUFFERS,
        _MAX_FREE_BYTES,
        _MIN_RECYCLE_BYTES,
        strip_worker_scope,
    )

    # 1. Scratch.stage(): nested ownership, grown-key preservation, pool caps & alignment
    sc = Scratch()
    keep = sc.get("keep", (64, 64), np.float32)  # 16 KiB >= _MIN_RECYCLE_BYTES
    keep.fill(1.0)
    with sc.stage():
        outer_tmp = sc.get("outer_tmp", (128, 64), np.float32)
        outer_tmp.fill(2.0)
        grown_keep = sc.get("keep", (128, 64), np.float32)
        grown_keep.fill(3.0)
        assert ("keep", np.dtype(np.float32)) in sc._buffers
        with sc.stage():
            inner_tmp = sc.get("inner_tmp", (96, 64), np.float32)
            inner_tmp.fill(4.0)
            small_tmp = sc.get("small_tmp", (16, 16), np.float32)  # 1024 B < _MIN_RECYCLE_BYTES
            assert ("inner_tmp", np.dtype(np.float32)) in sc._buffers
        assert ("inner_tmp", np.dtype(np.float32)) not in sc._buffers
        assert ("small_tmp", np.dtype(np.float32)) not in sc._buffers
        assert ("outer_tmp", np.dtype(np.float32)) in sc._buffers
        assert len(sc._free) == 1 and sc._free[0].nbytes == 96 * 64 * 4
    assert ("outer_tmp", np.dtype(np.float32)) not in sc._buffers
    assert len(sc._free) == 2
    assert ("keep", np.dtype(np.float32)) in sc._buffers
    assert sc._buffers[("keep", np.dtype(np.float32))].size == 128 * 64
    assert np.all(sc.get("keep", (128, 64), np.float32) == 3.0)
    # Reuse best-fit from _free without unbounded growth, keeping 8-byte (int64) alignment
    nbytes_before_reuse = sc.nbytes
    with sc.stage():
        reused = sc.get("reused_tmp", (64, 64), np.float32)
        assert reused.ctypes.data % 8 == 0
    assert sc.nbytes <= nbytes_before_reuse
    # Cap enforcement (> _MAX_FREE_BUFFERS and > _MAX_FREE_BYTES)
    sc_cap = Scratch()
    for i in range(_MAX_FREE_BUFFERS + 12):
        with sc_cap.stage():
            sc_cap.get(f"blk_{i}", (128, 128), np.float32)  # 64 KiB each
    assert len(sc_cap._free) <= _MAX_FREE_BUFFERS
    assert sc_cap._free_bytes <= _MAX_FREE_BYTES
    assert sc_cap._free_bytes >= _MIN_RECYCLE_BYTES

    # 2. sample_composition parallel vs serial 0-ULP parity, validation & cancel
    rng = np.random.default_rng(4040)
    src = rng.uniform(0.02, 0.95, (720, 960, 3)).astype(np.float32)
    src.setflags(write=False)
    for comp_case, dist_case in (
        (Composition((0.05, 0.05, 0.95, 0.95), angle=2.5), 12.0),
        (Composition((0.06, 0.04, 0.94, 0.96), angle=0.0), 0.0),
    ):
        par = sample_composition(
            src, comp_case, source_size=(960, 720), target_size=(640, 480), distortion=dist_case, workers=4
        )
        ser1 = sample_composition(
            src, comp_case, source_size=(960, 720), target_size=(640, 480), distortion=dist_case, workers=1
        )
        with strip_worker_scope():
            ser_nested = sample_composition(
                src, comp_case, source_size=(960, 720), target_size=(640, 480), distortion=dist_case, workers=4
            )
        out_buf = np.empty_like(par)
        ret_out = sample_composition(
            src, comp_case, source_size=(960, 720), target_size=(640, 480), distortion=dist_case, out=out_buf, workers=4
        )
        assert ret_out is out_buf
        np.testing.assert_array_equal(par.view(np.uint32), ser1.view(np.uint32))
        np.testing.assert_array_equal(par.view(np.uint32), ser_nested.view(np.uint32))
        np.testing.assert_array_equal(out_buf.view(np.uint32), ser1.view(np.uint32))

    for bad_w in (0, -2, True):
        with pytest.raises(ValueError, match="positive integer"):
            sample_composition(src, Composition(), target_size=(120, 90), workers=bad_w)
    ev_pre = threading.Event()
    ev_pre.set()
    with pytest.raises(CancelledError):
        sample_composition(src, Composition(), target_size=(640, 480), cancel=ev_pre, workers=4)

    class _AfterOneCheck:
        def __init__(self, limit: int = 2) -> None:
            self.calls = 0
            self.limit = limit
            self._lock = threading.Lock()

        def is_set(self) -> bool:
            with self._lock:
                self.calls += 1
                return self.calls > self.limit

    for cancel_w in (1, 4):
        with pytest.raises(CancelledError):
            sample_composition(
                src, Composition((0.05, 0.05, 0.95, 0.95), angle=2.0),
                target_size=(640, 480), distortion=10.0, cancel=_AfterOneCheck(), workers=cancel_w,
            )

    # 3. DetailGeometryCache.region direct parallel build + monkeypatch fallback + cancel
    gc = DetailGeometryCache()
    comp_rot = Composition((0.03, 0.03, 0.97, 0.97), angle=2.0)
    rect_big = (80, 60, 620, 600)  # 540x540 >= 250k px
    got_gc = gc.region(src, "r40_gc", comp_rot, rect_big, max_bytes=16 * 1024 * 1024, reserve=lambda _: None, distortion=8.0)
    ref_gc = sample_composition(src, comp_rot, rect=rect_big, distortion=8.0, workers=1)
    np.testing.assert_array_equal(got_gc.view(np.uint32), ref_gc.view(np.uint32))
    with pytest.raises(CancelledError):
        DetailGeometryCache().region(
            src, "r40_gc_c", comp_rot, rect_big, max_bytes=16 * 1024 * 1024, reserve=lambda _: None, cancel=ev_pre
        )
    # Monkeypatch fallback triggers 128-row strip loop cleanly
    import photocoach.detail_cache as dc_mod
    orig_sc = dc_mod.sample_composition
    calls_mp: list[tuple[float, float, float, float]] = []

    def _wrapped_sc(linear, composition, *, rect=None, distortion=0.0, out=None, scratch=None, cancel=None, **kw):
        if rect is not None:
            calls_mp.append(rect)
        return orig_sc(linear, composition, rect=rect, distortion=distortion, out=out, scratch=scratch, cancel=cancel, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(dc_mod, "sample_composition", _wrapped_sc)
        gc_mp = DetailGeometryCache().region(src, "r40_mp", comp_rot, rect_big, max_bytes=16 * 1024 * 1024, reserve=lambda _: None, distortion=8.0)
    assert len(calls_mp) >= 2 and all((r[3] - r[1]) <= 128 for r in calls_mp)
    np.testing.assert_array_equal(gc_mp.view(np.uint32), ref_gc.view(np.uint32))

    # 4. Wide-chunked _detail_patch & _guided_filter_pair 0-ULP parity + degenerate shapes
    wide_patch = rng.uniform(0.05, 0.95, (260, 2200, 3)).astype(np.float32)  # 572,000 px > _DETAIL_WIDE_CHUNK_PX
    sharp_mask = DetailControls(sharpening=40.0, masking=10.0)
    heavy = DetailControls(60.0, 45.0, 55.0, 50.0)
    g_lum = rng.uniform(0.05, 0.95, (260, 2200)).astype(np.float32)
    s1 = rng.uniform(0.05, 0.95, (260, 2200)).astype(np.float32)
    s2 = rng.uniform(0.05, 0.95, (260, 2200)).astype(np.float32)
    eps_2d = rng.uniform(0.002, 0.05, (260, 2200)).astype(np.float32)
    eps_1d_row = rng.uniform(0.002, 0.05, (1, 2200)).astype(np.float32)

    orig_wide_px = detail_mod._DETAIL_WIDE_CHUNK_PX
    orig_blk_px = detail_mod._DETAIL_BLOCK_PX
    refs_dp = {}
    try:
        detail_mod._DETAIL_WIDE_CHUNK_PX = 10_000_000
        detail_mod._DETAIL_BLOCK_PX = 10_000_000
        for name, d_c in (("sharp_mask", sharp_mask), ("cam_raw", CAMERA_RAW_DETAIL), ("heavy", heavy)):
            refs_dp[name] = _detail_patch(wide_patch, d_c, scratch=Scratch())
        ref_gf_sc = _guided_filter_pair(g_lum, s1, s2, 6, 0.01, scratch=Scratch())
        ref_gf_2d = _guided_filter_pair(g_lum, s1, None, 6, eps_2d, scratch=Scratch())
        ref_gf_row = _guided_filter_pair(g_lum, s1, None, 6, eps_1d_row, scratch=Scratch())
    finally:
        detail_mod._DETAIL_WIDE_CHUNK_PX = orig_wide_px
        detail_mod._DETAIL_BLOCK_PX = orig_blk_px

    for name, d_c in (("sharp_mask", sharp_mask), ("cam_raw", CAMERA_RAW_DETAIL), ("heavy", heavy)):
        got_none = _detail_patch(wide_patch, d_c, scratch=Scratch())
        got_inplace = wide_patch.copy()
        _detail_patch(got_inplace, d_c, scratch=Scratch(), out=got_inplace)
        np.testing.assert_array_equal(got_none.view(np.uint32), refs_dp[name].view(np.uint32))
        np.testing.assert_array_equal(got_inplace.view(np.uint32), refs_dp[name].view(np.uint32))

    got_gf_sc = _guided_filter_pair(g_lum, s1, s2, 6, 0.01, scratch=Scratch())
    got_gf_2d = _guided_filter_pair(g_lum, s1, None, 6, eps_2d, scratch=Scratch())
    got_gf_row = _guided_filter_pair(g_lum, s1, None, 6, eps_1d_row, scratch=Scratch())
    np.testing.assert_array_equal(got_gf_sc[0].view(np.uint32), ref_gf_sc[0].view(np.uint32))
    np.testing.assert_array_equal(got_gf_sc[1].view(np.uint32), ref_gf_sc[1].view(np.uint32))
    np.testing.assert_array_equal(got_gf_2d[0].view(np.uint32), ref_gf_2d[0].view(np.uint32))
    np.testing.assert_array_equal(got_gf_row[0].view(np.uint32), ref_gf_row[0].view(np.uint32))

    for deg_shape in ((1, 20, 3), (20, 1, 3)):
        deg = rng.uniform(0.05, 0.95, deg_shape).astype(np.float32)
        out_deg = _detail_patch(deg, heavy, scratch=Scratch())
        assert out_deg.shape == deg_shape and np.all(np.isfinite(out_deg))
    # Shallow ultra-wide (hh < 32 and hh * ww > _DETAIL_WIDE_CHUNK_PX): bh must not inflate above hh.
    shallow_wide = rng.uniform(0.05, 0.95, (1, 600_000, 3)).astype(np.float32)
    sc_shallow = Scratch()
    out_shallow = _detail_patch(shallow_wide, heavy, scratch=sc_shallow)
    assert out_shallow.shape == shallow_wide.shape and np.all(np.isfinite(out_shallow))
    assert max(arr.size for arr in sc_shallow._buffers.values()) <= 15 * 600_000
    assert sc_shallow.nbytes < 200 * 1024 * 1024

    # 5. apply_detail parallel vs serial vs _detail_patch 0-ULP parity, cancel & read-only guard
    ad_src = rng.uniform(0.05, 0.95, (1024, 600, 3)).astype(np.float32)  # >= 500k px & > 256+40 rows
    ad_ref = _detail_patch(ad_src, CAMERA_RAW_DETAIL, scratch=Scratch())
    ad_par = apply_detail(ad_src.copy(), CAMERA_RAW_DETAIL, workers=4)
    ad_ser = apply_detail(ad_src.copy(), CAMERA_RAW_DETAIL, workers=1)
    with strip_worker_scope():
        ad_nested = apply_detail(ad_src.copy(), CAMERA_RAW_DETAIL, workers=4)
    np.testing.assert_array_equal(ad_par.view(np.uint32), ad_ref.view(np.uint32))
    np.testing.assert_array_equal(ad_ser.view(np.uint32), ad_ref.view(np.uint32))
    np.testing.assert_array_equal(ad_nested.view(np.uint32), ad_ref.view(np.uint32))

    ro = ad_src.copy()
    ro.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        apply_detail(ro, CAMERA_RAW_DETAIL, workers=4)
    with pytest.raises(CancelledError):
        apply_detail(ad_src.copy(), CAMERA_RAW_DETAIL, cancel=ev_pre, workers=4)
    with pytest.raises(CancelledError):
        apply_detail(ad_src.copy(), CAMERA_RAW_DETAIL, cancel=_AfterOneCheck(), workers=4)

    # 6. lens.map_to_source L2 chunking parity (same-shape 2D + broadcast) & RenderGeometry.source_grid out= parity
    my = np.linspace(0.0, 399.0, 400, dtype=np.float64)[:, None]
    mx = np.linspace(0.0, 399.0, 400, dtype=np.float64)[None, :]
    mx_full, my_full = np.broadcast_arrays(mx, my)
    orig_map_px = lens_mod._MAP_BLOCK_PX
    try:
        lens_mod._MAP_BLOCK_PX = 1_000_000
        ref_mx, ref_my = map_to_source(mx_full, my_full, (400, 400), 14.0, scratch=Scratch())
    finally:
        lens_mod._MAP_BLOCK_PX = orig_map_px
    sc_chunk = Scratch()
    sc_bcast = Scratch()
    got_mx, got_my = map_to_source(mx_full, my_full, (400, 400), 14.0, scratch=sc_chunk)
    bcast_mx, bcast_my = map_to_source(mx, my, (400, 400), 14.0, scratch=sc_bcast)
    assert max(arr.nbytes for arr in sc_chunk._free) <= max(1, orig_map_px // 400) * 400 * 8
    assert max(arr.nbytes for arr in sc_bcast._free) == 400 * 400 * 8
    np.testing.assert_array_equal(got_mx.view(np.uint64), ref_mx.view(np.uint64))
    np.testing.assert_array_equal(got_my.view(np.uint64), ref_my.view(np.uint64))
    np.testing.assert_array_equal(bcast_mx.view(np.uint64), ref_mx.view(np.uint64))
    np.testing.assert_array_equal(bcast_my.view(np.uint64), ref_my.view(np.uint64))

    rg = RenderGeometry((960, 720), comp_rot, (20.0, 30.0, 420.0, 430.0), (400, 400), distortion=12.0)
    gx_ref, gy_ref = rg.source_grid(scratch=Scratch())
    ox = np.empty((400, 400), dtype=np.float64)
    oy = np.empty((400, 400), dtype=np.float64)
    gx_out, gy_out = rg.source_grid(scratch=Scratch(), out=(ox, oy))
    assert gx_out is ox and gy_out is oy
    np.testing.assert_array_equal(ox.view(np.uint64), gx_ref.view(np.uint64))
    np.testing.assert_array_equal(oy.view(np.uint64), gy_ref.view(np.uint64))

    # 7. render_photo(..., workers=1) propagates workers=1 into apply_detail while keeping monkeypatch compatibility
    import photocoach.adjustments as adj_mod
    from photocoach.adjustments import render_photo
    seen_ad_workers: list[int | None] = []
    orig_adj_ad = adj_mod.apply_detail
    with monkeypatch.context() as mp:
        mp.setattr(
            adj_mod,
            "apply_detail",
            lambda srgb, det, **kw: (seen_ad_workers.append(kw.get("workers")) or orig_adj_ad(srgb, det, **kw)),
        )
        rp_src = rng.uniform(0.05, 0.90, (900, 1200, 3)).astype(np.float32)
        rp_vals = EditValues(detail=CAMERA_RAW_DETAIL, composition=comp_rot)
        out_w1 = render_photo(rp_src, rp_vals, max_edge=900, workers=1)
        out_w4 = render_photo(rp_src, rp_vals, max_edge=900, workers=4)
    import os
    assert seen_ad_workers == [1, min(4, max(1, os.cpu_count() or 1))]
    np.testing.assert_array_equal(out_w1.view(np.uint32), out_w4.view(np.uint32))

    # 8. ScratchPool stage recycling memory cap on HEAVY_DETAIL 1280x800 ROI w=4
    big_src = rng.uniform(0.05, 0.90, (2400, 3200, 3)).astype(np.float32)
    big_src.setflags(write=False)
    sz_big = output_size((3200, 2400), comp_rot)
    roi_big = (sz_big[0] // 2 - 640, sz_big[1] // 2 - 400, sz_big[0] // 2 + 640, sz_big[1] // 2 + 400)
    vals_hvy = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.25,
        composition=comp_rot,
        lens_corrections=LensCorrections(distortion=12.0, vignetting_ev=0.3),
        detail=heavy,
    )
    pools: list[ScratchPool] = []
    orig_pool = prev_mod.ScratchPool
    monkeypatch.setattr(prev_mod, "ScratchPool", lambda: (pools.append(orig_pool()) or pools[-1]))
    render_region(big_src, vals_hvy, DetailRequest(1, sz_big, roi_big, step=1), workers=4)
    assert pools and pools[-1].nbytes < 200 * 1024 * 1024


def test_round52_decoded_cache_validation_peek_inferred_trim_and_size_probe(monkeypatch, tmp_path):
    from pathlib import Path
    import sys
    from types import SimpleNamespace
    import photocoach.imaging as imaging
    from photocoach.imaging import DecodedCache, DecodedPhoto, RawOptions, probe_raw_oriented_size

    # 1. DecodedCache rejects bool / non-int / negative capacity and budget parameters.
    for bad_cap in (0, -1, True, 2.5, "2"):
        with pytest.raises(ValueError, match="at least one entry"):
            DecodedCache(max_entries=bad_cap)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one entry"):
            DecodedCache(max_bytes=bad_cap)  # type: ignore[arg-type]
    cache = DecodedCache(max_entries=2, max_bytes=10000)
    for bad_trim in (-1, True, 1.5, "10"):
        with pytest.raises(ValueError, match="negative"):
            cache.trim_to(bad_trim)  # type: ignore[arg-type]
    raw_file = tmp_path / "r52.ARW"
    raw_file.write_bytes(b"synthetic-r52")
    for bad_exp in (-1, True, 1.5, "10"):
        with pytest.raises(ValueError, match="non-negative integer"):
            cache.get(raw_file, expected_bytes=bad_exp)  # type: ignore[arg-type]

    # 2. Inferred pre-decode trim on expected_bytes=0 + peek_loaded(photo_id, options=None).
    arr = np.full((32, 32, 3), 0.2, dtype=np.float32)  # 12,288 bytes
    arr.setflags(write=False)

    def fake_decode(source, options=RawOptions(), *, half_size=True, cancel=None):
        return DecodedPhoto(
            arr,
            {"sha256": "id-r52", "visible_size": [64, 64], "output_size": [32, 32], "half_size": half_size, "orientation_flip": 0},
            options,
            half_size,
            Path(source),
        )

    monkeypatch.setattr(imaging, "decode_raw", fake_decode)
    trim_cache = DecodedCache(max_entries=3, max_bytes=arr.nbytes)
    p0 = trim_cache.get(raw_file, RawOptions("camera"), half_size=True)
    assert trim_cache.peek_loaded("id-r52") is p0
    assert trim_cache.peek_loaded("id-r52", RawOptions("custom", (1.2, 1.0, 1.0))) is None
    assert trim_cache.peek_loaded("id-r52", None) is p0
    # Second WB decode with expected_bytes=0 infers arr.nbytes from same (source, fp, half_size) and evicts BEFORE decode.
    trim_cache.get(raw_file, RawOptions("custom", (1.2, 1.0, 1.0)), half_size=True)
    assert trim_cache.eviction_count == 1
    assert trim_cache.retained_bytes == arr.nbytes

    # 3. probe_raw_oriented_size honors monkeypatched decode_raw, cancellation, and orientation flip.
    assert probe_raw_oriented_size(raw_file) is None
    pre_cancel = threading.Event()
    pre_cancel.set()
    with pytest.raises(CancelledError):
        probe_raw_oriented_size(raw_file, cancel=pre_cancel)

    monkeypatch.undo()
    imread_modes = []

    class FakeSizesRaw:
        sizes = SimpleNamespace(width=6000, height=4000, flip=6)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_imread(stream):
        imread_modes.append((stream.mode, stream.readable(), stream.writable()))
        return FakeSizesRaw()

    monkeypatch.setitem(sys.modules, "rawpy", SimpleNamespace(imread=fake_imread))
    assert probe_raw_oriented_size(raw_file) == (4000, 6000)
    assert imread_modes == [("rb", True, False)]

    class FakeNonSquareRaw(FakeSizesRaw):
        sizes = SimpleNamespace(width=6000, height=4000, flip=0, pixel_aspect=1.5)

    monkeypatch.setitem(sys.modules, "rawpy", SimpleNamespace(imread=lambda _s: FakeNonSquareRaw()))
    assert probe_raw_oriented_size(raw_file) is None

    class FakeIncompleteRaw(FakeSizesRaw):
        sizes = SimpleNamespace(width=6000)

    monkeypatch.setitem(sys.modules, "rawpy", SimpleNamespace(imread=lambda _s: FakeIncompleteRaw()))
    assert probe_raw_oriented_size(raw_file) is None

    bad_ext = tmp_path / "photo.jpg"
    bad_ext.write_bytes(b"jpg")
    assert probe_raw_oriented_size(bad_ext) is None


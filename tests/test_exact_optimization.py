"""Exact-pixel optimization contract against frozen 0.7.0 reference implementations."""
import hashlib
import numpy as np
import pytest

from photocoach.adjustments import render_edit, render_photo
from photocoach.color_mixer import ColorMixer, apply_color_mixer, CENTERS
from photocoach.composition import Composition, output_size, sample_composition
from photocoach.imaging import quantize_srgb
from photocoach.preview import DetailRequest, render_region
from photocoach.scratch import Scratch, ScratchPool
from photocoach.state import EditValues

from reference_pipeline import reference_apply_color_mixer, reference_sample_composition


def assert_bit_identical_float32(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == np.float32 and expected.dtype == np.float32
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def boundary_rgb_fixture() -> np.ndarray:
    """Include exact 0/1, grays, channel ties, near-endpoints with tiny chroma, and band centers."""
    rng = np.random.default_rng(1071)
    random_part = rng.random((45, 73, 3), dtype=np.float32)
    special = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
        [1e-6, 1e-6, 1e-6],
        # Channel ties: R==G, G==B, R==B, R==G==B
        [0.6, 0.6, 0.2],
        [0.2, 0.7, 0.7],
        [0.8, 0.1, 0.8],
        # Near-white and near-black with nonzero chroma (endpoint denominator guard)
        [1.0, 1.0 - 1e-7, 1.0 - 2e-7],
        [1e-7, 2e-7, 0.0],
        [0.9999999, 0.9999998, 0.9999990],
        # Hue wrap around 0 / 1 and band centers
        [0.9, 0.1, 0.10001],
        [0.9, 0.10001, 0.1],
        [0.8, 0.5, 0.2],
        [0.8, 0.8, 0.2],
        [0.2, 0.8, 0.2],
        [0.2, 0.8, 0.8],
        [0.2, 0.2, 0.8],
        [0.5, 0.2, 0.8],
        [0.8, 0.2, 0.8],
    ], dtype=np.float32).reshape(1, -1, 3)
    tiled = np.resize(special, (4, 73, 3))
    return np.concatenate([random_part, tiled], axis=0)


MIXER_CASES = [
    ColorMixer(),
    ColorMixer().with_value(0, 0, 30).with_value(0, 1, 100).with_value(0, 2, -100),
    ColorMixer().with_value(2, 2, 15).with_value(5, 1, -10),
    ColorMixer().with_value(1, 0, -30).with_value(4, 1, 75).with_value(7, 2, 60),
    # Single-axis active cases (hue only, saturation only, lightness only)
    ColorMixer().with_value(3, 0, 22.5).with_value(6, 0, -18.0),
    ColorMixer().with_value(0, 1, -100).with_value(2, 1, 100),
    ColorMixer().with_value(1, 2, -85).with_value(5, 2, 95),
    # All 8 bands active at extreme limits
    ColorMixer((
        (30.0, 100.0, -100.0),
        (-30.0, -100.0, 100.0),
        (15.0, 50.0, -50.0),
        (-15.0, -50.0, 50.0),
        (29.5, -99.5, 99.5),
        (-29.5, 99.5, -99.5),
        (5.0, -12.0, 34.0),
        (-5.0, 12.0, -34.0),
    )),
]


@pytest.mark.parametrize("mixer", MIXER_CASES)
@pytest.mark.parametrize("with_scratch", [False, True])
def test_color_mixer_bit_identical_to_reference(mixer, with_scratch):
    source = boundary_rgb_fixture()
    expected = source.copy()
    actual = source.copy()
    reference_apply_color_mixer(expected, mixer)
    scratch = Scratch() if with_scratch else None
    apply_color_mixer(actual, mixer, scratch=scratch)
    assert_bit_identical_float32(actual, expected)
    np.testing.assert_array_equal(quantize_srgb(actual, bits=8), quantize_srgb(expected, bits=8))
    np.testing.assert_array_equal(quantize_srgb(actual, bits=16), quantize_srgb(expected, bits=16))


def test_color_mixer_scratch_reuse_across_varying_shapes():
    scratch = Scratch()
    mixer = MIXER_CASES[-1]
    rng = np.random.default_rng(99)
    for shape in ((1, 1, 3), (128, 333, 3), (7, 19, 3), (128, 512, 3), (3, 5, 3)):
        block = rng.random(shape, dtype=np.float32)
        expected = block.copy()
        actual = block.copy()
        reference_apply_color_mixer(expected, mixer)
        apply_color_mixer(actual, mixer, scratch=scratch)
        assert_bit_identical_float32(actual, expected)


@pytest.mark.parametrize("composition,rect,target_size", [
    (Composition(), None, None),
    (Composition(crop=(0.08, 0.12, 0.92, 0.94), angle=0.0), (10, 5, 190, 130), None),
    (Composition(angle=3.25), None, None),
    (Composition(angle=-15.0), (0, 0, 180, 95), None),
    (Composition(angle=0.01), (13, 17, 211, 141), None),
    (Composition(crop=(0.08, 0.12, 0.92, 0.94), angle=3.25), (5, 7, 160, 110), None),
    (Composition(crop=(0.1, 0.15, 0.85, 0.9), angle=-7.5), None, (97, 63)),
    (Composition(angle=15.0), (0, 0, 50, 33), (25, 17)),
])
@pytest.mark.parametrize("with_scratch", [False, True])
def test_sample_composition_bit_identical_to_reference(composition, rect, target_size, with_scratch):
    rng = np.random.default_rng(2026)
    linear = rng.random((181, 263, 3), dtype=np.float32)
    linear[0, 0] = [0.0, 0.0, 0.0]
    linear[-1, -1] = [1.0, 1.0, 1.0]
    linear.setflags(write=False)
    digest = hashlib.sha256(linear.tobytes()).hexdigest()
    expected = reference_sample_composition(
        linear, composition, source_size=(526, 362), rect=rect, target_size=target_size
    )
    scratch = Scratch() if with_scratch else None
    actual = sample_composition(
        linear, composition, source_size=(526, 362), rect=rect, target_size=target_size, scratch=scratch
    )
    assert_bit_identical_float32(actual, expected)
    assert hashlib.sha256(linear.tobytes()).hexdigest() == digest


def test_sample_composition_scratch_reuse_across_strips():
    rng = np.random.default_rng(555)
    linear = rng.random((240, 360, 3), dtype=np.float32)
    linear.setflags(write=False)
    composition = Composition(crop=(0.05, 0.08, 0.95, 0.92), angle=4.75)
    ow, oh = output_size((360, 240), composition)
    scratch = Scratch()
    for top in range(0, oh, 37):
        bottom = min(oh, top + 37)
        rect = (0, top, ow, bottom)
        expected = reference_sample_composition(linear, composition, rect=rect)
        actual = sample_composition(linear, composition, rect=rect, scratch=scratch)
        assert_bit_identical_float32(actual, expected)


def test_native_preview_and_export_agreement_with_parallel_strips():
    rng = np.random.default_rng(808)
    linear = rng.random((320, 480, 3), dtype=np.float32)
    linear.setflags(write=False)
    values = EditValues(
        exposure_ev=0.35, highlights=-0.3, shadows=0.4, whites=0.15, blacks=-0.12,
        contrast=0.18, saturation=1.12, vibrance=0.22,
        rgb_curve=((0.0, 0.0), (0.3, 0.25), (0.7, 0.76), (1.0, 1.0)),
        color_mixer=MIXER_CASES[-1],
        composition=Composition(crop=(0.06, 0.09, 0.94, 0.91), angle=3.25),
    )
    size = output_size((480, 320), values.composition)
    request = DetailRequest(0, size, (0, 0, *size), step=1)
    serial = render_region(linear, values, request, workers=1)
    parallel = render_region(linear, values, request, workers=4)
    exported = quantize_srgb(render_photo(linear, values), bits=8)
    np.testing.assert_array_equal(serial, parallel)
    np.testing.assert_array_equal(parallel, exported)


@pytest.mark.parametrize("with_scratch", [False, True])
def test_render_srgb_and_render_edit_bit_identical_to_reference(with_scratch):
    from reference_pipeline import reference_render_srgb, reference_render_edit
    from photocoach.imaging import render_srgb
    source = boundary_rgb_fixture()
    source.setflags(write=False)
    scratch = Scratch() if with_scratch else None
    assert_bit_identical_float32(
        render_srgb(source, 0.35, highlights=-0.4, shadows=0.5, scratch=scratch),
        reference_render_srgb(source, 0.35, highlights=-0.4, shadows=0.5),
    )
    values = EditValues(
        exposure_ev=-0.25, highlights=-0.35, shadows=0.45,
        whites=0.22, blacks=-0.18, contrast=0.15, saturation=1.15, vibrance=0.28,
        rgb_curve=((0.0, 0.0), (0.25, 0.2), (0.75, 0.82), (1.0, 1.0)),
        color_mixer=MIXER_CASES[-1],
    )
    actual = render_edit(source, values, scratch=scratch)
    expected = reference_render_edit(source, values)
    assert_bit_identical_float32(actual, expected)
    np.testing.assert_array_equal(quantize_srgb(actual, bits=8), quantize_srgb(expected, bits=8))
    np.testing.assert_array_equal(quantize_srgb(actual, bits=16), quantize_srgb(expected, bits=16))


def test_round34_apply_rgb_curve_and_tone_block_parity_and_validation():
    from photocoach.adjustments import _tone_block, apply_rgb_curve
    from photocoach.state import IDENTITY_CURVE

    rng = np.random.default_rng(3410)
    sc = Scratch()

    curves = [
        ((0.0, 0.05), (1.0, 0.92)),
        ((0.0, 0.0), (0.25, 0.2), (0.75, 0.82), (1.0, 1.0)),
        ((0.0, 0.02), (0.25, 0.25), (0.50, 0.50), (0.75, 0.78), (1.0, 0.98)),
        ((0.0, 0.02), (0.14, 0.10), (0.32, 0.30), (0.50, 0.52), (0.70, 0.76), (0.86, 0.91), (1.0, 0.98)),
        tuple((i / 15.0, min(1.0, max(0.0, (i / 15.0) ** 0.85))) for i in range(16)),
        # Non-monotone curves dropping back to 0.0 or tiny values (must never output < 0.0 or drift)
        ((0.0, 0.0), (0.3, 0.5), (0.6, 0.0), (1.0, 0.0)),
        ((0.0, 0.0), (0.3, 0.5), (0.6, 1e-12), (1.0, 1e-12)),
        # Steep segment triggering np.interp fallback & float32-duplicate-x fallback
        ((0.0, 0.0), (0.5, 0.2), (0.50001, 0.9), (1.0, 1.0)),
        ((0.0, 0.0), (0.5, 0.2), (0.5 + 1e-12, 0.8), (1.0, 1.0)),
    ]

    probes = np.array([-0.5, -0.0, 0.0, 0.01, 0.25, 0.5, 0.75, 1.0, 1.4, np.nan, np.inf, -np.inf], dtype=np.float32)
    grid = np.concatenate([rng.uniform(0.0, 1.0, (240, 320, 3)).astype(np.float32), np.resize(probes, (1, 320, 3))], axis=0)

    for idx, curve in enumerate(curves):
        cx, cy = np.asarray(curve, dtype=np.float32).T
        expected = np.interp(grid, cx, cy).astype(np.float32)
        actual = grid.copy()
        apply_rgb_curve(actual, curve, scratch=sc, clamped=False)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        finite = np.isfinite(expected)
        assert np.all((actual[finite] >= 0.0) & (actual[finite] <= 1.0))
        max_ulp = int(np.max(np.abs(actual[finite].view(np.int32) - expected[finite].view(np.int32))))
        assert max_ulp <= (0 if idx in (0, 1, 2, 5, 6, 7, 8) else 1)
        u8_act = quantize_srgb(np.where(finite, actual, np.float32(0.0)), bits=8)
        u8_exp = quantize_srgb(np.where(finite, expected, np.float32(0.0)), bits=8)
        u16_act = quantize_srgb(np.where(finite, actual, np.float32(0.0)), bits=16)
        u16_exp = quantize_srgb(np.where(finite, expected, np.float32(0.0)), bits=16)
        assert int(np.max(np.abs(u8_act.astype(np.int32) - u8_exp.astype(np.int32)))) == 0
        assert int(np.max(np.abs(u16_act.astype(np.int32) - u16_exp.astype(np.int32)))) <= 1

    # Cached curve arrays are read-only; bool / ndarray / non-curve inputs fail cleanly.
    from photocoach.adjustments import _prepare_rgb_curve
    prep_cx, prep_cy, *_ = _prepare_rgb_curve(curves[1])
    assert not prep_cx.flags.writeable and not prep_cy.flags.writeable
    with pytest.raises(ValueError):
        apply_rgb_curve(np.zeros((4, 4, 3), dtype=np.float32), ((False, 0.0), (True, 1.0)), scratch=sc)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_rgb_curve(np.zeros((4, 4, 3), dtype=np.float32), np.zeros((2, 2), dtype=np.float32), scratch=sc)  # type: ignore[arg-type]

    # Empty, 0-dim, and F-contiguous inputs work cleanly.
    empty = np.empty((0, 4, 3), dtype=np.float32)
    apply_rgb_curve(empty, curves[1], scratch=sc)
    scalar_arr = np.array(0.25, dtype=np.float32)
    apply_rgb_curve(scalar_arr, curves[1], scratch=sc)
    assert float(scalar_arr) == pytest.approx(0.2, abs=1e-6)
    f_arr = np.asfortranarray(rng.uniform(0.0, 1.0, (16, 20, 3)).astype(np.float32))
    f_ref = np.interp(f_arr, np.asarray(curves[1], np.float32)[:, 0], np.asarray(curves[1], np.float32)[:, 1]).astype(np.float32)
    apply_rgb_curve(f_arr, curves[1], scratch=sc, clamped=True)
    assert_bit_identical_float32(np.ascontiguousarray(f_arr), np.ascontiguousarray(f_ref))

    # Identity curve short-circuits without altering out-of-range or -0.0 values; list curves work.
    ro_like = grid.copy()
    apply_rgb_curve(ro_like, IDENTITY_CURVE, scratch=sc)
    assert_bit_identical_float32(ro_like, grid)

    list_curve = [[0.0, 0.05], [0.5, 0.6], [1.0, 0.95]]
    got_list = grid[:16, :16].copy()
    apply_rgb_curve(got_list, list_curve, scratch=sc)  # type: ignore[arg-type]
    cx_l, cy_l = np.asarray(list_curve, dtype=np.float32).T
    np.testing.assert_array_equal(quantize_srgb(got_list, bits=16), quantize_srgb(np.interp(grid[:16, :16], cx_l, cy_l).astype(np.float32), bits=16))

    # Non-contiguous 3D view & 1D strided slice mutate in place accurately.
    strided_3d = rng.uniform(0.0, 1.0, (24, 30, 3)).astype(np.float32)
    strided_3d_ref = strided_3d.copy()
    apply_rgb_curve(strided_3d[:, ::2, :], curves[3], scratch=sc, clamped=True)
    cx3, cy3 = np.asarray(curves[3], dtype=np.float32).T
    strided_3d_ref[:, ::2, :] = np.interp(strided_3d_ref[:, ::2, :], cx3, cy3).astype(np.float32)
    assert int(np.max(np.abs(quantize_srgb(strided_3d, bits=16).astype(np.int32) - quantize_srgb(strided_3d_ref, bits=16).astype(np.int32)))) <= 1

    strided_1d = rng.uniform(0.0, 1.0, 99).astype(np.float32)
    strided_1d_ref = strided_1d.copy()
    apply_rgb_curve(strided_1d[::3], curves[1], scratch=sc, clamped=True)
    cx1, cy1 = np.asarray(curves[1], dtype=np.float32).T
    strided_1d_ref[::3] = np.interp(strided_1d_ref[::3], cx1, cy1).astype(np.float32)
    np.testing.assert_array_equal(quantize_srgb(strided_1d.reshape(33, 1, 3), bits=16), quantize_srgb(strided_1d_ref.reshape(33, 1, 3), bits=16))

    # Validation guards.
    ro = np.zeros((4, 4, 3), dtype=np.float32)
    ro.setflags(write=False)
    for bad_arr in (ro, np.zeros((4, 4, 3), dtype=np.float64), np.zeros((4, 4, 3), dtype=np.uint8), "not-an-array"):
        with pytest.raises(ValueError, match="RGB curve"):
            apply_rgb_curve(bad_arr, curves[1], scratch=sc)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_rgb_curve(np.zeros((4, 4, 3), dtype=np.float32), ((0.0, 0.0), (0.5, 0.5), (0.5, 0.7), (1.0, 1.0)))

    # _tone_block whites-only, blacks-only, extreme bounds, vibrance with negatives, and non-contiguous view.
    base_blk = rng.uniform(0.0, 1.0, (90, 800, 3)).astype(np.float32)
    for w_val, b_val, c_val, s_val, vib_val, ulp_limit in (
        (0.45, 0.0, 0.1, 1.08, 0.0, 1),
        (0.0, -0.45, 0.1, 1.08, 0.0, 1),
        (0.35, -0.30, 0.1, 1.08, 0.40, 1),
        (1.0, 1.0, 0.0, 1.0, 0.0, 1),
        (1.0, 1.0, 0.1, 1.08, 0.0, 2),
        (-1.0, -1.0, 0.1, 1.08, 0.0, 2),
    ):
        vals_t = EditValues(whites=w_val, blacks=b_val, contrast=c_val, saturation=s_val, vibrance=vib_val)
        got_t = base_blk.copy()
        _tone_block(got_t, vals_t, scratch=sc)
        # Reference math from frozen 0.7.0
        ref_t = base_blk.copy()
        if w_val or b_val:
            shift = np.zeros_like(ref_t)
            if w_val:
                shift += np.float32(0.25 * w_val) * (ref_t ** 4)
            if b_val:
                shift += np.float32(0.25 * b_val) * ((np.float32(1.0) - ref_t) ** 4)
            ref_t = np.clip(ref_t + shift, np.float32(0.0), np.float32(1.0))
        if c_val:
            ref_t = np.clip((ref_t - np.float32(0.5)) * np.float32(2 ** vals_t.contrast) + np.float32(0.5), 0, 1)
        if s_val != 1:
            g_px = (ref_t[..., 0] * np.float32(0.2126) + ref_t[..., 1] * np.float32(0.7152) + ref_t[..., 2] * np.float32(0.0722))[..., None]
            ref_t = np.clip((ref_t - g_px) * np.float32(vals_t.saturation) + g_px, 0, 1)
        if vib_val:
            mx = np.maximum(np.maximum(ref_t[..., 0], ref_t[..., 1]), ref_t[..., 2])
            mn = np.minimum(np.minimum(ref_t[..., 0], ref_t[..., 1]), ref_t[..., 2])
            sat_v = np.zeros_like(mx)
            np.divide(mx - mn, mx, out=sat_v, where=mx > 0)
            fac = np.float32(1.0) + np.float32(vib_val) * (np.float32(1.0) - sat_v) ** 2
            gv = (ref_t[..., 0] * np.float32(0.2126) + ref_t[..., 1] * np.float32(0.7152) + ref_t[..., 2] * np.float32(0.0722))[..., None]
            ref_t = np.clip((ref_t - gv) * fac[..., None] + gv, 0, 1)
        if c_val == 0.0 and s_val == 1.0 and vib_val == 0.0:
            assert int(np.max(np.abs(got_t.view(np.int32) - ref_t.view(np.int32)))) <= ulp_limit
        np.testing.assert_allclose(got_t, ref_t, atol=2e-7, rtol=0.0)
        assert int(np.max(np.abs(quantize_srgb(got_t, bits=8).astype(np.int32) - quantize_srgb(ref_t, bits=8).astype(np.int32)))) == 0
        assert int(np.max(np.abs(quantize_srgb(got_t, bits=16).astype(np.int32) - quantize_srgb(ref_t, bits=16).astype(np.int32)))) <= 1

    # Non-contiguous _tone_block view matches contiguous copy exactly and leaves untouched columns intact.
    neg_view = rng.uniform(-0.2, 0.8, (16, 20, 3)).astype(np.float32)
    neg_untouched = neg_view[:, 1::2, :].copy()
    neg_ref_slice = neg_view[:, ::2, :].copy()
    _tone_block(neg_view[:, ::2, :], EditValues(whites=0.2, blacks=-0.1, vibrance=0.3), scratch=sc)
    _tone_block(neg_ref_slice, EditValues(whites=0.2, blacks=-0.1, vibrance=0.3), scratch=sc)
    assert np.isfinite(neg_view).all()
    assert_bit_identical_float32(np.ascontiguousarray(neg_view[:, ::2, :]), neg_ref_slice)
    assert_bit_identical_float32(np.ascontiguousarray(neg_view[:, 1::2, :]), neg_untouched)


def test_round34_color_grading_and_render_srgb_0ulp_parity():
    from photocoach.color_grading import ColorGrading, ColorWheel, _wheel_delta, apply_color_grading, zone_weights
    from photocoach.imaging import apply_base_rendering, render_srgb

    rng = np.random.default_rng(3411)
    sc = Scratch()

    # 1. Color Grading 0-ULP across all 7 active wheel subsets, balance=0/!=0, wide strips, and float64/strided.
    w_s = ColorWheel(210.0, 0.55, -0.08)
    w_m = ColorWheel(120.0, 0.40, 0.06)
    w_h = ColorWheel(35.0, 0.60, 0.12)
    cg_img = rng.uniform(0.0, 1.0, (90, 1700, 3)).astype(np.float32)
    cg_img.setflags(write=False)

    def _ref_cg(src_arr: np.ndarray, gr: ColorGrading) -> np.ndarray:
        src32 = src_arr.astype(np.float32, copy=False)
        y = np.clip(
            src32[..., 0] * np.float32(0.2126) + src32[..., 1] * np.float32(0.7152) + src32[..., 2] * np.float32(0.0722),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)
        ws, wm, wh = zone_weights(y, blend=gr.blend, balance=gr.balance)
        env = (np.float32(1.0) - y) * y * np.float32(4.0)
        ds, dm, dh = _wheel_delta(gr.shadows), _wheel_delta(gr.midtones), _wheel_delta(gr.highlights)
        out = np.empty_like(src32)
        for ch in range(3):
            delta = ws * ds[ch] + wm * dm[ch] + wh * dh[ch]
            out[..., ch] = np.clip(src32[..., ch] + delta * env, np.float32(0.0), np.float32(1.0))
        return out

    for mask in range(1, 8):
        for bal in (0.0, -0.35, 0.45):
            gr = ColorGrading(
                shadows=w_s if (mask & 1) else ColorWheel(),
                midtones=w_m if (mask & 2) else ColorWheel(),
                highlights=w_h if (mask & 4) else ColorWheel(),
                blend=0.55,
                balance=bal,
            )
            ref = _ref_cg(cg_img, gr)
            assert_bit_identical_float32(apply_color_grading(cg_img, gr, scratch=sc), ref)
            ip = cg_img.copy()
            assert apply_color_grading(ip, gr, scratch=sc, in_place=True) is ip
            assert_bit_identical_float32(ip, ref)

    strided_cg = cg_img[:40, ::3].astype(np.float64)
    gr_all = ColorGrading(shadows=w_s, midtones=w_m, highlights=w_h, blend=0.5, balance=-0.2)
    assert_bit_identical_float32(apply_color_grading(strided_cg, gr_all, scratch=sc), _ref_cg(strided_cg, gr_all))

    # Color Grading -0.0 preservation when active wheel has zero channel delta & non-contiguous in_place/empty/read-only.
    gr_blue_only = ColorGrading(shadows=ColorWheel(240.0, 0.4, 0.0))
    neg_zero = np.array([[[-0.0, -0.0, -0.0]]], dtype=np.float32)
    assert_bit_identical_float32(apply_color_grading(neg_zero, ColorGrading(), scratch=sc), neg_zero)
    gr_z_s = ColorGrading(shadows=ColorWheel(240.0, 0.0, 0.0), highlights=ColorWheel(35.0, 0.5, 0.0))
    assert_bit_identical_float32(apply_color_grading(neg_zero, gr_z_s, scratch=sc), _ref_cg(neg_zero, gr_z_s))
    assert apply_color_grading(np.empty((0, 4, 3), dtype=np.float32), gr_blue_only).shape == (0, 4, 3)
    strided_ip = cg_img[:20, ::2].copy()
    strided_ip_ref = _ref_cg(strided_ip, gr_all)
    assert apply_color_grading(strided_ip, gr_all, scratch=sc, in_place=True) is strided_ip
    assert_bit_identical_float32(strided_ip, strided_ip_ref)

    # 2. render_srgb with local_fields + local_warmth + natural_v1 + out=source + float64 + wide block + aliasing + tile invariance.
    lin = rng.uniform(0.0005, 1.4, (100, 1700, 3)).astype(np.float32)
    lin[:15, :50] = 0.001
    lin.setflags(write=False)
    ev_f = rng.uniform(-0.6, 0.9, (100, 1700)).astype(np.float32)
    hl_f = rng.uniform(-0.4, 0.3, (100, 1700)).astype(np.float32)
    sh_f = rng.uniform(-0.3, 0.5, (100, 1700)).astype(np.float32)
    w_f = rng.uniform(-0.4, 0.6, (100, 1700)).astype(np.float32)

    srgb_tiled = render_srgb(
        lin, 0.2, highlights=-0.1, shadows=0.15,
        local_fields=(ev_f, hl_f, sh_f), local_warmth=w_f, base_rendering="natural_v1", scratch=sc,
    )
    # Row-by-row unchunked check on representative slice to verify exact 0-ULP tile invariance.
    sub_slice = render_srgb(
        lin[35:48, :120], 0.2, highlights=-0.1, shadows=0.15,
        local_fields=(ev_f[35:48, :120], hl_f[35:48, :120], sh_f[35:48, :120]),
        local_warmth=w_f[35:48, :120], base_rendering="natural_v1", scratch=Scratch(),
    )
    assert_bit_identical_float32(srgb_tiled[35:48, :120], sub_slice)

    # out=source in-place & float64 input parity
    ip_lin = lin[:40, :80].copy()
    ref_local = render_srgb(
        ip_lin, 0.2, local_fields=(ev_f[:40, :80], hl_f[:40, :80], sh_f[:40, :80]),
        local_warmth=w_f[:40, :80], base_rendering="natural_v1", scratch=sc,
    )
    got_ip = render_srgb(
        ip_lin, 0.2, local_fields=(ev_f[:40, :80], hl_f[:40, :80], sh_f[:40, :80]),
        local_warmth=w_f[:40, :80], base_rendering="natural_v1", scratch=sc, out=ip_lin,
    )
    assert got_ip is ip_lin
    assert_bit_identical_float32(ip_lin, ref_local)
    assert_bit_identical_float32(
        render_srgb(
            lin[:40, :80].astype(np.float64), 0.2,
            local_fields=(ev_f[:40, :80], hl_f[:40, :80], sh_f[:40, :80]),
            local_warmth=w_f[:40, :80], base_rendering="natural_v1", scratch=sc,
        ),
        ref_local,
    )

    # apply_base_rendering tiled float32 & float64 direct call + tile-boundary peak>1 vs near-white [1, 1, 1-3*eps] invariance
    hdr = rng.uniform(0.0, 2.5, (110, 1700, 3)).astype(np.float32)
    hdr_out = hdr.copy()
    apply_base_rendering(hdr_out, "natural_v1", sc)
    hdr_64 = hdr[:16, :32].astype(np.float64)
    apply_base_rendering(hdr_64, "natural_v1", sc)
    np.testing.assert_allclose(hdr_64, hdr_out[:16, :32], atol=1e-6, rtol=0.0)

    eps = np.finfo(np.float32).eps
    lin_mix = np.full((600, 1000, 3), 0.2, dtype=np.float32)
    lin_mix[80, 0] = [2.0, 0.0, 0.0]
    lin_mix[100, 10] = [1.0, 1.0, 1.0 - 3.0 * eps]
    lin_mix.setflags(write=False)
    vals_nat = EditValues(base_rendering="natural_v1")
    full_nat = render_photo(lin_mix, vals_nat, workers=1)
    roi_nat = render_edit(lin_mix[81:], vals_nat)
    assert_bit_identical_float32(full_nat[81:], roi_nat)
    hdr_tile = lin_mix[:120].copy()
    apply_base_rendering(hdr_tile, "natural_v1", sc)
    hdr_sub = lin_mix[81:120].copy()
    apply_base_rendering(hdr_sub, "natural_v1", sc)
    assert_bit_identical_float32(hdr_tile[81 - 0 :], hdr_sub)

    # float64 strided float32 view out= aliasing must be rejected cleanly
    f64_src = np.full((8, 8, 3), 0.25, dtype=np.float64)
    aliased_out = f64_src.view(np.float32)[:, :, ::2]
    assert aliased_out.shape == f64_src.shape and aliased_out.strides == f64_src.strides
    with pytest.raises(ValueError, match="sRGB output"):
        render_srgb(f64_src, 0.0, out=aliased_out)

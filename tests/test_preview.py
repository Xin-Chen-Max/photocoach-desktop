"""Float preview reduction preserves linear-light data, including sub-byte steps."""

from __future__ import annotations

import numpy as np
import pytest

from photocoach.preview import reduce_linear


def test_preview_averages_linear_samples_without_eight_bit_intermediate() -> None:
    image = np.array([
        [[0.0, 0.0001, 0.25], [1.0, 0.0003, 0.75]],
        [[0.0, 0.0001, 0.25], [1.0, 0.0003, 0.75]],
    ], dtype=np.float32)
    original = image.copy()
    image.setflags(write=False)
    small = reduce_linear(image, max_edge=1)
    assert small.dtype == np.float32 and small.shape == (1, 1, 3)
    np.testing.assert_allclose(small, [[[0.5, 0.0002, 0.5]]], rtol=1e-6)
    np.testing.assert_array_equal(image, original)
    assert not small.flags.writeable
    # A linear 50% average becomes ~0.735 sRGB later; the preview reducer
    # must retain 0.5 here rather than averaging already encoded pixels.
    assert float(small[0, 0, 0]) == 0.5


def test_preview_keeps_hdr_linear_values_and_aspect_ratio() -> None:
    image = np.full((4, 8, 3), [-0.05, 0.123456, 2.5], dtype=np.float32)
    small = reduce_linear(image, max_edge=4)
    assert small.shape == (2, 4, 3)
    np.testing.assert_allclose(small, np.broadcast_to([-0.05, 0.123456, 2.5], small.shape), rtol=1e-6)


def test_preview_does_not_upscale_or_copy_already_small_immutable_data() -> None:
    image = np.zeros((3, 4, 3), dtype=np.float32)
    image.setflags(write=False)
    assert reduce_linear(image, max_edge=10) is image


@pytest.mark.parametrize("image", [
    np.zeros((2, 2, 3), dtype=np.uint8),
    np.zeros((2, 2, 4), dtype=np.float32),
    np.zeros((0, 2, 3), dtype=np.float32),
    np.zeros((2, 2), dtype=np.float32),
    np.full((2, 2, 3), np.nan, dtype=np.float32),
])
def test_preview_rejects_invalid_images_before_noop_or_resize(image) -> None:
    with pytest.raises(ValueError):
        reduce_linear(image, max_edge=10)


@pytest.mark.parametrize("max_edge", [0, -1, 2.5, float("nan"), True])
def test_preview_rejects_invalid_dimensions(max_edge) -> None:
    with pytest.raises(ValueError):
        reduce_linear(np.ones((2, 2, 3), dtype=np.float32), max_edge=max_edge)


def _whole_roi_box_reference(linear: np.ndarray, values, request) -> np.ndarray:
    """Single Pillow float BOX resize per channel on the full native edited ROI, then quantize."""
    import math
    from PIL import Image
    from photocoach.adjustments import render_edit, required_halo
    from photocoach.composition import sample_composition
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb

    left, top, right, bottom = request.rect
    width, height = right - left, bottom - top
    full_w, full_h = request.full_size
    halo = required_halo(values)
    if halo > 0:
        p_left, p_right = max(0, left - halo), min(full_w, right + halo)
        p_top, p_bottom = max(0, top - halo), min(full_h, bottom + halo)
        pw, ph = p_right - p_left, p_bottom - p_top
        region = sample_composition(
            linear, values.composition,
            rect=(p_left, p_top, p_right, p_bottom),
            distortion=values.lens_corrections.distortion,
        )
        geo = RenderGeometry(
            (linear.shape[1], linear.shape[0]), values.composition,
            (p_left, p_top, p_right, p_bottom), (pw, ph),
            values.lens_corrections.distortion,
        )
        native = render_edit(
            region, values, geometry=geo, source_linear=linear,
            valid_rect=(left - p_left, top - p_top, left - p_left + width, top - p_top + height),
        )
    else:
        region = sample_composition(
            linear, values.composition,
            rect=(left, top, right, bottom),
            distortion=values.lens_corrections.distortion,
        )
        geo = RenderGeometry(
            (linear.shape[1], linear.shape[0]), values.composition,
            (left, top, right, bottom), (width, height),
            values.lens_corrections.distortion,
        )
        native = render_edit(region, values, geometry=geo, source_linear=linear)

    if request.step != 1:
        out_w, out_h = math.ceil(width / request.step), math.ceil(height / request.step)
        reduced = np.stack([
            np.asarray(Image.fromarray(native[:, :, c]).resize((out_w, out_h), Image.Resampling.BOX))
            for c in range(3)
        ], axis=2)
    else:
        reduced = native
    return quantize_srgb(reduced)


def _high_contrast_pattern(w: int, h: int) -> np.ndarray:
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    bar = ((yy % 2) == 0).astype(np.float32) * 0.85 + 0.02
    band = (yy // 7) % 3
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:, :, 0] = np.where(band == 0, bar, bar * 0.15)
    img[:, :, 1] = np.where(band == 1, bar, bar * 0.20)
    img[:, :, 2] = np.where(band == 2, bar, bar * 0.10)
    checker = (((yy // 2) + (xx // 3)) % 2 == 0).astype(np.float32)
    right = xx >= (w // 2)
    img[:, :, 0] = np.where(right, checker * 0.95, img[:, :, 0])
    img[:, :, 1] = np.where(right, (1.0 - checker) * 0.95, img[:, :, 1])
    img[:, :, 2] = np.where(right, checker * 0.45, img[:, :, 2])
    for y in range(0, h, 128):
        img[y, :, :] = [1.0, 0.0, 0.0]
        if y > 0:
            img[y - 1, :, :] = [0.0, 1.0, 0.0]
    return np.ascontiguousarray(img)


def test_render_region_reduced_nondivisible_matches_whole_roi_box() -> None:
    import math
    from photocoach.detail import DetailControls
    from photocoach.gradients import RadialGradient
    from photocoach.preview import DetailRequest, render_region
    from photocoach.state import EditValues

    w, h = 920, 690
    linear = _high_contrast_pattern(w, h)
    full_size = (w, h)
    vals_none = EditValues()
    vals_detail = EditValues(detail=DetailControls(sharpening=35.0, masking=20.0, luminance_nr=15.0, chroma_nr=15.0))
    vals_edge = EditValues(
        local_gradients=(
            RadialGradient(
                id="m1", name="Corner", start=(0.01, 0.01), end=(0.08, 0.08),
                exposure_ev=1.0, feather=0.3, edge_aware=True,
            ),
        )
    )

    # Controls (step=1 and divisible heights) plus non-divisible origin/non-origin and workers=1/4.
    cases = [
        ((0, 0, w, h), 1, 4, vals_none),
        ((0, 0, w, h), 2, 4, vals_none),
        ((0, 0, w, h), 3, 4, vals_none),
        ((0, 0, w, h), 7, 1, vals_none),
        ((0, 0, w, h), 7, 4, vals_none),
        ((0, 0, w, h), 11, 4, vals_none),
        ((0, 0, w, h), 13, 4, vals_none),
        ((37, 53, 837, 686), 7, 1, vals_none),
        ((37, 53, 837, 686), 7, 4, vals_none),
        ((37, 53, 837, 686), 10, 4, vals_none),
        ((37, 53, 837, 686), 7, 4, vals_detail),
        ((37, 53, 837, 686), 10, 4, vals_detail),
        ((0, 0, w, h), 7, 1, vals_edge),
        ((0, 0, w, h), 7, 4, vals_edge),
    ]
    base_outputs = {}
    for rect, step, workers, vals in cases:
        req = DetailRequest(1, full_size, rect, step=step)
        actual = render_region(linear, vals, req, workers=workers)
        ref = _whole_roi_box_reference(linear, vals, req)
        assert not actual.flags.writeable
        assert actual.dtype == np.uint8
        assert actual.shape == (math.ceil((rect[3] - rect[1]) / step), math.ceil((rect[2] - rect[0]) / step), 3)
        np.testing.assert_array_equal(actual, ref, err_msg=f"rect={rect} step={step} workers={workers}")
        if vals is vals_none:
            base_outputs[(rect, step, workers)] = actual
        if vals is vals_edge:
            # Rows >= 200 are well past the corner mask (0.08*690 = 55.2) + 16px edge halo.
            out_row0 = math.ceil(200 / step) + 1
            np.testing.assert_array_equal(
                actual[out_row0:],
                base_outputs[(rect, step, workers)][out_row0:],
                err_msg=f"outside-mask false diff rect={rect} step={step} workers={workers}",
            )


@pytest.mark.parametrize("roi_h,step", [
    (11, 2),
    (19, 2),
    (29, 3),
    (35, 6),
    (49, 9),
    (105, 6),
    (147, 15),
    (257, 3),
    (257, 13),
    (513, 13),
    (513, 17),
])
def test_render_region_pillow_box_boundary_ties_match_whole_roi(roi_h: int, step: int) -> None:
    from photocoach.preview import DetailRequest, render_region
    from photocoach.state import EditValues

    full_w, full_h = 160, roi_h + 30
    linear = _high_contrast_pattern(full_w, full_h)
    req = DetailRequest(1, (full_w, full_h), (11, 13, 151, 13 + roi_h), step=step)
    vals = EditValues()
    actual = render_region(linear, vals, req, workers=1)
    ref = _whole_roi_box_reference(linear, vals, req)
    np.testing.assert_array_equal(actual, ref, err_msg=f"tie roi_h={roi_h} step={step}")


def test_render_region_reduced_nondivisible_composed_cancel_and_no_full_alloc(monkeypatch) -> None:
    from concurrent.futures import CancelledError
    import threading
    import photocoach.preview as preview_mod
    from photocoach.preview import DetailRequest, render_region
    from photocoach.state import EditValues

    w, h = 840, 633
    linear = _high_contrast_pattern(w, h)
    vals = EditValues()
    req = DetailRequest(1, (w, h), (15, 21, 815, 631), step=7)  # 610 rows, 610 % 7 == 1 (non-divisible).
    ref = _whole_roi_box_reference(linear, vals, req)

    # Cached composed_region reuse matches whole-ROI reference on non-divisible height.
    composed = linear[21:631, 15:815].copy()
    cached = render_region(linear, vals, req, composed_region=composed, composed_rect=req.rect, workers=4)
    np.testing.assert_array_equal(cached, ref)

    # Each render_edit call stays strip-bounded (never allocates the full native ROI).
    max_strip_rows = 0
    strip_calls = 0
    orig_edit = preview_mod._DEFAULT_RENDER_EDIT

    def spy_edit(region, edit_values, **kwargs):
        nonlocal max_strip_rows, strip_calls
        strip_calls += 1
        max_strip_rows = max(max_strip_rows, region.shape[0])
        return orig_edit(region, edit_values, **kwargs)

    monkeypatch.setattr(preview_mod, "render_edit", spy_edit)
    out = render_region(linear, vals, req, workers=1)
    np.testing.assert_array_equal(out, ref)
    assert strip_calls > 1
    assert max_strip_rows <= 130  # bounded strip height on non-divisible 610-row ROI

    # Mid-strip cancellation on the corrected non-divisible path raises CancelledError.
    cancel = threading.Event()
    calls_before_cancel = 0

    def cancel_after_first(region, edit_values, **kwargs):
        nonlocal calls_before_cancel
        calls_before_cancel += 1
        res = orig_edit(region, edit_values, **kwargs)
        if calls_before_cancel == 1:
            cancel.set()
        return res

    monkeypatch.setattr(preview_mod, "render_edit", cancel_after_first)
    with pytest.raises(CancelledError):
        render_region(linear, vals, req, cancel=cancel, workers=4)
    assert calls_before_cancel >= 1


def test_preview_engine_render_trial_values_and_detail_nondivisible(tmp_path) -> None:
    import math
    from photocoach.app import PreviewEngine, ProbeState
    from photocoach.gradients import RadialGradient
    from photocoach.imaging import DecodedPhoto, RawOptions
    from photocoach.preview import DetailRequest
    from photocoach.state import EditValues

    w, h = 1600, 1067  # render_trial_values picks step=ceil(1600/768)=3; 1067 % 3 == 2.
    linear = _high_contrast_pattern(w, h)
    linear.setflags(write=False)
    photo_id = "r25-synth-id"
    photo = DecodedPhoto(
        source_path=tmp_path / "dummy.arw",
        linear_rgb=linear,
        metadata={
            "sha256": photo_id,
            "visible_size": (w, h),
            "output_size": (w, h),
            "half_size": False,
            "orientation_flip": 0,
        },
        options=RawOptions(),
        half_size=False,
    )

    engine = PreviewEngine()
    engine._cache_get = lambda *args, **kwargs: photo
    state = ProbeState(photo_id=photo_id, source_path=tmp_path / "dummy.arw", session_id="s1")

    vals_none = EditValues(base_rendering="natural_v1")
    vals_edge = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            RadialGradient(
                id="corner", name="Corner", start=(0.01, 0.01), end=(0.06, 0.06),
                exposure_ev=1.0, feather=0.25, edge_aware=True,
            ),
        ),
    )

    trial_none = engine.render_trial_values(state, vals_none, source_size=(w, h))
    trial_edge = engine.render_trial_values(state, vals_edge, source_size=(w, h))
    req_trial = DetailRequest(0, (w, h), (0, 0, w, h), step=3, source_size=(w, h))
    np.testing.assert_array_equal(trial_none, _whole_roi_box_reference(linear, vals_none, req_trial))
    np.testing.assert_array_equal(trial_edge, _whole_roi_box_reference(linear, vals_edge, req_trial))
    outside_row = math.ceil((0.12 * h) / 3) + 2
    np.testing.assert_array_equal(trial_edge[outside_row:], trial_none[outside_row:])

    crop_rect = (37, 53, 1537, 1055)  # h=1002, 1002 % 7 == 1.
    req_crop = DetailRequest(1, (w, h), crop_rect, step=7, source_size=(w, h))
    det_none = engine.detail(state.with_values(vals_none), req_crop, include_metadata=False)[0]
    det_edge = engine.detail(state.with_values(vals_edge), req_crop, include_metadata=False)[0]
    np.testing.assert_array_equal(det_none, _whole_roi_box_reference(linear, vals_none, req_crop))
    np.testing.assert_array_equal(det_edge, _whole_roi_box_reference(linear, vals_edge, req_crop))
    outside_crop_row = math.ceil((0.12 * h) / 7) + 2
    np.testing.assert_array_equal(det_edge[outside_crop_row:], det_none[outside_crop_row:])

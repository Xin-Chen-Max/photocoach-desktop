"""Pixel equivalence, cache lifetime and combined-memory regression tests."""
from dataclasses import replace
import hashlib
import weakref

import numpy as np
import pytest

from photocoach.adjustments import render_photo
from photocoach.composition import Composition, output_size
from photocoach.detail_cache import DetailGeometryCache, GEOMETRY_CACHE_BYTES
from photocoach.imaging import DecodedPhoto, RawOptions, quantize_srgb
from photocoach.preview import DetailRequest, render_region
from photocoach.state import EditValues, EditState


def cached_region(cache, image, composition, rect, *, identity="sample", budget=GEOMETRY_CACHE_BYTES):
    return cache.region(image, identity, composition, rect, max_bytes=budget, reserve=lambda n: None)


@pytest.mark.parametrize("angle", [-15, -3.25, 4.75, 15])
@pytest.mark.parametrize("step", [1, 2, 3])
def test_cached_native_geometry_keeps_export_pixels_and_box_phase(angle, step):
    image = np.random.default_rng(17).random((391, 507, 3), dtype=np.float32)
    image.setflags(write=False)
    composition = Composition((.08, .12, .92, .94), angle)
    values = EditValues(exposure_ev=.35, highlights=-.75, shadows=.65, contrast=.2,
                        saturation=1.12, rgb_curve=((0, 0), (.45, .52), (1, 1)),
                        composition=composition)
    size = output_size((507, 391), composition)
    cache = DetailGeometryCache()
    full = quantize_srgb(render_photo(image, values))
    for rect in [(37, 21, 204, 170), (30, 16, 197, 165),
                 (size[0]-173, size[1]-143, size[0], size[1])]:
        request = DetailRequest(1, size, rect, step)
        region = cached_region(cache, image, composition, rect)
        cached = render_region(image, values, request, composed_region=region)
        np.testing.assert_array_equal(cached, render_region(image, values, request))
        if step == 1:
            l, t, r, b = rect
            np.testing.assert_array_equal(cached, full[t:b, l:r])
    assert cache.hits >= 1


def test_patch_owns_memory_reuses_nearby_pan_and_invalidates_dependencies():
    cache = DetailGeometryCache()
    image = np.ones((900, 1200, 3), np.float32)
    source = weakref.ref(image)
    composition = Composition(angle=4)
    rect = (300, 300, 501, 449)
    first = cached_region(cache, image, composition, rect)
    assert not first.flags.writeable and cache._pixels.flags.owndata
    assert not np.shares_memory(first, image)
    nearby = cached_region(cache, image, composition, (307, 305, 508, 454))
    assert np.shares_memory(first, nearby) and cache.builds == 1 and cache.hits == 1
    cached_region(cache, image, composition, (800, 300, 1001, 449))
    assert cache.builds == 2
    cached_region(cache, image, composition, rect, identity="other-WB")
    assert cache.builds == 3
    cached_region(cache, image, Composition(angle=5), rect, identity="other-WB")
    assert cache.builds == 4
    replacement = image.copy()
    cached_region(cache, replacement, Composition(angle=5), rect, identity="other-WB")
    assert cache.builds == 5  # Same logical identity, new decode allocation.
    del image
    assert source() is None  # Returned patch views do not pin the source either.
    cache.clear()
    assert cache.retained_bytes == 0


def test_patch_shrinks_padding_or_falls_back_without_changing_supported_images():
    cache = DetailGeometryCache()
    image = np.ones((500, 700, 3), np.float32)
    composition = Composition(angle=3)
    rect = (200, 200, 300, 300)
    reserve_calls = []
    region = cache.region(image, "sample", composition, rect,
                          max_bytes=120_000, reserve=reserve_calls.append)
    assert region.shape == (100, 100, 3)
    assert reserve_calls == [120_000] and cache.retained_bytes == 120_000
    assert cached_region(cache, image, composition, rect, budget=119_999) is None
    assert cache.retained_bytes == 0
    assert cached_region(cache, image, Composition((.1, .1, .9, .9)), rect) is None
    assert cached_region(cache, image.astype(np.float64), composition, rect) is None


def test_optional_cache_allocation_failure_uses_uncached_renderer(monkeypatch):
    import photocoach.detail_cache as module
    image = np.ones((500, 700, 3), np.float32)
    cache = DetailGeometryCache()
    def allocation_failed(*args, **kwargs):
        raise MemoryError("simulated allocation failure")
    monkeypatch.setattr(module.np, "empty", allocation_failed)
    assert cached_region(cache, image, Composition(angle=4), (10, 10, 50, 50)) is None
    assert cache.retained_bytes == 0


def test_engine_budget_reuse_wb_source_and_clear(monkeypatch, tmp_path):
    import photocoach.app as desktop
    import photocoach.imaging as imaging

    budget = 4_000_000
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", budget)
    monkeypatch.setattr(desktop, "SMALL_RESERVE_BYTES", 256*192*12)
    engine = desktop.PreviewEngine()
    path = tmp_path / "synthetic.ARW"
    path.write_bytes(b"synthetic source")
    def decode(source, options, *, half_size):
        assert engine._geometry.retained_bytes == 0  # Before any RAW allocation.
        size = (256, 192) if half_size else (512, 384)
        image = np.full((size[1], size[0], 3), .15*options.wb_gains[0], np.float32)
        image.setflags(write=False)
        metadata = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "visible_size": [512, 384], "output_size": list(size),
                    "half_size": half_size, "orientation_flip": 0}
        return DecodedPhoto(image, metadata, options, half_size, source)
    monkeypatch.setattr(imaging, "decode_raw", decode)
    photo, _ = engine.load(path)
    state = EditState(photo.metadata["sha256"], path, "session", composition=Composition(angle=3.25))
    del photo  # No external decoded references in a real serial worker.
    size = output_size((512, 384), state.composition)
    request = DetailRequest(1, size, (100, 100, 250, 220), source_size=(512, 384))
    engine.detail(state, request)
    assert engine.retained_bytes <= budget
    assert engine._geometry.retained_bytes > 0
    assert len(engine.cache._entries) == 1  # LRU half decode made room for patch.
    decodes = engine.cache.decode_count
    for contrast in [.1, .2, -.1]:
        engine.detail(replace(state, contrast=contrast), request)
        assert engine.retained_bytes <= budget
    assert engine.cache.decode_count == decodes and engine._geometry.hits == 3
    changed_wb = replace(state, raw_options=RawOptions("custom", (1.1, 1, 1)))
    engine.detail(changed_wb, request)
    assert engine.cache.decode_count == decodes+1 and engine.retained_bytes <= budget
    engine.detail(replace(changed_wb, compare_baseline=True), request)
    assert engine.cache.decode_count == decodes+2 and engine.retained_bytes <= budget
    engine.render(state)
    assert engine._geometry.retained_bytes == 0 and engine.retained_bytes <= budget
    engine.detail(state, request)
    path.write_bytes(b"different synthetic source bytes")
    with pytest.raises(RuntimeError, match="source file has changed"):
        engine.detail(state, request)
    assert engine._geometry.retained_bytes == 0 and engine.retained_bytes <= budget
    engine.clear()
    assert engine.retained_bytes == 0


@pytest.mark.parametrize("mode", ["detail", "edge_mask", "both"])
def test_detail_geometry_cache_reuses_halo_regions_for_detail_and_edge_masks(monkeypatch, tmp_path, mode):
    import photocoach.app as desktop
    import photocoach.imaging as imaging
    from photocoach.detail import CAMERA_RAW_DETAIL
    from photocoach.gradients import RadialGradient
    from photocoach.lens import LensCorrections

    rng = np.random.default_rng(1501)
    full_linear = rng.uniform(0.02, 0.88, (360, 520, 3)).astype(np.float32)
    full_linear.setflags(write=False)
    half_linear = full_linear[::2, ::2].copy()
    half_linear.setflags(write=False)

    path = tmp_path / "halo_cache.ARW"
    path.write_bytes(b"halo-cache-raw")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def decode(source, options, *, half_size):
        arr = half_linear if half_size else full_linear
        meta = {
            "sha256": digest,
            "visible_size": [520, 360],
            "output_size": [arr.shape[1], arr.shape[0]],
            "half_size": half_size,
            "orientation_flip": 0,
        }
        return DecodedPhoto(arr, meta, options, half_size, source)

    monkeypatch.setattr(imaging, "decode_raw", decode)
    engine = desktop.PreviewEngine()
    engine.load(path)

    comp = Composition((0.02, 0.02, 0.98, 0.98), angle=3.25)
    sz = output_size((520, 360), comp)
    detail_ctrl = CAMERA_RAW_DETAIL if mode in ("detail", "both") else EditValues().detail
    masks = (
        (RadialGradient("r1", "Subject", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.35, edge_aware=True),)
        if mode in ("edge_mask", "both")
        else ()
    )
    state = EditState(
        digest,
        path,
        "halo-session",
        composition=comp,
        lens_corrections=LensCorrections(distortion=18.0),
        detail=detail_ctrl,
        local_gradients=masks,
    )
    rect0 = (120, 80, 340, 240)
    rect_pan = (144, 104, 364, 264)
    req0 = DetailRequest(1, sz, rect0, step=1, source_size=(520, 360))
    req_pan = DetailRequest(2, sz, rect_pan, step=1, source_size=(520, 360))

    px0, _, _ = engine.detail(state, req0)
    assert engine._geometry.builds == 1
    assert engine._geometry.hits == 0
    np.testing.assert_array_equal(px0, render_region(full_linear, state.values, req0))
    full_u8 = quantize_srgb(render_photo(full_linear, state.values))
    np.testing.assert_array_equal(px0, full_u8[rect0[1]:rect0[3], rect0[0]:rect0[2]])

    # Warm tonal edit reuses the cached halo-padded geometry patch (0 extra builds).
    edited = replace(state, exposure_ev=0.45, contrast=0.15)
    px_edit, _, _ = engine.detail(edited, req0)
    assert engine._geometry.builds == 1
    assert engine._geometry.hits == 1
    np.testing.assert_array_equal(px_edit, render_region(full_linear, edited.values, req0))

    # Nearby 24px pan falls inside margin=128 around halo-padded geom_rect -> hit!
    px_pan, _, _ = engine.detail(edited, req_pan)
    assert engine._geometry.builds == 1
    assert engine._geometry.hits == 2
    np.testing.assert_array_equal(px_pan, render_region(full_linear, edited.values, req_pan))
    engine.clear()


def test_preview_engine_budget_and_decoded_cache_eviction_counter(monkeypatch, tmp_path):
    import photocoach.app as desktop
    import photocoach.imaging as imaging
    from photocoach.detail import CAMERA_RAW_DETAIL
    from photocoach.gradients import RadialGradient
    from photocoach.lens import LensCorrections

    budget = 4_200_000
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", budget)
    monkeypatch.setattr(desktop, "SMALL_RESERVE_BYTES", 256 * 192 * 12)
    engine = desktop.PreviewEngine()
    path = tmp_path / "budget.ARW"
    path.write_bytes(b"budget-raw")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def decode(source, options, *, half_size):
        size = (256, 192) if half_size else (512, 384)
        arr = np.full((size[1], size[0], 3), 0.2 * options.wb_gains[0], np.float32)
        arr.setflags(write=False)
        meta = {
            "sha256": digest,
            "visible_size": [512, 384],
            "output_size": list(size),
            "half_size": half_size,
            "orientation_flip": 0,
        }
        return DecodedPhoto(arr, meta, options, half_size, source)

    monkeypatch.setattr(imaging, "decode_raw", decode)
    engine.load(path)
    state = EditState(
        digest,
        path,
        "budget-session",
        composition=Composition(angle=3.25),
        lens_corrections=LensCorrections(distortion=12.0),
        local_gradients=(RadialGradient("g1", "Mask", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.2, edge_aware=True),),
    )
    sz = output_size((512, 384), state.composition)
    req = DetailRequest(1, sz, (100, 100, 260, 220), source_size=(512, 384), adjusting_edge=160)
    engine.adjusting(state, req)
    assert engine.retained_bytes <= budget

    # Switch to combined detail + edge-aware halo and clear stale adjusting buffer if tight.
    det_state = replace(state, detail=CAMERA_RAW_DETAIL)
    engine.detail(det_state, req)
    assert engine.retained_bytes <= budget
    assert engine._geometry.retained_bytes > 0
    assert engine.cache.eviction_count >= 1

    # Custom WB full-size detail replaces the prior full reconstruction and increments eviction_count.
    evictions_before = engine.cache.eviction_count
    wb_state = replace(det_state, raw_options=RawOptions("custom", (1.25, 1.0, 0.9)))
    engine.detail(wb_state, req)
    assert engine.retained_bytes <= budget
    assert engine.cache.eviction_count > evictions_before
    engine.clear()
    assert engine.retained_bytes == 0


def test_render_region_composed_rect_validation_and_unpadded_halo_fallback():
    from photocoach.detail import CAMERA_RAW_DETAIL

    rng = np.random.default_rng(1502)
    linear = rng.uniform(0.05, 0.85, (180, 260, 3)).astype(np.float32)
    linear.setflags(write=False)
    comp = Composition(angle=3.0)
    sz = output_size((260, 180), comp)
    rect = (40, 30, 180, 140)
    req = DetailRequest(1, sz, rect, step=1)

    with pytest.raises(ValueError, match="Cached geometry differs"):
        render_region(linear, EditValues(composition=comp), req, composed_region=np.zeros((10, 10, 3), np.float32))
    with pytest.raises(ValueError, match="Cached geometry differs"):
        render_region(
            linear,
            EditValues(composition=comp),
            req,
            composed_region=np.zeros((110, 140, 3), np.float32),
            composed_rect=(0, 0, sz[0] + 1, sz[1]),
        )

    # Passing unpadded composed_region (for rect) when halo > 0 falls back safely without slicing errors.
    unpadded = np.zeros((rect[3] - rect[1], rect[2] - rect[0], 3), np.float32)
    values = EditValues(composition=comp, detail=CAMERA_RAW_DETAIL)
    actual = render_region(linear, values, req, composed_region=unpadded, workers=1)
    expected = render_region(linear, values, req, workers=1)
    np.testing.assert_array_equal(actual, expected)

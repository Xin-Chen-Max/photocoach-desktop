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


def test_round52_geometry_cache_precancel_validation_and_overlap_pan_reuse(monkeypatch):
    from concurrent.futures import CancelledError
    import threading
    import photocoach.detail_cache as dc_mod
    from photocoach.composition import sample_composition

    rng = np.random.default_rng(5202)
    linear = rng.uniform(0.03, 0.90, (700, 960, 3)).astype(np.float32)
    linear.setflags(write=False)
    comp = Composition((0.02, 0.02, 0.98, 0.98), angle=3.25)
    dist = 16.0
    sz = output_size((960, 700), comp)
    gc = DetailGeometryCache()

    # 1. Invalid budget types rejected cleanly.
    for bad in (True, 1.5, "100"):
        with pytest.raises(ValueError, match="geometry cache budget"):
            gc.region(linear, "id", comp, (10, 10, 100, 100), max_bytes=bad, reserve=lambda _: None, distortion=dist)
    for bad_t in (True, -1, 2.5):
        with pytest.raises(ValueError, match="transient geometry cache budget"):
            gc.region(
                linear, "id", comp, (10, 10, 100, 100),
                max_bytes=16 * 1024 * 1024, max_transient_bytes=bad_t, reserve=lambda _: None, distortion=dist,
            )

    # 2. Pre-cancelled region() must have zero side effects (no clear, no reserve, no hits bump).
    r0 = (150, 150, 450, 370)
    gc.region(linear, "id", comp, r0, max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist)
    warm_bytes = gc.retained_bytes
    warm_hits = gc.hits
    warm_builds = gc.builds
    assert warm_bytes > 0
    reserves = []
    pre_cancel = threading.Event()
    pre_cancel.set()
    with pytest.raises(CancelledError):
        gc.region(
            linear, "id", comp, (450, 200, 750, 420),
            max_bytes=32 * 1024 * 1024, reserve=reserves.append, distortion=dist, cancel=pre_cancel,
        )
    assert gc.retained_bytes == warm_bytes
    assert gc.hits == warm_hits
    assert gc.builds == warm_builds
    assert reserves == []

    # 3. Horizontal, vertical, and diagonal overlapping pans reuse pixels bit-exactly (0 ULP).
    pans = [
        (330, 150, 630, 370),  # +180px horizontal (misses 128px margin, high overlap)
        (330, 310, 630, 530),  # +160px vertical
        (180, 170, 480, 390),  # diagonal back
    ]
    reuses_before = gc.partial_reuses
    for r_pan in pans:
        got = gc.region(
            linear, "id", comp, r_pan,
            max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist,
        )
        ref = sample_composition(linear, comp, rect=r_pan, distortion=dist, workers=1)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
    assert gc.partial_reuses == reuses_before + len(pans)

    # 4. Tight max_transient_bytes avoids dual-buffer peak and cleanly falls back to single-buffer rebuild.
    reuses_tight = gc.partial_reuses
    seen_reserves = []
    r_tight = (360, 170, 660, 390)
    got_tight = gc.region(
        linear, "id", comp, r_tight,
        max_bytes=32 * 1024 * 1024,
        max_transient_bytes=gc.retained_bytes,  # cannot hold old + new simultaneously
        reserve=seen_reserves.append,
        distortion=dist,
    )
    assert gc.partial_reuses == reuses_tight
    assert len(seen_reserves) == 1 and seen_reserves[0] == gc.retained_bytes
    np.testing.assert_array_equal(
        got_tight.view(np.uint32),
        sample_composition(linear, comp, rect=r_tight, distortion=dist, workers=1).view(np.uint32),
    )

    # 5. MemoryError during dual-buffer allocation falls back cleanly to single-buffer rebuild.
    orig_empty = dc_mod.np.empty
    target_alloc_calls = 0
    reuses_before_oom = gc.partial_reuses

    def fail_first_target_empty(shape, *args, **kwargs):
        nonlocal target_alloc_calls
        if isinstance(shape, tuple) and len(shape) == 3 and shape[2] == 3 and shape[0] >= 220 and shape[1] >= 300:
            target_alloc_calls += 1
            if target_alloc_calls == 1:
                raise MemoryError("simulated dual-buffer OOM")
        return orig_empty(shape, *args, **kwargs)

    r_oom = (200, 170, 500, 390)
    with monkeypatch.context() as mp:
        mp.setattr(dc_mod.np, "empty", fail_first_target_empty)
        got_oom = gc.region(
            linear, "id", comp, r_oom,
            max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist,
        )
    assert got_oom is not None and target_alloc_calls == 2 and gc.partial_reuses == reuses_before_oom
    np.testing.assert_array_equal(
        got_oom.view(np.uint32),
        sample_composition(linear, comp, rect=r_oom, distortion=dist, workers=1).view(np.uint32),
    )

    # 6. Mid-strip cancellation during incremental reuse leaves cache cleanly cleared (0 retained bytes).
    cancel_mid = threading.Event()
    calls_mid = 0

    def cancel_after_reserve(n):
        nonlocal calls_mid
        calls_mid += 1
        cancel_mid.set()

    with pytest.raises(CancelledError):
        gc.region(
            linear, "id", comp, (380, 170, 680, 390),
            max_bytes=32 * 1024 * 1024, reserve=cancel_after_reserve, distortion=dist, cancel=cancel_mid,
        )
    assert calls_mid == 1
    assert gc.retained_bytes > 0  # Cancelled before old buffer was cleared.

    # Cancel during strip fill (after old buffer copy/clear) leaves retained_bytes == 0.
    gc.region(linear, "id", comp, (220, 170, 520, 390), max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist)

    class _CancelOnCheck5:
        def __init__(self):
            self.n = 0

        def is_set(self):
            self.n += 1
            return self.n >= 5

    with pytest.raises(CancelledError):
        gc.region(
            linear, "id", comp, (380, 220, 680, 440),
            max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist, cancel=_CancelOnCheck5(),
        )
    assert gc.retained_bytes == 0

    # 7. Below-25% overlap skips partial reuse; MemoryError inside edge-strip fill clears cache and returns None.
    gc.region(linear, "id", comp, (0, 0, 260, 220), max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist)
    reuses_low = gc.partial_reuses
    gc.region(linear, "id", comp, (sz[0] - 260, sz[1] - 220, sz[0], sz[1]), max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist)
    assert gc.partial_reuses == reuses_low
    assert gc.retained_bytes > 0

    import photocoach.scratch as scratch_mod
    gc.region(linear, "id", comp, (220, 170, 520, 390), max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist)
    with monkeypatch.context() as mp:
        mp.setattr(scratch_mod.Scratch, "get", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("strip scratch OOM")))
        got_strip_oom = gc.region(
            linear, "id", comp, (380, 220, 680, 440),
            max_bytes=32 * 1024 * 1024, reserve=lambda _: None, distortion=dist,
        )
    assert got_strip_oom is None
    assert gc.retained_bytes == 0


def test_round52_preview_engine_single_full_decode_and_tight_budget_priority(monkeypatch, tmp_path):
    import photocoach.app as desktop
    import photocoach.imaging as imaging
    from photocoach.detail import CAMERA_RAW_DETAIL
    from photocoach.lens import LensCorrections
    from photocoach.project import snapshot_project, write_project
    from photocoach.state import StateStore

    path = tmp_path / "single_decode.ARW"
    path.write_bytes(b"round52-single-decode")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rng = np.random.default_rng(5203)
    full_arr = rng.uniform(0.05, 0.85, (384, 512, 3)).astype(np.float32)
    half_arr = full_arr[::2, ::2].copy()
    full_arr.setflags(write=False)
    half_arr.setflags(write=False)
    decode_log: list[tuple[RawOptions, bool]] = []

    def fake_decode(source, options=RawOptions(), *, half_size=True, cancel=None):
        decode_log.append((options, half_size))
        arr = half_arr if half_size else full_arr
        file_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        meta = {
            "sha256": file_digest,
            "photo_id": file_digest,
            "visible_size": [512, 384],
            "output_size": [arr.shape[1], arr.shape[0]],
            "half_size": half_size,
            "orientation_flip": 0,
        }
        return DecodedPhoto(arr, meta, options, half_size, source)

    monkeypatch.setattr(imaging, "decode_raw", fake_decode)

    # 1. Cold render(detail.active) performs exactly 1 full_size decode (0 throwaway half decodes).
    eng = desktop.PreviewEngine()
    st_det = EditState(digest, path, "s52", base_rendering="natural_v1", detail=CAMERA_RAW_DETAIL)
    px_det, _, _ = eng.render(st_det)
    assert decode_log == [(RawOptions(), False)]
    np.testing.assert_array_equal(
        px_det, render_region(full_arr, st_det.values, DetailRequest(0, (512, 384), (0, 0, 512, 384), 1, (512, 384)))
    )

    # 2. WB change with detail.active performs exactly 1 full_size decode.
    decode_log.clear()
    st_wb = replace(st_det, raw_options=RawOptions("custom", (1.2, 1.0, 0.9)))
    eng.render(st_wb)
    assert decode_log == [(st_wb.raw_options, False)]

    # 3. render_reference with detail-active snapshot performs exactly 1 full_size decode.
    from photocoach.snapshots import EditSnapshot
    snap_det = EditSnapshot("s-det", "Detail", "2026-12-20T00:00:00+00:00", st_det.values)
    decode_log.clear()
    eng.clear()
    eng.render_reference(st_wb, ref_snapshot=snap_det)
    assert decode_log == [(RawOptions(), False)]

    # 4. inspect_region_100pct with custom WB from loaded camera half performs 1 full_size decode.
    decode_log.clear()
    eng.clear()
    eng.load(path)
    decode_log.clear()
    eng.inspect_region_100pct(st_wb, 0.5, 0.5, 128, apply_current_edits=True)
    assert decode_log == [(st_wb.raw_options, False)]

    # 5. Cold load_project(detail.active) performs exactly 1 full_size decode.
    store = StateStore()
    store.activate(path, digest, base_rendering="natural_v1")
    store.set_parameter("detail", CAMERA_RAW_DETAIL)
    proj_path = tmp_path / "detail.photocoach"
    write_project(proj_path, snapshot_project(store))
    decode_log.clear()
    eng.clear()
    _, px_proj, _ = eng.load_project(proj_path)
    assert decode_log == [(RawOptions(), False)]
    np.testing.assert_array_equal(px_proj, px_det)

    # 6. Tampered source (both corrupt bytes and oversized valid header) raises RuntimeError("The source file has changed...").
    eng.clear()
    path.write_bytes(b"tampered-bytes-round52")
    with pytest.raises(RuntimeError, match="source file has changed"):
        eng.render(st_det)
    path.write_bytes(b"tampered-oversized-round52")
    oversized_req = DetailRequest(1, (8000, 6000), (0, 0, 100, 100), 1, (8000, 6000))
    with pytest.raises(RuntimeError, match="source file has changed"):
        eng.detail(replace(st_det, composition=Composition()), oversized_req)
    path.write_bytes(b"round52-single-decode")

    # 7. PreviewEngine.detail() prunes stale distortion _adjusting_pixels and drops _adjusting_pixels when existing_geom is tight.
    eng_dist = desktop.PreviewEngine()
    st_dist = EditState(digest, path, "sd", composition=Composition(angle=2.0), lens_corrections=LensCorrections(distortion=10.0))
    sz_d = output_size((512, 384), st_dist.composition)
    req_d = DetailRequest(1, sz_d, (50, 50, 250, 200), source_size=(512, 384), adjusting_edge=160)
    eng_dist.detail(st_dist, req_d)
    eng_dist.adjusting(st_dist, req_d)
    assert eng_dist._adjusting_pixels is not None
    eng_dist.detail(replace(st_dist, lens_corrections=LensCorrections(distortion=20.0)), req_d)
    assert eng_dist._adjusting_pixels is None

    # Tight existing_geom > avail_with_temp drops disposable _adjusting_pixels while retaining warm geometry.
    eng_keep = desktop.PreviewEngine()
    eng_keep.detail(st_dist, req_d)
    warm_g = eng_keep._geometry.retained_bytes
    eng_keep._adjusting_pixels = np.zeros((100, 100, 3), np.float32)  # 120,000 B
    eng_keep._adjusting_key = (
        digest, st_dist.raw_options, False, id(eng_keep.cache.peek_loaded(digest, st_dist.raw_options).linear_rgb),
        st_dist.composition, sz_d, req_d.rect, 160, st_dist.lens_corrections.distortion,
    )
    tight_keep_budget = full_arr.nbytes + warm_g + 60_000
    with monkeypatch.context() as mp:
        mp.setattr(desktop, "LINEAR_CACHE_BYTES", tight_keep_budget)
        eng_keep.detail(st_dist, req_d)
    assert eng_keep._adjusting_pixels is None
    assert eng_keep._geometry.retained_bytes == warm_g

    # 8. PreviewEngine.photo() never passes negative trim_to and drops disposable _adjusting_pixels first.
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", 1_000_000)
    monkeypatch.setattr(desktop, "SMALL_RESERVE_BYTES", 200_000)
    eng_tight = desktop.PreviewEngine()
    eng_tight.photo(path, RawOptions())
    eng_tight._adjusting_pixels = np.zeros((192, 256, 3), np.float32)  # 589,824 B
    eng_tight._adjusting_key = (digest, RawOptions(), True, 0, Composition(), (512, 384), (0, 0, 512, 384), 256, 0.0)
    photo_t, _ = eng_tight.photo(path, RawOptions())
    assert photo_t is not None
    assert eng_tight._adjusting_pixels is None
    assert eng_tight.retained_bytes <= 1_000_000

    # 9. PreviewEngine.detail() skips partial reuse when tight (0 half evictions) and triggers it when headroom allows.
    half_b = half_arr.nbytes
    full_b = full_arr.nbytes
    eng_pan = desktop.PreviewEngine()
    eng_pan.load(path)
    comp_p = Composition(angle=3.0)
    sz_p = output_size((512, 384), comp_p)
    st_p = EditState(digest, path, "sp", composition=comp_p)
    r_p0 = (60, 60, 260, 220)
    r_p1 = (200, 60, 400, 220)
    tight_budget = half_b * 2 + full_b + 2_000_000
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", tight_budget)
    monkeypatch.setattr(desktop, "SMALL_RESERVE_BYTES", half_b)
    eng_pan.cache.max_bytes = tight_budget - half_b
    eng_pan.detail(st_p, DetailRequest(1, sz_p, r_p0, source_size=(512, 384)))
    evictions_before = eng_pan.cache.eviction_count
    eng_pan.detail(st_p, DetailRequest(2, sz_p, r_p1, source_size=(512, 384)))
    assert eng_pan.retained_bytes <= tight_budget
    assert eng_pan.cache.eviction_count == evictions_before
    assert eng_pan._geometry.partial_reuses == 0

    roomy_budget = half_b * 2 + full_b + 12_000_000
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", roomy_budget)
    eng_pan.cache.max_bytes = roomy_budget - half_b
    eng_pan.detail(st_p, DetailRequest(3, sz_p, r_p0, source_size=(512, 384)))
    assert eng_pan._geometry.partial_reuses == 1
    assert eng_pan.retained_bytes <= roomy_budget

    # 10. render_reference() drops disposable _adjusting_pixels before evicting DecodedCache.
    eng_ref = desktop.PreviewEngine()
    eng_ref.load(path)
    eng_ref._adjusting_pixels = np.zeros((192, 256, 3), np.float32)
    eng_ref._adjusting_key = (digest, RawOptions(), True, 0, Composition(), (512, 384), (0, 0, 512, 384), 256, 0.0)
    monkeypatch.setattr(desktop, "LINEAR_CACHE_BYTES", half_b * 2 + 100_000)
    ev_ref = eng_ref.cache.eviction_count
    eng_ref.render_reference(EditState(digest, path, "sr", exposure_ev=0.5))
    assert eng_ref._adjusting_pixels is None
    assert eng_ref.cache.eviction_count == ev_ref

"""Tests for Phase 1: Camera As-Shot embedded JPEG comparison, isolated RAW baseline, uncropped view & Trial Compare."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from PySide6.QtCore import Qt

from photocoach import app as desktop
from photocoach.app import (
    DEFAULT_BASELINE_RENDERING,
    PreviewEngine,
    baseline_render_spec,
    display_render_spec,
)
from photocoach.coach import CoachFeedback
from photocoach.coach_actions import CoachAction
from photocoach.coach_agent import AgentReport
from photocoach.coach_view import CoachResponsePanel
from photocoach.composition import Composition
from photocoach.i18n import set_global_language
from photocoach.imaging import (
    CameraPreviewResult,
    DecodedPhoto,
    RawOptions,
    _apply_libraw_flip,
    align_preview_to_composition,
    extract_camera_preview,
)
from photocoach.white_balance import sensor_position
from photocoach.lens import LensCorrections
from photocoach.settings import SettingsStore
from photocoach.state import EditValues, StateStore


def _jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_extract_camera_preview_embedded_jpeg_orientation_and_fallback(tmp_path: Path, monkeypatch):
    import rawpy

    src = tmp_path / "shot.ARW"
    src.write_bytes(b"fake-raw")
    # 60x40 landscape RGB thumbnail (distinct red left, blue right)
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :30] = (220, 40, 40)
    rgb[:, 30:] = (40, 80, 220)
    jpeg = _jpeg_bytes(rgb)

    class _FakeRaw:
        def __init__(self, flip=0, fmt=rawpy.ThumbFormat.JPEG, data=jpeg, raise_err=None):
            self.sizes = SimpleNamespace(flip=flip)
            self._fmt = fmt
            self._data = data
            self._raise_err = raise_err

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            if self._raise_err is not None:
                raise self._raise_err
            return SimpleNamespace(format=self._fmt, data=self._data)

    # 1. Embedded JPEG extraction without rotation.
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(flip=0))
    res = extract_camera_preview(src, expected_size=(600, 400))
    assert res.source_kind == "embedded_jpeg"
    assert res.fallback_reason == ""
    assert res.pixels is not None and res.pixels.shape == (40, 60, 3)
    assert not res.pixels.flags.writeable
    assert res.pixels[20, 10, 0] > 180 and res.pixels[20, 50, 2] > 180

    # 2. Portrait RAW flip=6 rotates an unrotated embedded JPEG to match oriented expected_size.
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(flip=6))
    res_rot = extract_camera_preview(src, expected_size=(400, 600))
    assert res_rot.source_kind == "embedded_jpeg"
    assert res_rot.pixels is not None and res_rot.pixels.shape == (60, 40, 3)

    # 3. Missing thumbnail returns explicit unavailable fallback without raising.
    no_thumb = getattr(rawpy, "LibRawNoThumbnailError", RuntimeError)("no thumb")
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(raise_err=no_thumb))
    res_miss = extract_camera_preview(src)
    assert res_miss.pixels is None
    assert res_miss.source_kind == "unavailable"
    assert res_miss.fallback_reason == "missing_thumbnail"

    # 4. Non-RAW suffix safely returns unavailable.
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")
    res_bad = extract_camera_preview(txt)
    assert res_bad.pixels is None and res_bad.source_kind == "unavailable"


def _expected_oriented_pixels(arr: np.ndarray, flip: int) -> np.ndarray:
    out = arr
    if flip & 2:
        out = out[::-1, :]
    if flip & 1:
        out = out[:, ::-1]
    if flip & 4:
        out = np.swapaxes(out, 0, 1)
    return np.ascontiguousarray(out)


def _orientation_grid(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    scale_y = max(1, 240 // max(1, height - 1))
    scale_x = max(1, 240 // max(1, width - 1))
    return np.stack([
        (yy * scale_y).clip(0, 255),
        (xx * scale_x).clip(0, 255),
        ((yy * scale_y + xx * scale_x) // 2).clip(0, 255),
    ], axis=-1).astype(np.uint8)


def _jpeg_bytes_lossless_chroma(rgb: np.ndarray, exif_orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    kwargs = {"format": "JPEG", "quality": 100, "subsampling": 0}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif.tobytes()
    Image.fromarray(rgb, mode="RGB").save(buf, **kwargs)
    return buf.getvalue()


def test_apply_libraw_flip_matches_sensor_position_inverse_for_all_codes():
    h, w = 16, 24
    raw_img = _orientation_grid(h, w)
    for flip in range(8):
        got = _apply_libraw_flip(raw_img, flip)
        exp_shape = (w, h, 3) if (flip & 4) else (h, w, 3)
        assert got.shape == exp_shape, f"flip={flip} shape mismatch"
        eh, ew = exp_shape[:2]
        for py in range(eh):
            for px in range(ew):
                col, row = sensor_position((w, h), flip, Composition(), (px, py))
                assert np.array_equal(got[py, px], raw_img[row, col]), f"flip={flip} mismatch at ({px},{py})"
    for unknown in (-1, 8, 99):
        assert np.array_equal(_apply_libraw_flip(raw_img, unknown), raw_img)


@pytest.mark.parametrize("fmt_name", ["jpeg", "bitmap"])
@pytest.mark.parametrize("flip", list(range(8)))
def test_extract_camera_preview_all_libraw_flips_jpeg_and_bitmap(tmp_path: Path, monkeypatch, fmt_name: str, flip: int):
    import rawpy

    src = tmp_path / "flip.ARW"
    src.write_bytes(b"fake-raw")
    raw_img = _orientation_grid(16, 24)
    if fmt_name == "jpeg":
        data = _jpeg_bytes_lossless_chroma(raw_img)
        with Image.open(io.BytesIO(data)) as im:
            base_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        thumb_fmt = rawpy.ThumbFormat.JPEG
    else:
        data = raw_img
        base_arr = raw_img
        thumb_fmt = rawpy.ThumbFormat.BITMAP

    expected = _expected_oriented_pixels(base_arr, flip)
    exp_size = (expected.shape[1], expected.shape[0])

    class _FakeRaw:
        def __init__(self, stream):
            self.sizes = SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=thumb_fmt, data=data)

    monkeypatch.setattr(rawpy, "imread", _FakeRaw)
    for target in (None, exp_size):
        res = extract_camera_preview(src, expected_size=target)
        assert res.source_kind == f"embedded_{fmt_name}"
        assert res.pixels is not None
        assert res.pixels.flags.c_contiguous and not res.pixels.flags.writeable
        assert res.pixels.shape == expected.shape, f"{fmt_name} flip={flip} target={target}"
        assert np.array_equal(res.pixels, expected), f"{fmt_name} flip={flip} target={target}"


@pytest.mark.parametrize("fmt_name", ["jpeg", "bitmap"])
@pytest.mark.parametrize("expected_size", [(24, 24), (24, 36), (36, 24)])
@pytest.mark.parametrize("flip", [1, 2, 3, 4, 5, 6, 7])
def test_extract_camera_preview_square_raw_and_square_thumbnail(
    tmp_path: Path, monkeypatch, fmt_name: str, expected_size: tuple[int, int], flip: int
):
    import rawpy

    src = tmp_path / "square.ARW"
    src.write_bytes(b"fake-raw")
    raw_img = _orientation_grid(24, 24)
    if fmt_name == "jpeg":
        data = _jpeg_bytes_lossless_chroma(raw_img)
        with Image.open(io.BytesIO(data)) as im:
            base_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        thumb_fmt = rawpy.ThumbFormat.JPEG
    else:
        data = raw_img
        base_arr = raw_img
        thumb_fmt = rawpy.ThumbFormat.BITMAP

    expected = _expected_oriented_pixels(base_arr, flip)

    class _FakeRaw:
        def __init__(self, stream):
            self.sizes = SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=thumb_fmt, data=data)

    monkeypatch.setattr(rawpy, "imread", _FakeRaw)
    res = extract_camera_preview(src, expected_size=expected_size)
    assert res.source_kind == f"embedded_{fmt_name}"
    assert res.pixels is not None
    assert res.pixels.shape == expected.shape
    assert np.array_equal(res.pixels, expected)


@pytest.mark.parametrize("fmt_name", ["jpeg", "bitmap"])
@pytest.mark.parametrize("flip", [4, 5, 6, 7])
def test_extract_camera_preview_does_not_double_flip_preoriented_thumbnail(
    tmp_path: Path, monkeypatch, fmt_name: str, flip: int
):
    import rawpy

    src = tmp_path / "preoriented.ARW"
    src.write_bytes(b"fake-raw")
    # Already-oriented portrait thumbnail matching portrait expected_size.
    portrait = _orientation_grid(24, 16)
    if fmt_name == "jpeg":
        data = _jpeg_bytes_lossless_chroma(portrait)
        with Image.open(io.BytesIO(data)) as im:
            base_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        thumb_fmt = rawpy.ThumbFormat.JPEG
    else:
        data = portrait
        base_arr = portrait
        thumb_fmt = rawpy.ThumbFormat.BITMAP

    class _FakeRaw:
        def __init__(self, stream):
            self.sizes = SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=thumb_fmt, data=data)

    monkeypatch.setattr(rawpy, "imread", _FakeRaw)
    res = extract_camera_preview(src, expected_size=(16, 24))
    assert res.pixels is not None
    assert res.pixels.shape == base_arr.shape
    assert np.array_equal(res.pixels, base_arr)


@pytest.mark.parametrize("flip", [1, 2, 3, 4, 5, 6, 7])
def test_extract_camera_preview_jpeg_exif_orientation_not_double_flipped(
    tmp_path: Path, monkeypatch, flip: int
):
    import rawpy
    from PIL import ImageOps

    src = tmp_path / "exif_tagged.ARW"
    src.write_bytes(b"fake-raw")
    landscape = _orientation_grid(16, 24)
    data = _jpeg_bytes_lossless_chroma(landscape, exif_orientation=6)
    with Image.open(io.BytesIO(data)) as im:
        expected = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    class _FakeRaw:
        def __init__(self, stream):
            self.sizes = SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=data)

    monkeypatch.setattr(rawpy, "imread", _FakeRaw)
    res = extract_camera_preview(src, expected_size=(16, 24))
    assert res.pixels is not None
    assert res.pixels.shape == expected.shape
    assert np.array_equal(res.pixels, expected)


@pytest.mark.parametrize("render", [PreviewEngine.render_reference, PreviewEngine.render_trial_reference])
def test_camera_reference_rejects_replaced_raw_and_recovers(tmp_path, monkeypatch, render):
    import rawpy

    source = tmp_path / "shot.NEF"
    original = b"original"
    source.write_bytes(original)
    stat = source.stat()
    state = StateStore().activate(source, hashlib.sha256(original).hexdigest())
    engine = PreviewEngine()
    reads = []

    def imread(stream):
        reads.append(stream.read())
        pixels = np.full((20, 30, 3), 70 if reads[-1] == original else 180, np.uint8)
        thumb = SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=pixels)
        return nullcontext(SimpleNamespace(sizes=SimpleNamespace(flip=0), extract_thumb=lambda: thumb))

    monkeypatch.setattr(rawpy, "imread", imread)
    source.write_bytes(b"replaced")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(RuntimeError, match="Reopen the photo"):
        render(engine, state, ref_mode="camera_as_shot")
    assert not reads and engine._camera_preview is None and engine._camera_preview_key is None

    source.write_bytes(original)
    for _ in range(2):
        pixels = render(engine, state, ref_mode="camera_as_shot")[0]
        assert not pixels.flags.writeable and np.all(pixels == 70)
    assert reads == [original]


def test_camera_preview_decodes_the_verified_bytes_even_if_path_changes(tmp_path, monkeypatch):
    import rawpy

    source = tmp_path / "shot.ARW"
    source.write_bytes(b"original")
    state = StateStore().activate(source, hashlib.sha256(b"original").hexdigest())

    def imread(stream):
        source.write_bytes(b"replaced")
        assert stream.read() == b"original"
        raise rawpy.LibRawNoThumbnailError("no thumbnail")

    monkeypatch.setattr(rawpy, "imread", imread)
    result = PreviewEngine().camera_preview(state)
    assert result.pixels is None and result.fallback_reason == "missing_thumbnail"


def test_align_preview_to_composition_identity_and_crop():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :100] = (20, 200, 40)
    img[:, 100:] = (200, 30, 180)
    img.setflags(write=False)

    same = align_preview_to_composition(img, Composition())
    assert same is img

    cropped = align_preview_to_composition(
        img,
        Composition(crop=(0.5, 0.0, 1.0, 1.0), angle=0.0),
        source_size=(2000, 1000),
        target_size=(100, 100),
    )
    assert cropped.shape == (100, 100, 3)
    assert not cropped.flags.writeable
    assert int(cropped[50, 50, 0]) > 180 and int(cropped[50, 50, 1]) < 50


def test_baseline_render_spec_isolated_from_edited_base_rendering_and_supports_uncropped():
    store = StateStore()
    state = store.activate(Path("photo.ARW"), "sha-iso", base_rendering="natural_v1")
    store.set_parameter("base_rendering", "neutral_v1")
    store.set_parameter("exposure_ev", 1.5)
    store.set_parameter("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9), angle=3.0))
    store.set_parameter("lens_corrections", LensCorrections(distortion=0.25, vignetting_ev=-0.4))
    cur = store.current
    assert cur is not None
    assert cur.base_rendering == "neutral_v1"

    # Aligned baseline must NOT inherit edited base_rendering='neutral_v1' or exposure/vignette.
    raw_opts, base_vals = baseline_render_spec(cur, uncropped=False)
    assert raw_opts == RawOptions()
    assert base_vals.base_rendering == DEFAULT_BASELINE_RENDERING == "natural_v1"
    assert base_vals.exposure_ev == 0.0
    assert base_vals.composition == cur.composition
    assert base_vals.lens_corrections == LensCorrections(distortion=0.25)

    # Uncropped baseline restores full framing and zero distortion.
    _, uncropped_vals = baseline_render_spec(cur, uncropped=True)
    assert uncropped_vals.base_rendering == DEFAULT_BASELINE_RENDERING
    assert uncropped_vals.composition == Composition()
    assert uncropped_vals.lens_corrections == LensCorrections()

    # display_render_spec respects compare_baseline + uncropped without mutating state.
    store.set_compare(True)
    _, disp_uncropped = display_render_spec(store.current, uncropped=True)
    assert disp_uncropped.composition == Composition()
    assert store.current.values.composition == cur.composition


def test_preview_engine_camera_as_shot_vs_raw_baseline_and_fallback(tmp_path: Path, monkeypatch):
    src = tmp_path / "real.ARW"
    src.write_bytes(b"raw")
    linear = np.full((60, 80, 3), 0.25, dtype=np.float32)
    linear.setflags(write=False)
    meta = {
        "photo_id": "sha-1",
        "sha256": "sha-1",
        "visible_size": [160, 120],
        "output_size": [80, 60],
        "orientation_flip": 0,
        "half_size": True,
    }
    decoded = DecodedPhoto(linear, dict(meta), RawOptions(), True, src)

    engine = PreviewEngine()
    monkeypatch.setattr(engine.cache, "get", lambda *a, **k: decoded)
    monkeypatch.setattr(engine.cache, "peek_loaded", lambda *a, **k: decoded)

    cam_px = np.full((60, 80, 3), (240, 120, 30), dtype=np.uint8)
    cam_px.setflags(write=False)
    monkeypatch.setattr(
        desktop,
        "extract_camera_preview",
        lambda *a, **k: CameraPreviewResult(cam_px, "embedded_jpeg", ""),
    )

    store = StateStore()
    state = store.activate(src, "sha-1", base_rendering="natural_v1")
    store.set_parameter("exposure_ev", 1.2)
    cur = store.current
    assert cur is not None

    # 1. Camera As-Shot reference returns embedded JPEG pixels directly.
    px_cam, _, info_cam = engine.render_reference(cur, None, ref_mode="camera_as_shot")
    assert info_cam["compare_source"] == "embedded_jpeg"
    assert info_cam["compare_fallback_reason"] == ""
    assert tuple(int(v) for v in px_cam[10, 10]) == (240, 120, 30)

    # 2. RAW initial development reference renders RAW pipeline (distinct from embedded JPEG).
    px_raw, _, info_raw = engine.render_reference(cur, None, ref_mode="raw_baseline")
    assert info_raw["compare_source"] == "raw_baseline"
    assert not np.array_equal(px_raw, px_cam)

    # 3. Missing embedded JPEG falls back explicitly to RAW baseline with fallback metadata.
    engine.clear()
    monkeypatch.setattr(
        desktop,
        "extract_camera_preview",
        lambda *a, **k: CameraPreviewResult(None, "unavailable", "missing_thumbnail"),
    )
    px_fb, _, info_fb = engine.render_reference(cur, None, ref_mode="camera_as_shot")
    assert info_fb["compare_source"] == "raw_baseline_fallback"
    assert info_fb["compare_fallback_reason"] == "missing_thumbnail"
    assert np.array_equal(px_fb, px_raw)


def test_camera_as_shot_histogram_cache_isolation_and_zoom_whole_frame(tmp_path: Path, monkeypatch):
    from photocoach.histogram import histogram_from_pixels
    from photocoach.preview import DetailRequest

    src = tmp_path / "hist_iso.ARW"
    src.write_bytes(b"raw")
    linear = np.full((120, 160, 3), (0.12, 0.14, 0.18), dtype=np.float32)
    linear.setflags(write=False)
    meta = {
        "photo_id": "sha-hist-iso",
        "sha256": "sha-hist-iso",
        "visible_size": [160, 120],
        "output_size": [160, 120],
        "orientation_flip": 0,
        "half_size": True,
    }
    decoded_half = DecodedPhoto(linear, dict(meta), RawOptions(), True, src)
    decoded_full = DecodedPhoto(linear, dict(meta, half_size=False), RawOptions(), False, src)

    # Top half: bright clipped warm white; bottom half: dark cool shadow.
    cam_px = np.zeros((120, 160, 3), dtype=np.uint8)
    cam_px[:60, :] = (255, 240, 200)
    cam_px[60:, :] = (5, 10, 20)
    cam_px.setflags(write=False)
    expected_cam_hist = histogram_from_pixels(cam_px, max_edge=512)
    expected_quad_hist = histogram_from_pixels(cam_px[:60, :80], max_edge=512)

    bitmap_px = np.full((120, 160, 3), (40, 180, 90), dtype=np.uint8)
    bitmap_px.setflags(write=False)
    expected_bitmap_hist = histogram_from_pixels(bitmap_px, max_edge=512)

    def make_engine(cam_result: CameraPreviewResult, *, peek_returns=decoded_half) -> PreviewEngine:
        eng = PreviewEngine()
        monkeypatch.setattr(
            eng.cache,
            "get",
            lambda path, opts, half_size=True, **kw: decoded_half if half_size else decoded_full,
        )
        monkeypatch.setattr(eng.cache, "peek_loaded", lambda pid, opts=None: peek_returns)
        monkeypatch.setattr(desktop, "extract_camera_preview", lambda *a, **kw: cam_result)
        return eng

    # Reference true RAW baseline histogram.
    ref_eng = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""))
    ref_store = StateStore()
    ref_st = ref_store.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    _, _, ref_md = ref_eng.render(ref_st)
    true_raw_hist = ref_md["display_histogram"]
    assert true_raw_hist["rgb"] != expected_cam_hist["rgb"]

    # 1. RAW-first must NOT poison Camera As-Shot (default compare_ref_mode).
    eng_a = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""))
    st_a = StateStore()
    cur_a = st_a.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    _, _, md_raw_a = eng_a.render(cur_a)
    assert md_raw_a["display_histogram"]["rgb"] == true_raw_hist["rgb"]
    st_a.set_compare(True)
    _, _, md_cam_a = eng_a.render(st_a.current, compare_ref_mode="camera_as_shot")
    assert md_cam_a["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert md_cam_a["display_histogram"]["white_percent"] == pytest.approx(50.0)

    # 2. Camera-first must NOT poison RAW Baseline or unedited Reset view.
    eng_b = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""))
    st_b = StateStore()
    st_b.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    st_b.set_compare(True)
    _, _, md_cam_b = eng_b.render(st_b.current, compare_ref_mode="camera_as_shot")
    assert md_cam_b["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    _, _, md_raw_b = eng_b.render(st_b.current, compare_ref_mode="raw_baseline")
    assert md_raw_b["display_histogram"]["rgb"] == true_raw_hist["rgb"]

    # 3. Zoomed 100% crop in Camera As-Shot returns whole-photo histogram and never poisons RAW.
    eng_c = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""))
    st_c = StateStore()
    st_c.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    st_c.set_compare(True)
    full_cam_calls = 0
    orig_render_cam = eng_c._render_camera_as_shot

    def counting_render_cam(state, *, uncropped=False, request=None, photo=None):
        nonlocal full_cam_calls
        if request is None:
            full_cam_calls += 1
        return orig_render_cam(state, uncropped=uncropped, request=request, photo=photo)

    monkeypatch.setattr(eng_c, "_render_camera_as_shot", counting_render_cam)
    req_crop_1 = DetailRequest(0, (160, 120), (0, 0, 60, 40), 1, (160, 120))
    req_crop_2 = DetailRequest(1, (160, 120), (80, 60, 140, 100), 1, (160, 120))
    _, _, md_crop_1 = eng_c.detail(st_c.current, req_crop_1, compare_ref_mode="camera_as_shot")
    assert md_crop_1["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert md_crop_1["display_histogram"]["samples"] == expected_cam_hist["samples"]
    assert full_cam_calls == 1
    # Panning to a second zoomed crop reuses the cached whole-photo camera histogram.
    _, _, md_crop_2 = eng_c.detail(st_c.current, req_crop_2, compare_ref_mode="camera_as_shot")
    assert md_crop_2["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert full_cam_calls == 1
    _, _, md_raw_after_crop = eng_c.render(st_c.current, compare_ref_mode="raw_baseline")
    assert md_raw_after_crop["display_histogram"]["rgb"] == true_raw_hist["rgb"]

    # 4. Cropped Camera As-Shot vs uncropped toggle vs cropped RAW stay isolated.
    eng_d = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""))
    st_d = StateStore()
    st_d.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    st_d.set_parameter("composition", Composition(crop=(0.0, 0.0, 0.5, 0.5)))
    st_d.set_compare(True)
    _, _, md_cam_crop = eng_d.render(st_d.current, compare_ref_mode="camera_as_shot", compare_uncropped=False)
    _, _, md_cam_uncrop = eng_d.render(st_d.current, compare_ref_mode="camera_as_shot", compare_uncropped=True)
    _, _, md_raw_crop = eng_d.render(st_d.current, compare_ref_mode="raw_baseline", compare_uncropped=False)
    assert md_cam_crop["display_histogram"]["rgb"] == expected_quad_hist["rgb"]
    assert md_cam_uncrop["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert md_raw_crop["display_histogram"]["rgb"] != expected_quad_hist["rgb"]

    # 5. Direct _display_metadata call for non-pipeline source with cold cache never fabricates RAW histogram.
    eng_e = make_engine(CameraPreviewResult(bitmap_px, "embedded_bitmap", ""))
    st_e = StateStore()
    st_e.activate(src, "sha-hist-iso", base_rendering="natural_v1")
    st_e.set_compare(True)
    _, _, md_bm = eng_e.render(st_e.current, compare_ref_mode="camera_as_shot")
    assert md_bm["display_histogram"]["rgb"] == expected_bitmap_hist["rgb"]
    md_cold = eng_e._display_metadata(
        decoded_half, st_e.current.values, full_pixels=None, histogram_source="embedded_jpeg"
    )
    assert "display_histogram" not in md_cold
    # Existing RAW fallback path keeps working when camera thumbnail is unavailable.
    eng_fb = make_engine(CameraPreviewResult(None, "unavailable", "missing_thumbnail"))
    _, _, md_fb = eng_fb.render(st_e.current, compare_ref_mode="camera_as_shot")
    assert md_fb["compare_source"] == "raw_baseline_fallback"
    assert md_fb["display_histogram"]["rgb"] == true_raw_hist["rgb"]

    # 6. Cold RawOptions() cache in detail() leaves metadata clean without crashing or poisoning.
    eng_cold = make_engine(CameraPreviewResult(cam_px, "embedded_jpeg", ""), peek_returns=None)
    _, _, md_cold_detail = eng_cold.detail(st_c.current, req_crop_1, compare_ref_mode="camera_as_shot")
    assert "display_histogram" not in md_cold_detail
    assert len(eng_cold._histogram_cache) == 0


def test_camera_as_shot_reduced_full_rect_uses_canonical_histogram(tmp_path: Path, monkeypatch):
    from photocoach.histogram import histogram_from_pixels
    from photocoach.preview import DetailRequest

    src = tmp_path / "reduced_full.ARW"
    src.write_bytes(b"raw")
    # 640x480 camera preview with a 12-row black top border and 20-row bright stripe
    # so a step-reduced full-rect viewport (step=3 -> 214x160) has a measurably
    # different sample count and black_percent than the canonical frame.
    cam_px = np.full((480, 640, 3), (80, 90, 100), dtype=np.uint8)
    cam_px[:12, :] = 0
    cam_px[200:220, :] = (255, 240, 200)
    cam_px.setflags(write=False)
    expected_cam_hist = histogram_from_pixels(cam_px, max_edge=512)

    linear = np.full((480, 640, 3), (0.2, 0.2, 0.2), dtype=np.float32)
    linear.setflags(write=False)
    meta = {
        "photo_id": "sha-reduced-full",
        "sha256": "sha-reduced-full",
        "visible_size": [640, 480],
        "output_size": [640, 480],
        "orientation_flip": 0,
        "half_size": True,
    }
    decoded_half = DecodedPhoto(linear, dict(meta), RawOptions(), True, src)
    decoded_full = DecodedPhoto(linear, dict(meta, half_size=False), RawOptions(), False, src)

    eng = PreviewEngine()
    monkeypatch.setattr(
        eng.cache,
        "get",
        lambda path, opts, half_size=True, **kw: decoded_half if half_size else decoded_full,
    )
    monkeypatch.setattr(eng.cache, "peek_loaded", lambda pid, opts=None: decoded_half)
    monkeypatch.setattr(
        desktop, "extract_camera_preview", lambda *a, **kw: CameraPreviewResult(cam_px, "embedded_jpeg", "")
    )

    full_cam_calls = 0
    orig_render_cam = eng._render_camera_as_shot

    def counting_render_cam(state, *, uncropped=False, request=None, photo=None):
        nonlocal full_cam_calls
        if request is None:
            full_cam_calls += 1
        return orig_render_cam(state, uncropped=uncropped, request=request, photo=photo)

    monkeypatch.setattr(eng, "_render_camera_as_shot", counting_render_cam)

    store = StateStore()
    store.activate(src, "sha-reduced-full", base_rendering="natural_v1")
    store.set_compare(True)

    # Full rect at step=3 produces a resized 214x160 viewport, NOT the canonical frame.
    req_reduced_full = DetailRequest(0, (640, 480), (0, 0, 640, 480), 3, (640, 480))
    px_reduced, _, md_reduced = eng.detail(store.current, req_reduced_full, compare_ref_mode="camera_as_shot")
    assert px_reduced.shape == (160, 214, 3)
    assert md_reduced["display_histogram"]["samples"] == expected_cam_hist["samples"]
    assert md_reduced["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert md_reduced["display_histogram"]["black_percent"] == expected_cam_hist["black_percent"]
    assert full_cam_calls == 1

    # Subsequent render() and another reduced full-rect detail() reuse the canonical cache entry.
    _, _, md_render = eng.render(store.current, compare_ref_mode="camera_as_shot")
    assert md_render["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert md_render["display_histogram"]["samples"] == expected_cam_hist["samples"]
    _, _, md_reduced_2 = eng.detail(store.current, req_reduced_full, compare_ref_mode="camera_as_shot")
    assert md_reduced_2["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    assert full_cam_calls == 2  # +1 from render(), 0 extra from cached detail()

    # Uncropped detail() already renders request=None directly (no extra canonical call).
    store.set_parameter("composition", Composition(crop=(0.0, 0.0, 0.5, 0.5)))
    calls_before_uncrop = full_cam_calls
    _, _, md_uncrop = eng.detail(
        store.current,
        DetailRequest(1, (320, 240), (0, 0, 320, 240), 2, (640, 480)),
        compare_ref_mode="camera_as_shot",
        compare_uncropped=True,
    )
    assert md_uncrop["display_histogram"]["rgb"] == expected_cam_hist["rgb"]
    # Already cached under (sha, Composition(), 0.0, 'embedded_jpeg'), so only the direct uncropped call ran.
    assert full_cam_calls == calls_before_uncrop + 1


def test_mainwindow_compare_modes_uncropped_and_trial_before_switcher(tmp_path: Path, qt_application_session, monkeypatch):
    application = qt_application_session
    set_global_language("en")
    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win, "_request_compare_reference", lambda **kw: None)
    try:
        state = win.store.activate(Path("shot.ARW"), "sha-ui")
        win.store.mark_preview(state)
        win._set_controls(True)
        win.store.set_parameter("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9), angle=2.0))
        undo_before = len(win.store.undo_stack)

        # Default mode is camera_as_shot, aligned crop.
        assert win._compare_ref_mode == "camera_as_shot"
        assert win._compare_uncropped is False
        assert win.compare_ref_actions["camera_as_shot"].isChecked()
        assert not win.compare_ref_actions["raw_baseline"].isChecked()

        # Switch to RAW initial development without touching StateStore/Undo.
        win.set_compare_reference_mode("raw_baseline")
        assert win._compare_ref_mode == "raw_baseline"
        assert win.compare_ref_actions["raw_baseline"].isChecked()
        assert len(win.store.undo_stack) == undo_before

        # Enabling Split Wipe then toggling Full uncropped original switches cleanly to full Before view.
        win.set_compare_reference_mode("camera_as_shot")
        win.set_split_compare(True)
        assert win._split_compare
        win.set_compare_uncropped(True)
        assert win._compare_uncropped is True
        assert not win._split_compare
        assert win.store.current.compare_baseline is True
        assert "uncropped" in win.view_notice.text().lower()

        # Explicit fallback notice when embedded JPEG is unavailable.
        win._apply_compare_source_info(
            {"compare_source": "raw_baseline_fallback", "compare_fallback_reason": "missing_thumbnail"}
        )
        assert "Camera preview unavailable" in win.view_notice.text()
        win.set_language("zh")
        application.processEvents()
        assert "无相机内嵌预览" in win.view_notice.text()
    finally:
        set_global_language("en")
        win._close_approved = True
        win.close()
        win.deleteLater()
        application.processEvents()

    # Trial Compare reference switcher: default 'current', supports 'camera_as_shot' (and fallback) & 'raw_baseline'.
    panel = CoachResponsePanel()
    requested = []
    panel.trialBeforeSourceRequested.connect(requested.append)
    try:
        cur_px = np.full((32, 48, 3), (80, 80, 80), dtype=np.uint8)
        trial_px = np.full((32, 48, 3), (150, 150, 150), dtype=np.uint8)
        cam_px = np.full((32, 48, 3), (200, 120, 60), dtype=np.uint8)
        raw_px = np.full((32, 48, 3), (110, 110, 130), dtype=np.uint8)
        fb = CoachFeedback(
            "sha-ui", "sess-1", 2, "Balance tones", "Underexposed",
            "Lift exposure", "Stop", ("obs",),
            actions=(CoachAction("a1", "exposure -> 0.5", "exposure_ev", 0.5),),
            agent_report=AgentReport("review", True, current_preview=cur_px, trial_preview=trial_px),
        )
        panel.output.show_feedback(fb)
        panel.open_trial()
        application.processEvents()
        assert panel.trial_before_source.currentData() == "current"

        # Switch to Camera as-shot -> emits request -> delivers embedded JPEG.
        panel.trial_before_source.setCurrentIndex(panel.trial_before_source.findData("camera_as_shot"))
        assert requested == ["camera_as_shot"]
        panel.set_trial_before_reference(fb, "camera_as_shot", np.zeros((1, 1, 4), dtype=np.uint8))
        assert not panel._trial_before_ref_pending and not panel._trial_before_ref_cache
        assert "Invalid preview" in panel.trial_before_note.toolTip()
        assert "Current edit" in panel.trial_titles[0].text()
        assert panel.trial_compare._before.pixelColor(1, 1).red() == 80
        panel.set_language("zh")
        panel.set_language("en")
        assert requested == ["camera_as_shot"] and "Invalid preview" in panel.trial_before_note.toolTip()
        panel.set_trial_before_reference(fb, "camera_as_shot", cam_px, {"compare_source": "embedded_jpeg"})
        assert "Camera as-shot" in panel.trial_titles[0].text()
        assert panel.trial_before_note.isHidden()
        cam_px[1, 1, :] = 0
        assert panel._trial_before_ref_cache["camera_as_shot"][0][1, 1, 0] == 200
        assert not panel._trial_before_ref_cache["camera_as_shot"][0].flags.writeable

        # Fallback delivers explicit note.
        panel.set_trial_before_reference(
            fb, "camera_as_shot", raw_px, {"compare_source": "raw_baseline_fallback", "compare_fallback_reason": "missing_thumbnail"}
        )
        assert "fallback" in panel.trial_titles[0].text().lower()
        assert not panel.trial_before_note.isHidden()

        # Switch to RAW initial development.
        panel.trial_before_source.setCurrentIndex(panel.trial_before_source.findData("raw_baseline"))
        assert requested == ["camera_as_shot", "raw_baseline"]
        panel.set_trial_before_reference(fb, "raw_baseline", raw_px, {"compare_source": "raw_baseline"})
        assert "RAW baseline" in panel.trial_titles[0].text()
        assert panel.trial_before_note.isHidden()
    finally:
        panel.trial.close()
        panel.reader.close()
        panel.deleteLater()
        application.processEvents()

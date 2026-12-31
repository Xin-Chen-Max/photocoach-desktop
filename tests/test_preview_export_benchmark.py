"""Focused offline unit tests for scripts/benchmark_preview_export.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageCms
import pytest
import tifffile

from photocoach.imaging import srgb_icc_profile


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_preview_export.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("benchmark_preview_export", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_preview_export"] = mod
    spec.loader.exec_module(mod)
    return mod


def _tamper_rtrc_gamma_keep_srgb_name(icc: bytes, new_gamma: float = 2.1) -> bytes:
    """Mutate ICC rTRC tag gamma exponent (e.g. 2.4 -> 2.1) while keeping sRGB description."""
    buf = bytearray(icc)
    tag_count = struct.unpack(">I", buf[128:132])[0]
    for i in range(tag_count):
        base = 132 + i * 12
        sig = bytes(buf[base : base + 4])
        if sig == b"rTRC":
            off, size = struct.unpack(">II", buf[base + 4 : base + 12])
            if bytes(buf[off : off + 4]) == b"para":
                # s15Fixed16Number g parameter sits at offset +12 in parametricCurveType.
                buf[off + 12 : off + 16] = struct.pack(">i", int(round(new_gamma * 65536)))
                return bytes(buf)
            # Fallback: flip payload byte inside curveType while keeping tag signature/header.
            buf[off + min(12, size - 1)] ^= 0x11
            return bytes(buf)
    raise AssertionError("rTRC tag not found in sRGB ICC profile")


def test_controls_and_deliberate_wrong_control_exact_values():
    mod = _load_bench()
    controls = mod.run_synthetic_controls()
    assert controls["all_controls_passed"] is True
    assert controls["identical"]["max_abs_diff_u8"] == 0
    assert controls["deliberate_plus_5_clipped"]["max_abs_diff_u8"] == 5
    assert controls["deliberate_plus_5_clipped"]["clipping"]["mask_mismatch"]["white_any_ch"]["count"] > 0

    ref = np.full((10, 10, 3), 100, dtype=np.uint8)
    act = ref.copy()
    act[:5, :5, 0] = 103
    metrics, per_row = mod.compute_pixel_metrics(act, ref, ref_f32=ref.astype(np.float32) / np.float32(255.0), thresholds=(0, 2, 3))
    assert metrics["max_abs_diff_u8"] == 3
    assert metrics["mean_abs_diff_u8"] == pytest.approx(0.25, abs=1e-12)
    assert metrics["rmse_u8"] == pytest.approx(np.sqrt(0.75), abs=1e-12)
    assert metrics["above_threshold"]["gt_2_u8"]["channel_count"] == 25
    assert metrics["above_threshold"]["gt_2_u8"]["channel_denominator"] == 300
    assert metrics["above_threshold"]["gt_3_u8"]["channel_count"] == 0
    assert per_row == [3, 3, 3, 3, 3, 0, 0, 0, 0, 0]
    assert metrics["delta_e"]["computed"] is False


def test_validate_comparison_inputs_rejects_dtype_method_geometry_and_meta():
    mod = _load_bench()
    arr_u8 = np.zeros((8, 12, 3), dtype=np.uint8)
    base = {
        "state_id": "state-a", "source_sha256": "ABCD", "rect": (0, 0, 12, 8), "step": 1,
        "full_size": (12, 8), "output_size": (12, 8), "color_space": "sRGB",
        "transfer": "sRGB", "orientation": 1,
    }
    mod.validate_comparison_inputs(
        arr_u8, dict(base), arr_u8, {**base, "resampling_method": mod.REF_METHOD_EXACT},
        expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
        expected_step=1, expected_full_size=(12, 8), expected_output_size=(12, 8),
    )
    # Reject non-uint8 preview dtype (no silent casting).
    for bad_prev in (arr_u8.astype(np.float32), arr_u8.astype(np.uint16)):
        with pytest.raises(ValueError, match="uint8"):
            mod.validate_comparison_inputs(
                bad_prev, dict(base), arr_u8, {**base, "resampling_method": mod.REF_METHOD_EXACT},
                expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
                expected_step=1, expected_full_size=(12, 8), expected_output_size=(12, 8),
            )
    # Reject wrong resampling_method on step=2 (e.g. nearest instead of BOX).
    half_u8 = np.zeros((4, 6, 3), dtype=np.uint8)
    m2 = {**base, "step": 2, "output_size": (6, 4)}
    with pytest.raises(ValueError, match="resampling_method"):
        mod.validate_comparison_inputs(
            half_u8, dict(m2), half_u8, {**m2, "resampling_method": "nearest"},
            expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
            expected_step=2, expected_full_size=(12, 8), expected_output_size=(6, 4),
        )
    # Reject inconsistent rect/step/output_size and bool step.
    with pytest.raises(ValueError, match="output_size"):
        mod.validate_comparison_inputs(
            half_u8, dict(m2), half_u8, {**m2, "resampling_method": mod.REF_METHOD_BOX},
            expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
            expected_step=3, expected_full_size=(12, 8), expected_output_size=(6, 4),
        )
    with pytest.raises(ValueError, match="Invalid step"):
        mod.validate_comparison_inputs(
            arr_u8, dict(base), arr_u8, {**base, "resampling_method": mod.REF_METHOD_EXACT},
            expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
            expected_step=True, expected_full_size=(12, 8), expected_output_size=(12, 8),
        )
    # Reject metadata mismatches.
    for key, bad_val in (("state_id", "other"), ("source_sha256", "ZZ"), ("color_space", "DisplayP3"), ("transfer", "linear"), ("orientation", 6)):
        with pytest.raises(ValueError):
            mod.validate_comparison_inputs(
                arr_u8, {**base, key: bad_val}, arr_u8, {**base, "resampling_method": mod.REF_METHOD_EXACT},
                expected_state_id="state-a", expected_source_sha256="ABCD", expected_rect=(0, 0, 12, 8),
                expected_step=1, expected_full_size=(12, 8), expected_output_size=(12, 8),
            )


def test_decode_and_verify_export_tiff_rejects_tampered_rtrc_and_bad_tags(tmp_path: Path):
    mod = _load_bench()
    arr = np.full((16, 20, 3), 32768, dtype=np.uint16)
    icc = srgb_icc_profile()

    good = tmp_path / "good.tif"
    tifffile.imwrite(good, arr, photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test")
    decoded, meta = mod.decode_and_verify_export_tiff(good, expected_size=(20, 16))
    assert decoded.dtype == np.uint16 and meta["icc_color_space"] == "RGB"

    # Tampered rTRC gamma 2.4 -> 2.1 keeping "sRGB" description MUST fail closed.
    tampered_icc = _tamper_rtrc_gamma_keep_srgb_name(icc, 2.1)
    assert tampered_icc != icc
    tampered_tif = tmp_path / "tampered_rtrc.tif"
    tifffile.imwrite(tampered_tif, arr, photometric="rgb", compression=None, iccprofile=tampered_icc, software="PhotoCoach test")
    with pytest.raises(ValueError, match="do not match reference sRGB profile"):
        mod.decode_and_verify_export_tiff(tampered_tif, expected_size=(20, 16))

    # Wrong bit depth, missing ICC, bad orientation, LAB ICC, wrong size.
    bad_u8 = tmp_path / "u8.tif"
    tifffile.imwrite(bad_u8, (arr >> 8).astype(np.uint8), photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test")
    with pytest.raises(ValueError, match="uint16"):
        mod.decode_and_verify_export_tiff(bad_u8, expected_size=(20, 16))

    no_icc = tmp_path / "no_icc.tif"
    tifffile.imwrite(no_icc, arr, photometric="rgb", compression=None, software="PhotoCoach test")
    with pytest.raises(ValueError, match="ICC"):
        mod.decode_and_verify_export_tiff(no_icc, expected_size=(20, 16))

    bad_orient = tmp_path / "orient.tif"
    tifffile.imwrite(bad_orient, arr, photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test", extratags=[(274, "H", 1, 6, False)])
    with pytest.raises(ValueError, match="Orientation"):
        mod.decode_and_verify_export_tiff(bad_orient, expected_size=(20, 16))

    lab_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
    bad_lab = tmp_path / "lab.tif"
    tifffile.imwrite(bad_lab, arr, photometric="rgb", compression=None, iccprofile=lab_icc, software="PhotoCoach test")
    with pytest.raises(ValueError, match="RGB ICC"):
        mod.decode_and_verify_export_tiff(bad_lab, expected_size=(20, 16))


def test_verify_rerun_hardening_and_nonzero_exit(tmp_path: Path):
    mod = _load_bench()
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    other = tmp_path / "other"
    for d in (run_a, run_b, other):
        d.mkdir()
    arr_u16 = np.full((8, 12, 3), 20000, dtype=np.uint16)
    arr_u8 = np.full((8, 12, 3), 78, dtype=np.uint8)
    icc = srgb_icc_profile()
    tif_a, tif_b = run_a / "a.tif", run_b / "b.tif"
    tifffile.imwrite(tif_a, arr_u16, photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test")
    tifffile.imwrite(tif_b, arr_u16, photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test")
    _, meta_a = mod.decode_and_verify_export_tiff(tif_a, expected_size=(12, 8))
    _, meta_b = mod.decode_and_verify_export_tiff(tif_b, expected_size=(12, 8))
    prev_a, prev_b = run_a / "p.png", run_b / "p.png"
    prev_sha = mod.save_lossless_png(arr_u8, prev_a)
    mod.save_lossless_png(arr_u8, prev_b)
    metrics, _ = mod.compute_pixel_metrics(arr_u8, arr_u8)

    def _case(cid, tmeta, ppath, psha, state="s1"):
        return {
            "case_id": cid, "source_sha256": "ABCD", "state_id": state,
            "raw_options": {"wb_mode": "camera", "wb_gains": [1.0, 1.0, 1.0]},
            "edit_values": {"exposure_ev": 0.0},
            "export_options": {"resize_mode": "original", "max_long_edge": 2048, "jpeg_quality": 95, "output_sharpening": "none"},
            "rect": [0, 0, 12, 8], "step": 1, "full_size": [12, 8], "output_size": [12, 8],
            "reference_method": mod.REF_METHOD_EXACT,
            "preview_png": str(ppath), "preview_pixel_sha256": psha,
            "matched_ref_u8_sha256": psha, "export_tiff": tmeta, "metrics": metrics,
        }

    c_a = _case("c1", meta_a, prev_a, prev_sha)
    c_b = _case("c1", meta_b, prev_b, prev_sha)
    rep = run_a / "report.json"
    rep.write_text(json.dumps({"cases": [c_a]}), encoding="utf-8")
    summary, ok = mod._verify_rerun([c_b], rep)
    assert ok is True and summary["all_pixels_and_metrics_deterministic"] is True

    # Empty, duplicate, missing/extra, state mismatch, escaping path, tampered hash must all fail closed.
    rep.write_text(json.dumps({"cases": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        mod._verify_rerun([c_b], rep)

    rep.write_text(json.dumps({"cases": [c_a, c_a]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod._verify_rerun([c_b], rep)

    rep.write_text(json.dumps({"cases": [c_a, {**c_a, "case_id": "c2"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        mod._verify_rerun([c_b], rep)

    rep.write_text(json.dumps({"cases": [{**c_a, "state_id": "s2"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="state_id"):
        mod._verify_rerun([c_b], rep)

    esc_tif = other / "esc.tif"
    tifffile.imwrite(esc_tif, arr_u16, photometric="rgb", compression=None, iccprofile=icc, software="PhotoCoach test")
    rep.write_text(json.dumps({"cases": [{**c_a, "export_tiff": {**meta_a, "tiff_path": str(esc_tif)}}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        mod._verify_rerun([c_b], rep)

    rep.write_text(json.dumps({"cases": [{**c_a, "preview_pixel_sha256": "0" * 64}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        mod._verify_rerun([c_b], rep)

    # Non-determinism (valid prior, different current preview hash) returns ok=False.
    rep.write_text(json.dumps({"cases": [c_a]}), encoding="utf-8")
    _, ok_bad = mod._verify_rerun([{**c_b, "preview_pixel_sha256": "F" * 64}], rep)
    assert ok_bad is False


def test_main_returns_nonzero_on_nondeterministic_rerun(tmp_path: Path, monkeypatch):
    mod = _load_bench()
    fake_report = {
        "cases": [{"metrics": {"max_abs_diff_u8": 0}}],
        "controls": {"all_controls_passed": True},
        "rerun_comparison": {"all_pixels_and_metrics_deterministic": False, "all_raw_tiff_files_byte_identical": False},
    }
    monkeypatch.setattr(mod, "run_benchmark", lambda *a, **kw: fake_report)
    dummy = tmp_path / "x.arw"
    dummy.write_bytes(b"")
    rc = mod.main([str(dummy), "--output", str(tmp_path / "out"), "--compare-with", str(tmp_path / "prior.json")])
    assert rc == 1


def test_block_max_diff_thumb_keeps_sparse_1lsb_visible_and_icc_dt_diff(tmp_path: Path):
    mod = _load_bench()
    diff = np.zeros((1000, 1400, 3), dtype=np.uint8)
    diff[333, 777, 1] = 1
    thumb = np.asarray(mod._block_max_diff_thumb(diff, 200, 150))
    assert int(thumb.max()) >= 200

    # Raw TIFF byte diff detects ICC creation datetime bytes (24..36) without hiding them.
    arr = np.full((11, 13, 3), 12345, dtype=np.uint16)
    icc1 = bytearray(srgb_icc_profile())
    icc2 = bytearray(icc1)
    icc2[35] = (icc2[35] + 1) % 60
    t1, t2 = tmp_path / "t1.tif", tmp_path / "t2.tif"
    tifffile.imwrite(t1, arr, photometric="rgb", compression=None, iccprofile=bytes(icc1), software="PhotoCoach test")
    tifffile.imwrite(t2, arr, photometric="rgb", compression=None, iccprofile=bytes(icc2), software="PhotoCoach test")
    byte_diff = mod.compare_file_bytes(t1, t2)
    assert byte_diff["equal"] is False and byte_diff["differing_byte_count"] == 1
    assert byte_diff["all_diffs_inside_icc_datetime_24_36"] is True


def test_all_states_single_source_wb_roundtrip_and_state_id_sensitivity(tmp_path: Path):
    from dataclasses import replace
    from photocoach.imaging import RawOptions
    from photocoach.state import EditValues

    mod = _load_bench()
    specs = mod.build_state_specs()
    assert set(specs) == {"neutral_natural_v1", "nontrivial_full_stack", "nontrivial_geom_detail"}
    for name, spec in specs.items():
        d = spec.edit_values.to_dict()
        assert EditValues.from_dict(d) == spec.edit_values, f"Roundtrip failed for {name}"
        ps = mod._state_to_probe_state(tmp_path / "sample.arw", "a" * 64, spec)
        assert ps.raw_options == spec.edit_values.raw_options
        assert ps.values == spec.edit_values
        assert ps.values.to_dict() == d
    fs = specs["nontrivial_full_stack"]
    assert fs.edit_values.raw_options == RawOptions(wb_mode="custom", wb_gains=(1.06, 1.0, 0.94))
    assert fs.edit_values.to_dict()["white_balance"] == {"mode": "custom", "relative_rgb_gain": [1.06, 1.0, 0.94]}
    cam_fs = replace(fs, edit_values=replace(fs.edit_values, raw_options=RawOptions()))
    assert mod.state_fingerprint(fs, "a" * 64) != mod.state_fingerprint(cam_fs, "a" * 64)


def test_duplicate_inputs_rejected_before_write_and_controls_safe_under_optimize(tmp_path: Path):
    mod = _load_bench()
    a = tmp_path / "dir1" / "same.arw"
    b = tmp_path / "dir2" / "same.arw"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    out_dir = tmp_path / "should_not_exist"
    # Duplicate path.
    with pytest.raises(ValueError, match="Duplicate RAW input path"):
        mod.run_benchmark([a, a], out_dir, state_names=["neutral_natural_v1"])
    assert not out_dir.exists()
    # Duplicate output stem across distinct dirs.
    with pytest.raises(ValueError, match="Duplicate RAW output stem"):
        mod.run_benchmark([a, b], out_dir, state_names=["neutral_natural_v1"])
    assert not out_dir.exists()
    # Duplicate state names.
    with pytest.raises(ValueError, match="unique"):
        mod.run_benchmark([a], out_dir, state_names=["neutral_natural_v1", "neutral_natural_v1"])
    assert not out_dir.exists()
    # _require raises RuntimeError even if assertions are disabled (-O).
    with pytest.raises(RuntimeError, match="boom"):
        mod._require(False, "boom")


def test_main_resolves_relative_output_path(tmp_path: Path, monkeypatch):
    mod = _load_bench()
    seen: dict[str, Path] = {}

    def fake_run(raws, out_dir, **kw):
        seen["out_dir"] = out_dir
        return {"cases": [{"metrics": {"max_abs_diff_u8": 0}}], "controls": {"all_controls_passed": True}}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "run_benchmark", fake_run)
    rc = mod.main([str(tmp_path / "x.arw"), "--output", "rel/out"])
    assert rc == 0
    assert seen["out_dir"] == (tmp_path / "rel" / "out").resolve()

"""Phase 1 invariants: processing, transactions, persistence, and coach context."""
from dataclasses import replace
import json

import numpy as np
import pytest

from photocoach import project
from photocoach.adjustments import render_edit
from photocoach.coach import MockCoach, build_request
from photocoach.gradients import BrushMask, BrushStroke
from photocoach.imaging import RawOptions, render_srgb
from photocoach.project import read_project, write_project, snapshot_project, validate_project, SourceMissing
from photocoach.safe_io import sha256_file
from photocoach.state import EditValues, StateStore


@pytest.fixture
def store(tmp_path):
    source = tmp_path / "sample.ARW"
    source.write_bytes(b"synthetic source for persistence tests, not a decodable RAW")
    value = StateStore()
    value.activate(source, sha256_file(source))
    return value


def ten_edits(store):
    for key, value in [("exposure_ev", .25), ("contrast", .2), ("saturation", .9),
                       ("rgb_curve", ((0, .03), (.5, .55), (1, 1))),
                       ("raw_options", RawOptions("custom", (1.1, 1., .95))),
                       ("goal", "Natural light"), ("exposure_ev", .4),
                       ("contrast", .1), ("saturation", 1.05), ("exposure_ev", .5)]:
        store.set_parameter(key, value)


def test_ten_edits_undo_redo_restore_exact_values_and_pixels(store):
    linear = np.random.default_rng(42).random((20, 30, 3), dtype=np.float32)
    initial = render_edit(linear, store.current.values)
    ten_edits(store)
    final = store.current.values
    pixels = render_edit(linear, final)
    assert len(store.undo_stack) == 10
    for _ in range(10):
        store.undo()
    assert store.current.values == EditValues()
    np.testing.assert_array_equal(render_edit(linear, store.current.values), initial)
    for _ in range(10):
        store.redo()
    assert store.current.values == final
    np.testing.assert_array_equal(render_edit(linear, final), pixels)
    assert store.current.revision == 30
    validate_project(snapshot_project(store))


def test_drag_cancel_branch_reset_and_actual_before_state(store):
    store.begin_drag("contrast")
    for value in (.1, .2, .3):
        store.set_parameter("contrast", value)
    store.end_drag()
    assert len(store.undo_stack) == 1
    assert store.before_last_edit().revision == 0
    store.undo()
    assert store.before_last_edit().contrast == .3
    store.begin_drag("saturation")
    store.set_parameter("saturation", .7)
    store.end_drag(cancel=True)
    assert len(store.redo_stack) == 1
    store.redo()
    store.set_parameter("goal", "Keep natural light")
    store.reset()
    assert store.current.values == EditValues(goal="Keep natural light")
    store.undo()
    assert store.current.contrast == .3
    store.set_parameter("saturation", 1.1)
    assert not store.redo_stack
    count = len(store.undo_stack)
    store.set_compare(True)
    store.set_compare(False)
    assert len(store.undo_stack) == count
    validate_project(snapshot_project(store))


def test_processing_defaults_precision_and_curve():
    linear = np.random.default_rng(2).random((8, 9, 3), dtype=np.float32)
    original = linear.copy()
    np.testing.assert_array_equal(render_edit(linear, EditValues()), render_srgb(linear, 0))
    gray = render_edit(linear, EditValues(saturation=0))
    np.testing.assert_allclose(gray[..., 0], gray[..., 1], atol=1e-7)
    np.testing.assert_allclose(gray[..., 1], gray[..., 2], atol=1e-7)
    curve = render_edit(linear, EditValues(rgb_curve=((0, .1), (1, .9))))
    np.testing.assert_allclose(curve, .1 + .8 * render_srgb(linear, 0), atol=1e-7)
    assert curve.dtype == np.float32
    assert np.any(curve * 255 != np.round(curve * 255))
    np.testing.assert_array_equal(linear, original)


@pytest.mark.parametrize("kwargs", [{"contrast": float("nan")}, {"saturation": 3},
    {"exposure_ev": True}, {"rgb_curve": ((0, 0), (.5, .5), (.5, .6), (1, 1))},
    {"rgb_curve": ((.1, 0), (1, 1))}, {"rgb_curve": ((0, 0), (1, float("inf")))}])
def test_invalid_values_rejected(kwargs):
    with pytest.raises(ValueError):
        EditValues(**kwargs)


def test_project_roundtrip_redo_and_repeated_save(store, tmp_path):
    ten_edits(store)
    store.undo()
    store.set_compare(True)
    store.mark_preview(store.current)
    path = tmp_path / "work.photocoach"
    original_hash = sha256_file(store.current.source_path)
    write_project(path, snapshot_project(store))
    restored = read_project(path)
    assert restored.current.values == store.current.values
    assert restored.current.compare_baseline
    assert restored.undo_stack == store.undo_stack
    assert restored.redo_stack == store.redo_stack
    assert restored.current.session_id != store.current.session_id
    restored.redo()
    with pytest.raises(FileExistsError):
        write_project(path, snapshot_project(restored))
    write_project(path, snapshot_project(restored), overwrite=True)
    again = read_project(path)
    assert again.current.exposure_ev == .5
    assert sha256_file(store.current.source_path) == original_hash


@pytest.mark.parametrize("prepare", [snapshot_project, project.capture_project])
def test_project_beside_raw_follows_the_copied_pair(store, tmp_path, prepare):
    source = store.current.source_path
    store.set_exposure(.35)
    store.save_snapshot("Snow")
    store.undo()
    pending = prepare(store)
    path = write_project(tmp_path / "work.photocoach", pending)
    data = json.loads(path.read_bytes())
    assert data["source"] == {"path": source.name, "sha256": store.current.photo_id,
                              "byte_length": source.stat().st_size}
    assert tmp_path.name not in path.read_text(encoding="utf-8")

    # Both originals still exist. The copy must use its own RAW, even on the same machine.
    copied = tmp_path / "copy"
    copied.mkdir()
    pair = copied / path.name
    pair.write_bytes(path.read_bytes())
    with pytest.raises(SourceMissing):
        read_project(pair)
    local = copied / source.name
    local.write_bytes(source.read_bytes())
    restored = read_project(pair)
    assert restored.current.source_path == local.resolve()
    assert restored.snapshots == store.snapshots and restored.redo_stack == store.redo_stack
    restored.redo()
    assert restored.current.exposure_ev == .35
    local.write_bytes(b"x" * source.stat().st_size)
    with pytest.raises(ValueError, match="hash"):
        read_project(pair)

    # Reuse the same capture elsewhere. Saving beside the RAW must not change it.
    separate = write_project(copied / "separate.photocoach", pending)
    assert json.loads(separate.read_bytes())["source"]["path"] == str(source)
    assert read_project(separate).current.source_path == source.resolve()


@pytest.mark.parametrize("prepare", [snapshot_project, project.capture_project])
def test_project_relative_source_is_anchored_to_the_project_on_disk(tmp_path, monkeypatch, prepare):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "private-owner"
    raw = folder / "原片" / "snow.NEF"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"synthetic RAW")
    store = StateStore()
    store.activate(raw.relative_to(tmp_path), sha256_file(raw))
    pending = prepare(store)
    monkeypatch.chdir(folder)
    path = write_project(folder / "snow.photocoach", pending)
    data = json.loads(path.read_bytes())
    assert data["source"]["path"] == "原片/snow.NEF"
    assert read_project(path).current.source_path == raw.resolve()

    # A detached on-disk document already uses the project as its base, not cwd.
    monkeypatch.chdir(tmp_path)
    decoy = tmp_path / "原片" / raw.name
    decoy.parent.mkdir()
    decoy.write_bytes(b"unrelated RAW")
    second = write_project(folder / "another.photocoach", data)
    assert read_project(second).current.source_path == raw.resolve()


def test_project_rejects_non_string_source_before_shortening_it(store, tmp_path):
    data = snapshot_project(store)
    data["source"]["path"] = store.current.source_path
    with pytest.raises(ValueError, match="Invalid source reference"):
        write_project(tmp_path / "invalid.photocoach", data)


def test_relative_save_publishes_in_the_folder_used_for_the_raw_link(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    encode = project._encode_project

    def change_directory(data):
        monkeypatch.chdir(elsewhere)
        return encode(data)

    monkeypatch.setattr(project, "_encode_project", change_directory)
    target = tmp_path / "work.photocoach"
    saved = write_project(target.relative_to(tmp_path), snapshot_project(store))
    assert saved == target.resolve()
    assert read_project(saved).current.source_path == store.current.source_path.resolve()


@pytest.mark.parametrize("suffix", [".photocoach", ".json"])
def test_project_limit_counts_exact_utf8_bytes_before_replacement(store, tmp_path, monkeypatch, suffix):
    path = tmp_path / f"雪景{suffix}"
    write_project(path, snapshot_project(store))
    previous = path.read_bytes()
    store.set_parameter("goal", "保留雪地层次\nKeep the snow bright.")
    store.save_snapshot("雪后")
    store.set_exposure(.3)
    store.undo()
    data = snapshot_project(store)
    raw = store.current.source_path
    source = dict(data["source"], path=raw.name, byte_length=raw.stat().st_size)
    expected = json.dumps(dict(data, source=source), ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # A multibyte goal fits by character count but exceeds this byte budget by one.
    monkeypatch.setattr(project, "MAX_PROJECT_BYTES", len(expected) - 1)
    with pytest.raises(ValueError, match="format limit"):
        write_project(path, data, overwrite=True)
    assert path.read_bytes() == previous
    assert not read_project(path).undo_stack

    monkeypatch.setattr(project, "MAX_PROJECT_BYTES", len(expected))
    write_project(path, data, overwrite=True)
    assert path.read_bytes() == expected
    restored = read_project(path)
    assert restored.current.values == store.current.values
    assert restored.snapshots == store.snapshots
    assert restored.events[:-1] == store.events
    assert restored.undo_stack == store.undo_stack and restored.redo_stack == store.redo_stack
    monkeypatch.setattr(project, "MAX_PROJECT_BYTES", len(expected) - 1)
    with pytest.raises(ValueError, match="format limit"):
        read_project(path)


def test_long_history_encodes_in_batches_without_changing_project_bytes(store, tmp_path, monkeypatch):
    # Even a short history can repeat many brush coordinates in each event.
    stroke = BrushStroke(tuple((i / 239, .45) for i in range(240)))
    mask = BrushMask("snow", "雪", strokes=(stroke,), exposure_ev=.35)
    store.set_parameter("local_gradients", (mask,))
    ten_edits(store)
    store.set_parameter("goal", '雪景 🌨️\n"events":[]')
    for _ in range(4):
        store.undo()
    data = snapshot_project(store)
    data["history"]["extra"] = {"note": "保留 [1,2]"}
    raw = store.current.source_path
    source = dict(data["source"], path=raw.name, byte_length=raw.stat().st_size)
    expected = json.dumps(dict(data, source=source), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path = tmp_path / "batched.photocoach"
    monkeypatch.setattr(project, "MAX_PROJECT_BYTES", len(expected))
    batches = []
    original = json.JSONEncoder.encode

    def track_batch(encoder, value):
        if isinstance(value, list):
            batches.append(len(value))
        return original(encoder, value)

    monkeypatch.setattr(json.JSONEncoder, "encode", track_batch)
    write_project(path, data)
    assert batches and max(batches) <= project._HISTORY_BATCH
    assert sum(batches) == len(store.events) + len(store.undo_stack) + len(store.redo_stack)
    assert path.read_bytes() == expected
    restored = read_project(path)
    assert restored.current.local_gradients == (mask,)
    assert restored.events[:-1] == store.events
    assert restored.undo_stack == store.undo_stack and restored.redo_stack == store.redo_stack

    monkeypatch.setattr(project, "MAX_PROJECT_BYTES", len(expected) - 1)
    with pytest.raises(ValueError, match="format limit"):
        write_project(path, data, overwrite=True)
    assert path.read_bytes() == expected


def test_queued_project_freezes_the_current_session_before_later_edits(store, tmp_path):
    store.set_exposure(.7)
    store.activate(store.current.source_path, store.current.photo_id)
    store.begin_drag("contrast")
    store.set_parameter("contrast", .3)
    first = project.capture_project(store)
    assert not store.gesture_active and len(store.undo_stack) == 1
    store.save_snapshot("Snow")
    store.set_exposure(.4)
    store.undo()
    expected = snapshot_project(store)
    queued = project.capture_project(store)
    store.mark_preview(store.current)
    store.redo()
    store.delete_snapshot(store.snapshots[0].id)
    store.activate(tmp_path / "later.NEF", "another-photo")

    assert first.to_dict()["history"]["redo"] == []
    assert first.to_dict()["snapshots"] == []
    document = queued.to_dict()
    assert document == dict(expected, saved_utc=document["saved_utc"])
    document["history"]["events"][0]["edit_after"]["goal"] = "independent copy"
    path = write_project(tmp_path / "queued.photocoach", queued)
    reopened = read_project(path)
    assert reopened.events[:-1] == expected["history"]["events"]
    assert reopened.current == replace(queued.state, session_id=reopened.current.session_id)
    assert tuple(reopened.snapshots) == queued.snapshots
    assert len(reopened.undo_stack) == len(reopened.redo_stack) == 1
    reopened.redo()
    assert reopened.current.exposure_ev == .4


def test_indented_windows_project_still_opens_without_rewriting(store, tmp_path):
    path = tmp_path / "previous.photocoach"
    ten_edits(store)
    data = snapshot_project(store)
    data["source"]["byte_length"] = store.current.source_path.stat().st_size
    previous = json.dumps(data, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode("utf-8")
    path.write_bytes(previous)
    assert read_project(path).undo_stack == store.undo_stack
    assert path.read_bytes() == previous


@pytest.mark.parametrize("damage", ["state", "event", "undo", "sequence", "pipeline", "schema"])
def test_tampered_project_rejected(store, damage):
    ten_edits(store)
    data = snapshot_project(store)
    if damage == "state":
        data["state"]["parameters"]["exposure_ev"] = 2
    elif damage == "event":
        data["history"]["events"][1]["after"] = 2
    elif damage == "undo":
        data["history"]["undo"].pop()
    elif damage == "sequence":
        data["history"]["events"][2]["sequence"] += 1
    else:
        data[damage + "_version"] = 999
    with pytest.raises(ValueError):
        validate_project(data)


def test_relocation_requires_identical_source(store, tmp_path):
    path = tmp_path / "work.photocoach"
    write_project(path, snapshot_project(store))
    relocated = tmp_path / "relocated.ARW"
    store.current.source_path.rename(relocated)
    with pytest.raises(SourceMissing):
        read_project(path)
    assert read_project(path, source_override=relocated).current.source_path == relocated
    wrong = tmp_path / "wrong.ARW"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash"):
        read_project(path, source_override=wrong)

    nef = tmp_path / "nikon_sample.NEF"
    nef.write_bytes(b"nikon nef read-only bytes")
    nef_store = store.__class__()
    nef_store.activate(nef, sha256_file(nef))
    nef_store.set_exposure(0.4)
    nef_project = tmp_path / "nikon.photocoach"
    write_project(nef_project, snapshot_project(nef_store))
    restored_nef = read_project(nef_project)
    assert restored_nef.current.source_path == nef.resolve()
    assert restored_nef.current.exposure_ev == 0.4


def test_project_after_switch_uses_continuous_sequence(store, tmp_path):
    ten_edits(store)
    store.activate(store.current.source_path, store.current.photo_id)
    store.set_exposure(.3)
    path = tmp_path / "switched.photocoach"
    write_project(path, snapshot_project(store))
    restored = read_project(path)
    validate_project(snapshot_project(restored))
    assert restored.events[0]["sequence"] > 1


def test_coach_context_exact_bounded_private_and_mock_limits(store):
    for n in range(20):
        store.set_exposure(n / 10)
    store.set_parameter("saturation", .7)
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    request = build_request(store.current, store.before_last_edit(), store.events, image, image, "Why gray?")
    assert request.parameters == store.current.values.to_dict()
    assert request.before_parameters["saturation"] == 1
    assert request.before_state_version == store.current.revision - 1
    assert len(request.recent_operations) <= 12
    assert "source_path" not in repr(request) and str(store.current.source_path) not in repr(request)
    assert not request.current_preview.flags.writeable
    mock = MockCoach()
    mock.limit = 1
    feedback = mock.analyze(request)
    assert "0.70" in feedback.reason and "gray" in feedback.reason
    assert store.current.values.to_dict() == request.parameters
    with pytest.raises(RuntimeError, match="limit"):
        mock.analyze(request)
    mock.paused = True
    with pytest.raises(RuntimeError, match="paused"):
        mock.analyze(request)
    assert mock.calls == 1


@pytest.mark.parametrize("prepare", [snapshot_project, project.capture_project])
def test_invalid_source_save_leaves_previous_project_intact(store, tmp_path, prepare):
    path = tmp_path / "work.photocoach"
    write_project(path, snapshot_project(store))
    content = path.read_bytes()
    pending = prepare(store)
    store.current.source_path.write_bytes(b"changed test fixture")
    with pytest.raises(ValueError, match="changed"):
        write_project(path, pending, overwrite=True)
    assert path.read_bytes() == content


def test_dependency_change_warns_without_silently_changing_parameters(store, tmp_path):
    path = tmp_path / "versions.photocoach"
    write_project(path, snapshot_project(store))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["provenance"]["dependencies"]["rawpy"] = "old-test-version"
    path.write_text(json.dumps(data), encoding="utf-8")
    restored = read_project(path)
    assert "rawpy" in restored.load_warnings[0]
    assert restored.current.values == store.current.values


def test_confirmed_overwrite_writer_failure_preserves_existing_project(tmp_path):
    from photocoach.safe_io import atomic_write
    path = tmp_path / "existing.photocoach"
    path.write_bytes(b"keep previous project")
    def fail(temporary):
        temporary.write_bytes(b"partial")
        raise OSError("disk failure")
    with pytest.raises(OSError, match="disk failure"):
        atomic_write(path, fail, overwrite=True)
    assert path.read_bytes() == b"keep previous project"
    assert list(tmp_path.glob(".photocoach-*")) == []


def test_per_channel_histogram_stats_indicators_and_clipping_overlay_rgba():
    from photocoach.gradients import (
        CHANNEL_CLIPPING_BLACK_RGBA,
        CHANNEL_CLIPPING_HIGHLIGHT_LUT,
        COMBINED_CLIPPING_BLACK_RGBA,
        COMBINED_CLIPPING_HIGH_RGBA,
        OverlaySpec,
        RenderGeometry,
        clipping_overlay_rgba,
        overlay_pixels,
    )
    from photocoach.composition import Composition
    from photocoach.histogram import (
        channel_clipping_stats,
        highlight_indicator_color,
        histogram_from_pixels,
        shadow_indicator_color,
    )

    # 10 pixels covering all 8 highlight bitmasks + near-white/near-black + pure black
    row = np.array(
        [
            [
                [120, 120, 120],  # 0: midtone
                [255, 160, 60],   # 4: R only
                [50, 255, 80],    # 2: G only
                [60, 120, 255],   # 1: B only
                [255, 255, 50],   # 6: R+G
                [255, 40, 255],   # 5: R+B
                [40, 255, 255],   # 3: G+B
                [255, 255, 255],  # 7: R+G+B
                [252, 250, 5],    # near-white R/G (>=250), near-black B (<=5)
                [0, 0, 0],        # all 0 black floor
            ]
        ],
        dtype=np.uint8,
    )
    row_copy = row.copy()
    hist = histogram_from_pixels(row)
    assert np.array_equal(row, row_copy)
    assert json.loads(json.dumps(hist)) == hist
    assert hist["samples"] == 10
    assert hist["black_percent"] == pytest.approx(10.0)
    assert hist["white_percent"] == pytest.approx(70.0)
    assert hist["all_white_percent"] == pytest.approx(10.0)
    assert hist["channel_white_percent"] == pytest.approx({"r": 40.0, "g": 40.0, "b": 40.0})
    assert hist["channel_black_percent"] == pytest.approx({"r": 10.0, "g": 10.0, "b": 10.0})
    assert hist["channel_near_white_percent"] == pytest.approx({"r": 50.0, "g": 50.0, "b": 40.0})
    assert hist["channel_near_black_percent"] == pytest.approx({"r": 10.0, "g": 10.0, "b": 20.0})

    # Legacy 5-key histogram dict derives per-channel percentages cleanly
    legacy = {k: hist[k] for k in ("rgb", "samples", "stride", "black_percent", "white_percent")}
    derived = channel_clipping_stats(legacy)
    assert derived is not None
    assert derived["all_white_percent"] is None
    assert derived["channel_white_percent"] == pytest.approx(hist["channel_white_percent"])
    assert derived["channel_black_percent"] == pytest.approx(hist["channel_black_percent"])
    assert derived["channel_near_white_percent"] == pytest.approx(hist["channel_near_white_percent"])
    assert derived["channel_near_black_percent"] == pytest.approx(hist["channel_near_black_percent"])

    # Highlight indicator covers all 8 R/G/B states
    expected_high_hex = {
        (False, False, False): "#48545a",
        (True, False, False): "#ff5f5a",
        (False, True, False): "#52d67a",
        (False, False, True): "#5ea6ff",
        (True, True, False): "#f5cf54",
        (True, False, True): "#ea6de6",
        (False, True, True): "#56dce4",
        (True, True, True): "#f0f0f0",
    }
    for (rh, gh, bh), hex_code in expected_high_hex.items():
        px = np.full((1, 2, 3), 128, dtype=np.uint8)
        px[0, 0] = (255 if rh else 128, 255 if gh else 128, 255 if bh else 128)
        assert highlight_indicator_color(histogram_from_pixels(px)) == hex_code

    # Shadow indicator distinguishes all-0 solid blue vs single/dual channel hollow border
    assert shadow_indicator_color(histogram_from_pixels(np.array([[[0, 0, 0]]], np.uint8))) == ("#5ea6ff", True)
    assert shadow_indicator_color(histogram_from_pixels(np.array([[[0, 120, 140]]], np.uint8))) == ("#ff5f5a", False)
    assert shadow_indicator_color(histogram_from_pixels(np.array([[[80, 0, 0]]], np.uint8))) == ("#56dce4", False)
    assert shadow_indicator_color(histogram_from_pixels(np.array([[[40, 40, 40]]], np.uint8))) == ("#48545a", True)

    # clipping_overlay_rgba combined vs rgb parity & OverlaySpec integration
    comb = clipping_overlay_rgba(row, mode="combined")
    assert not comb.flags.writeable
    assert tuple(comb[0, 0]) == (0, 0, 0, 0)
    assert tuple(comb[0, 1]) == COMBINED_CLIPPING_HIGH_RGBA
    assert tuple(comb[0, 7]) == COMBINED_CLIPPING_HIGH_RGBA
    assert tuple(comb[0, 9]) == COMBINED_CLIPPING_BLACK_RGBA

    geom = RenderGeometry.full((10, 1), Composition(), (10, 1))
    assert np.array_equal(overlay_pixels(row, geom, OverlaySpec("clipping")), comb)

    rgb_ov = clipping_overlay_rgba(row, mode="rgb")
    assert not rgb_ov.flags.writeable
    assert np.array_equal(overlay_pixels(row, geom, OverlaySpec("clipping", channel_mode="rgb")), rgb_ov)
    expected_codes = [0, 4, 2, 1, 6, 5, 3, 7, 0]
    for idx, code in enumerate(expected_codes):
        assert tuple(rgb_ov[0, idx]) == tuple(CHANNEL_CLIPPING_HIGHLIGHT_LUT[code])
    assert tuple(rgb_ov[0, 9]) == CHANNEL_CLIPPING_BLACK_RGBA
    # Pure white (7) contrasts sharply with white pixels instead of blending invisibly
    assert int(rgb_ov[0, 7, 0]) < 80 and int(rgb_ov[0, 7, 3]) >= 180

    with pytest.raises(ValueError):
        clipping_overlay_rgba(row, mode="invalid")
    with pytest.raises(ValueError):
        clipping_overlay_rgba(np.zeros((2, 2, 3), dtype=np.float32))

    # 1x1 100%-clipped pixel, strided non-contiguous view, max_edge sampling, and formatting/stat edge guards
    from photocoach.histogram import _fmt_channel_pct

    one_px = np.array([[[255, 255, 255]]], dtype=np.uint8)
    h1 = histogram_from_pixels(one_px, max_edge=512)
    assert h1["samples"] == 1 and h1["all_white_percent"] == 100.0 and h1["white_percent"] == 100.0
    assert h1["channel_white_percent"] == {"r": 100.0, "g": 100.0, "b": 100.0}
    strided = row[:, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    h_strided = histogram_from_pixels(strided)
    assert h_strided["samples"] == 5
    ov_strided = clipping_overlay_rgba(strided, mode="rgb")
    assert ov_strided.shape == (1, 5, 4)
    assert tuple(ov_strided[0, 1]) == tuple(CHANNEL_CLIPPING_HIGHLIGHT_LUT[2])  # G-only at col 2

    assert _fmt_channel_pct(0.0) == "0.0%"
    assert _fmt_channel_pct(0.049) == "<0.1%"
    assert _fmt_channel_pct(0.05) == "0.1%"
    assert _fmt_channel_pct(100.0) == "100.0%"

    malformed = channel_clipping_stats({
        "white_percent": None,
        "black_percent": True,
        "all_white_percent": float("nan"),
        "channel_white_percent": {"r": "bad", "g": 0.0, "b": 0.0},
    })
    assert malformed is not None
    assert malformed["white_percent"] == 0.0
    assert malformed["black_percent"] == 0.0
    assert malformed["all_white_percent"] is None
    assert malformed["channel_white_percent"] == {"r": 0.0, "g": 0.0, "b": 0.0}

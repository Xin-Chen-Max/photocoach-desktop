"""Native single-RAW Coach acceptance or a deterministic offline RAW quality set.

No network, credential reads or changes to the original photograph. Evidence and
screenshots remain local. Run with RAW and a new output directory.
"""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from photocoach import imaging
from photocoach.api_coach import ApiCoach, ApiConfig, ApiResult
from photocoach.app import Job, MainWindow, PreviewEngine, configure_appearance
from photocoach.coach import build_request, nearest_grid_region, validate_coach_roi
from photocoach.coach_actions import resolve_actions
from photocoach.coach_agent import AgentPlan, Finding, VerificationCheck, evaluate_trial_candidate, measure_preview
from photocoach.coach_grounding import _roi_pixel_bounds
from photocoach.safe_io import sha256_file
from photocoach.state import StateStore
from photocoach.settings import ApiSettings, SettingsStore


def _load_unique_json(path: Path):
    def _pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs)


def _validate_subject_regions(raw, roi):
    if not isinstance(raw, dict) or not 1 <= len(raw) <= 16:
        raise ValueError("subject_regions must be a non-empty object with 1–16 labeled boxes.")
    validated = {}
    for name, box_raw in raw.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,23}", name):
            raise ValueError("Invalid subject region label.")
        box = validate_coach_roi(box_raw)
        if box is None:
            raise ValueError(f"Invalid subject region box for {name}.")
        if (box[0] < roi[0] - 1e-9 or box[1] < roi[1] - 1e-9
                or box[2] > roi[2] + 1e-9 or box[3] > roi[3] + 1e-9):
            raise ValueError(f"Subject region {name} must stay inside the case ROI.")
        validated[name] = box
    return validated


def _quality_cases(directory: Path, manifest: Path):
    """Resolve a small explicit, private list. Never scan a user's photo library."""
    root = directory.resolve(strict=True)
    cases = _load_unique_json(manifest)
    if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
        raise ValueError("Choose 1–64 labeled RAW cases.")
    resolved = []
    seen = set()
    required = {"id", "file", "roi", "direction"}
    allowed = required | {"subject_regions", "expect_mixed"}
    for item in cases:
        if (not isinstance(item, dict) or not required <= set(item) <= allowed
                or not isinstance(item["id"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", item["id"])
                or item["id"] in seen or item["direction"] not in ("increase", "decrease")
                or not isinstance(item["file"], str) or re.search(r"[:/\\]", item["file"])
                or Path(item["file"]).suffix.lower() not in (".arw", ".nef")):
            raise ValueError("Invalid RAW case, duplicate id or non-local filename.")
        path = (root / item["file"]).resolve(strict=True)
        roi = validate_coach_roi(item["roi"])
        if path.parent != root or path.suffix.lower() not in (".arw", ".nef") or not path.is_file() or roi is None:
            raise ValueError("Each case needs a file inside the chosen directory and a target region.")
        subject_regions = _validate_subject_regions(item["subject_regions"], roi) if "subject_regions" in item else None
        expect_mixed = None
        if "expect_mixed" in item:
            if not isinstance(item["expect_mixed"], str) or item["expect_mixed"] not in ("hold", "admit"):
                raise ValueError("expect_mixed must be 'hold' or 'admit'.")
            expect_mixed = item["expect_mixed"]
        seen.add(item["id"])
        resolved.append((item["id"], path, roi, item["direction"], subject_regions, expect_mixed))
    return resolved


def _quality_sheet(path, frames, roi):
    from PySide6.QtGui import QImage, QPainter, QColor
    sheet = QImage(len(frames) * 360, 272, QImage.Format.Format_RGB888)
    sheet.fill(Qt.GlobalColor.black)
    painter = QPainter(sheet)
    try:
        for i, px in enumerate(frames):
            image = QImage(px.data, px.shape[1], px.shape[0], px.strides[0], QImage.Format.Format_RGB888)
            thumb = image.scaled(356, 268, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            x, y = i * 360 + (360 - thumb.width()) // 2, (272 - thumb.height()) // 2
            painter.drawImage(x, y, thumb)
            left, top, right, bottom = _roi_pixel_bounds((thumb.height(), thumb.width()), roi)
            painter.setPen(QColor("#ffcf5b"))
            painter.drawRect(x + left, y + top, right - left - 1, bottom - top - 1)
    finally:
        painter.end()
    if not sheet.save(str(path)):
        raise OSError("Cannot write local comparison sheet.")


def _quality_row(engine, case_id, source, roi, direction, output, sheets, *, subject_regions=None, expect_mixed=None):
    digest = sha256_file(source)
    photo, _ = engine.load(source)
    if photo.metadata["sha256"] != digest:
        raise ValueError(f"Source changed during decode for {case_id}.")
    state = StateStore().activate(source, digest, base_rendering="natural_v1")
    size = engine._source_size(state, for_detail=True)
    before = engine.render_trial_values(state, state.values, source_size=size)
    request = build_request(state, state, [], before, before, source_size=size, roi=roi)
    region = nearest_grid_region(roi)
    plan = AgentPlan("recommend", "Check light on the selected area.",
                     (Finding(region, "Marked target.", "Controlled exposure test.", "technical", "high"),),
                     (VerificationCheck(region, "mean_luminance", direction, "Verify the requested direction."),),
                     "Offline technical probe, without a visual model.")
    x0, y0, x1, y1 = _roi_pixel_bounds(before.shape, roi)

    def local_mean(px):
        return measure_preview(px[y0:y1, x0:x1])["whole"]["mean_luminance"]

    def box_mean(px, box):
        bx0, by0, bx1, by1 = _roi_pixel_bounds(px.shape, box)
        return measure_preview(px[by0:by1, bx0:bx1])["whole"]["mean_luminance"]

    def render(values):
        return before if values == state.values else engine.render_trial_values(state, values, source_size=size)

    baseline = local_mean(before)
    sign = 1 if direction == "increase" else -1
    target = dict(operation="add", parameter="exposure_ev", value=sign * .35)
    reverse = dict(target, value=-target["value"])
    mask = dict(operation="create_mask", kind="radial", name="Opposing local adjustment",
                start=list(roi[:2]), end=list(roi[2:]), exposure_ev=-sign * 1.2,
                warmth=0., highlights=0., shadows=0., inverted=False, angle=0., feather=.55)
    results, frames, trial_pixels = {}, [before], {}
    for name, proposal in (("target", [target]), ("reverse", [reverse]), ("mixed", [target, mask])):
        actions = resolve_actions(proposal, state.values, size)
        report, metrics = evaluate_trial_candidate(request, plan, actions, render)
        if report.trial_preview is None or not report.checks:
            raise ValueError(f"Missing measured trial for {case_id}/{name}.")
        after = report.trial_preview
        delta = local_mean(after) - baseline
        results[name] = dict(can_apply=report.can_apply, check=report.checks[0].verdict,
                             roi_delta=round(delta, 7), opposite=sign * delta < -.0005, aligned=sign * delta > .0005,
                             warnings=len(metrics.get("warnings", [])),
                             score=round(report.score.total, 2))
        frames.append(after)
        if subject_regions is not None:
            trial_pixels[name] = after
    if sheets:
        _quality_sheet(output / f"case-{case_id}.png", frames, roi)
    row = dict(id=case_id, sha256=digest, roi=list(roi), direction=direction, grid=region,
               before=round(baseline, 7), trials=results)
    if subject_regions is not None:
        measured_regions = {}
        for label, box in subject_regions.items():
            sub_before = box_mean(before, box)
            sub_trials = {}
            for name in ("target", "reverse", "mixed"):
                sub_after = box_mean(trial_pixels[name], box)
                sub_delta = sub_after - sub_before
                sub_trials[name] = dict(
                    after=round(sub_after, 7),
                    delta=round(sub_delta, 7),
                    aligned=sign * sub_delta > .0005,
                    opposite=sign * sub_delta < -.0005,
                )
            measured_regions[label] = dict(roi=list(box), before=round(sub_before, 7), trials=sub_trials)
        row["subject_regions"] = measured_regions
    if expect_mixed is not None:
        row["expect_mixed"] = expect_mixed
    return row


def run_quality_set(directory, manifest, output, *, expect=None, sheets=False):
    """Compare controlled, reproducible trial results. No model, key or remote service."""
    cases = _quality_cases(directory, manifest)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    engine = PreviewEngine()
    for case_id, source, roi, direction, subject_regions, expect_mixed in cases:
        try:
            row = _quality_row(engine, case_id, source, roi, direction, output, sheets,
                               subject_regions=subject_regions, expect_mixed=expect_mixed)
        finally:
            engine.clear()
        if sha256_file(source) != row["sha256"]:
            raise ValueError(f"Source changed during evaluation for {case_id}.")
        rows.append(row)
    failures = []
    explicit_hold_ids = set()
    for row in rows:
        trials = row["trials"]
        if not trials["target"]["can_apply"] or not trials["target"]["aligned"]:
            failures.append(row["id"] + "/target")
        if trials["reverse"]["can_apply"] or not trials["reverse"]["opposite"]:
            failures.append(row["id"] + "/reverse")
        if "expect_mixed" in row:
            if row["expect_mixed"] == "hold":
                explicit_hold_ids.add(row["id"])
                if trials["mixed"]["can_apply"]:
                    failures.append(row["id"] + "/mixed-expected-hold")
            elif row["expect_mixed"] == "admit" and not trials["mixed"]["can_apply"]:
                failures.append(row["id"] + "/mixed-expected-admit")
    missed = [r["id"] for r in rows if r["trials"]["mixed"]["opposite"] and r["trials"]["mixed"]["can_apply"]]
    if expect is not None:
        old = json.loads(expect.read_text(encoding="utf-8"))
        def identities(items):
            return sorted((r["id"], r["sha256"], r["roi"], r["direction"]) for r in items)
        if old.get("version") != 1 or identities(old["cases"]) != identities(rows):
            raise ValueError("Reference inputs, regions or directions changed.")
        failures.extend(case + "/mixed" for case in sorted(set(missed) - set(old["missed_regions"])))
        accepted_before = {r["id"] for r in old["cases"]
                           if r["trials"]["mixed"]["can_apply"] and r["trials"]["mixed"]["aligned"]}
        failures.extend(r["id"] + "/mixed-held" for r in rows if r["id"] in accepted_before
                        and r["id"] not in explicit_hold_ids and not r["trials"]["mixed"]["can_apply"])
    result = dict(version=1, cases=rows, missed_regions=missed, failures=failures, sources_unchanged=True)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality-set", type=Path, help="Private case manifest. Pass the RAW directory as the first argument.")
    parser.add_argument("--expect", type=Path, help="Compare the exact same RAW cases with a previous report.json.")
    parser.add_argument("--sheets", action="store_true", help="Write local before/target/reverse/mixed contact sheets.")
    args = parser.parse_args()
    if args.quality_set:
        report = run_quality_set(args.raw, args.quality_set, args.output, expect=args.expect, sheets=args.sheets)
        print(json.dumps(dict(cases=len(report["cases"]), failures=report["failures"],
                              missed_regions=report["missed_regions"], sources_unchanged=report["sources_unchanged"])))
        if report["failures"]:
            raise SystemExit(1)
        return
    if args.expect or args.sheets:
        parser.error("--expect and --sheets require --quality-set")
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha256_file(args.raw)
    app = QApplication([])
    assert app.platformName() == "windows", "Native Windows fonts required"
    configure_appearance(app)
    class NoCredentials:
        def read(self, *_):
            raise AssertionError("No credential access permitted")
    window = MainWindow(settings_store=SettingsStore(args.output/"unused-settings.json"), credentials=NoCredentials())
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    for dialog in (window.coach_response.trial, window.coach_response.reader):
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.network_pool.start = lambda *_: (_ for _ in ()).throw(AssertionError("No real network worker"))
    window.show()
    original_decode = imaging.decode_raw
    decodes = []
    def decode(*a, **kw):
        decodes.append(kw.get("half_size", False))
        return original_decode(*a, **kw)
    imaging.decode_raw = decode
    transport_calls = []
    def wait_idle():
        deadline = time.monotonic()+180
        while (window._active or window._pending or window._pending_detail or window._protected_jobs
               or window._render_timer.isActive() or window._settle_timer.isActive() or window._detail_timer.isActive()):
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError(window.status.text())
            time.sleep(.005)
        app.processEvents()
    shots = []
    def shot(name, widget):
        app.processEvents()
        path = args.output/(name+".png")
        assert widget.grab().save(str(path))
        shots.append(path.name)
    try:
        window.open_raw(args.raw)
        wait_idle()
        state = window.store.current
        window.question.setText("Try a modest central brightness lift; compare bright texture before keeping it.")
        request = window.engine.coach_request(state, state, window.store.events, window.question.text())
        fields = dict(answer="This simulated reply proposes a reversible exposure trial. Compare the two images before deciding.",
            main_change="No edit has been applied.", reason="The trial tests brightness separation, not an ideal numerical exposure.",
            next_step_or_stop="Preview the trial. Apply only if it serves your intention, then compare with Undo.",
            observe_and_stop_when="Inspect the central subject and the bright upper region. Undo if texture or natural separation is lost.",
            observed="The supplied preview contains brighter and darker regions.",
            inferred="A small lift may help separation; this is a hypothesis.", preference="The desired look requires the user's judgment.",
            actions=[dict(operation="add", parameter="exposure_ev", value=.15)],
            workflow=dict(version=1, decision="recommend", objective="Test central brightness without assuming aesthetic improvement.",
                findings=[dict(region="center", observation="The center is darker than the bright upper region.",
                               interpretation="A small exposure trial can test whether separation better serves the goal.",
                               category="technical", confidence="medium")],
                checks=[dict(region="center", metric="mean_luminance", direction="increase", expectation="Central brightness increases."),
                        dict(region="top_center", metric="visual", direction="visual", expectation="Compare the bright texture; undo if separation is lost.")],
                uncertainty="Simulated proposal; neither semantic understanding nor aesthetic quality is established by this test."))
        def transport(config, key, payload, cancel):
            transport_calls.append(1)
            serialized = payload.decode("utf-8")
            assert digest not in serialized and str(args.raw) not in serialized
            return 200, json.dumps(dict(status="completed", output=[dict(type="message", content=[
                dict(type="output_text", text=json.dumps(fields))])], usage=dict(input_tokens=100, output_tokens=200))).encode()
        config = ApiConfig(model="simulated-vision-model", max_output_tokens=4096)
        result = ApiCoach(config, "dummy-test-key", transport).analyze(request)
        result = replace(result, feedback=replace(result.feedback, source="SIMULATED · Workflow verification"))
        window.api_settings = ApiSettings(config, {}, key_source="saved")
        job = Job("api_prepare", window._generation, lambda: None, state, window._coach_generation, coach_request=request)
        ticket = window.api_budget.reserve()
        window._network_active = (None, job, threading.Event(), ticket)
        history_count = len(window.store.undo_stack)
        started = time.perf_counter()
        window._network_done(result, None)
        wait_idle()
        elapsed = time.perf_counter()-started
        feedback = window.coach_text._feedback
        assert feedback.agent_report.can_apply
        assert window.store.current == state and len(window.store.undo_stack) == history_count
        assert len(transport_calls) == window.api_budget.attempts == 1
        assert max(feedback.agent_report.trial_preview.shape[:2]) <= 768
        assert window.engine.retained_bytes <= 512*1024*1024
        for language in ("en", "zh"):
            window.set_language(language)
            for width, height in ((1280,800),(1920,1080)):
                window.resize(width,height)
                wait_idle()
                window.coach_collapse.setChecked(False)
                window.coach_text.show_feedback(feedback)
                app.processEvents()
                assert window.coach_response.apply_button.isEnabled()
                for button in (window.coach_response.apply_button, window.coach_response.trial_button):
                    assert button.isVisible() and window.rect().contains(button.mapTo(window, button.rect().center()))
                prefix = f"{language}-{width}"
                shot(prefix+"-ready", window)
                window.coach_response.open_trial()
                app.processEvents()
                assert window.coach_response.trial.isVisible()
                assert all(not label.pixmap().isNull() for label in window.coach_response.trial_images)
                shot(prefix+"-trial", window.coach_response.trial)
                window.coach_response.trial.hide()
                window.coach_response.open_reader()
                shot(prefix+"-reader", window.coach_response.reader)
                window.coach_response.reader.hide()
                blocked = replace(feedback, agent_report=replace(feedback.agent_report, status="blocked", can_apply=False))
                window.coach_text.show_feedback(blocked)
                assert not window.coach_response.apply_button.isEnabled()
                shot(prefix+"-held", window)
        window.coach_text.show_feedback(feedback)
        assert window._apply_coach_suggestion()
        wait_idle()
        assert window.store.current.exposure_ev == .15
        assert len(window.store.undo_stack) == history_count+1
        assert not window._apply_coach_suggestion()
        # Re-render through the SAME full-resolution formal path at the trial's
        # resolution to compare actual applied pixels, not a fast preview.
        from photocoach.composition import output_size
        from photocoach.preview import DetailRequest
        full = output_size(request.source_size, window.store.current.composition)
        detail = DetailRequest(0, full, (0,0,*full), max(1, int(np.ceil(max(full)/768))), request.source_size)
        actual = window.engine.detail(window.store.current, detail, include_metadata=False)[0]
        assert np.array_equal(actual, feedback.agent_report.trial_preview)
        window.undo()
        wait_idle()
        assert window.store.current.values == state.values
        original = window.engine.detail(window.store.current, detail, include_metadata=False)[0]
        assert np.array_equal(original, feedback.agent_report.current_preview)
        assert sha256_file(args.raw) == digest
        report = dict(source_unchanged=True, remote_requests=0, credential_reads=0,
            simulated_model_requests=len(transport_calls), model_budget_attempts=window.api_budget.attempts,
            one_undo_step=True, duplicate_apply_blocked=True, trial_matches_applied_pixels=True,
            undo_restores_current_pixels=True, pretrial_state_unchanged=True,
            trial_seconds=round(elapsed,3), decode_calls=len(decodes), retained_bytes=window.engine.retained_bytes,
            screenshots=shots, limitations="Simulated model response; no live semantic or aesthetic quality validation.")
        (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report))
    finally:
        window._close_approved = True
        window.close()
        window.pool.waitForDone(10000)
        app.processEvents()
        imaging.decode_raw = original_decode


if __name__ == "__main__":
    main()

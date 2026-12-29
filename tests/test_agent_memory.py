"""Tests for Context Engineering: working memory, compaction, style memory privacy, and Playbook RAG."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from photocoach import api_coach as api
from photocoach.agent_memory import (
    PlaybookRAG,
    SessionWorkingMemory,
    StyleMemoryStore,
    TurnSummary,
    compact_conversation,
    compact_conversation_with_stats,
    measure_conversation_budget,
)
from photocoach.agent_runtime import AgentRuntime, RunBudget
from photocoach.agent_tools import ToolImage, ToolResult, build_default_tool_registry
from photocoach.coach import build_request
from photocoach.gradients import LinearGradient
from photocoach.state import EditValues, StateStore


def test_session_working_memory_binds_and_caps_at_six_turns():
    mem = SessionWorkingMemory(max_turns=6)
    for i in range(8):
        mem.record("photo-1", "sess-1", TurnSummary(i, f"Q{i}", "recommend", f"Objective {i}", ("inspect_region_100pct",), f"Exposure +{i}"))
    assert len(mem.entries()) == 6
    assert mem.entries()[0].state_version == 2
    mem.mark_last_applied("Exposure +7 (Applied)")
    assert mem.entries()[-1].applied is True
    assert "Applied" in mem.prompt_snippet() or "applied" in mem.prompt_snippet()

    # Photo/session switch clears working memory automatically
    mem.record("photo-2", "sess-2", TurnSummary(0, "New photo", "stop", "Check highlights"))
    assert len(mem.entries()) == 1 and mem.entries()[0].question == "New photo"


def test_compact_conversation_evicts_older_tool_images_but_pins_initial_and_latest():
    preview = np.full((32, 32, 3), 100, dtype=np.uint8)
    crop_old = ToolImage("Old 100% crop", preview)
    crop_new = ToolImage("Latest trial render", preview)
    messages = [
        {"role": "user", "text": "x" * 2000, "images": [("Current", preview)]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "inspect_region_100pct"}}]},
        {"role": "tool_results", "results": [ToolResult("c1", "inspect_region_100pct", True, {"ok": True}, images=(crop_old,))]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "propose_and_preview_trial"}}]},
        {"role": "tool_results", "results": [ToolResult("c2", "propose_and_preview_trial", True, {"ok": True}, images=(crop_new,))]},
    ]
    compacted = compact_conversation(messages, max_est_tokens=100)
    # Initial preview pinned
    assert len(compacted[0]["images"]) == 1
    # Older tool image evicted with compact marker
    old_res = compacted[2]["results"][0]
    assert old_res.images == ()
    assert old_res.payload["compacted_images"] == ["Old 100% crop"]
    # Latest tool image pinned
    assert len(compacted[4]["results"][0].images) == 1
    # Original list untouched
    assert len(messages[2]["results"][0].images) == 1


def test_style_memory_opt_in_persistence_and_privacy_filter(tmp_path):
    store = StyleMemoryStore(tmp_path / "style.json")
    assert store.enabled is False and store.preferences() == () and store.prompt_snippet() == ""

    # When disabled, record_applied_edit is a no-op
    before = EditValues()
    after = EditValues(base_rendering="natural_v1", highlights=-0.25, shadows=0.20,
                       local_gradients=(LinearGradient("g1", "Warm", (0.1, 0.1), (0.8, 0.8), warmth=0.4),))
    store.record_applied_edit(before, after, "Warm golden mountain")
    assert store.preferences() == ()

    # Opt in and record
    store.set_enabled(True)
    store.record_applied_edit(before, after, "Warm golden mountain")
    prefs = store.preferences()
    assert len(prefs) >= 1 and "natural_v1" in " ".join(prefs).lower()

    # Privacy filter rejects paths, raw extensions, keys, and hex hashes
    assert store.add_preference("Photo C:\\Users\\test\\7C204108.ARW") is False
    assert store.add_preference("Use key sk-1234567890abcdef") is False
    assert store.add_preference("Hash " + ("a" * 64)) is False
    assert store.add_preference("Prefers subtle contrast.") is True

    # Reload from disk verifies persistence & atomic schema
    reloaded = StyleMemoryStore(tmp_path / "style.json")
    assert reloaded.enabled is True
    assert "Prefers subtle contrast." in reloaded.preferences()

    reloaded.clear()
    assert reloaded.preferences() == ()


def test_style_history_is_live_only_and_discards_abandoned_branches(tmp_path):
    import gc
    from dataclasses import replace

    state = StateStore()
    state.activate(Path("never-retain-this.ARW"), "private-photo")
    store = StyleMemoryStore(tmp_path / "style.json")
    store.set_enabled(True)
    state.set_exposure(.45)
    entry = state.undo_stack[-1]
    store.record_applied_edit(entry.before, entry.after, history_entry=entry)
    saved = store.path.read_text(encoding="utf-8")
    assert entry.id not in saved and "never-retain" not in saved and "private-photo" not in saved
    assert not store.follow_history(replace(entry), redo=False)
    state.undo()
    assert store.follow_history(entry, redo=False)
    assert not store.follow_history(entry, redo=False)
    store.set_enabled(False)
    assert not store.follow_history(entry, redo=True)
    store.set_enabled(True)
    assert store.style_profile()["sample_count"] == 0
    del entry
    state.set_exposure(-.25)
    gc.collect()
    assert not state.redo_stack and not store._history


def test_style_history_never_overwrites_new_preferences_or_learns_a_failed_save(tmp_path, monkeypatch):
    state = StateStore()
    state.activate(Path("private.NEF"), "fixture")
    store = StyleMemoryStore(tmp_path / "style.json")
    store.set_enabled(True)
    state.apply_changes([("shadows", .2), ("highlights", -.25)])
    entry = state.undo_stack[-1]
    before = store.path.read_bytes()
    with monkeypatch.context() as patch:
        def fail():
            raise OSError("Disk full")
        patch.setattr(store, "save", fail)
        with pytest.raises(OSError):
            store.record_applied_edit(entry.before, entry.after, history_entry=entry)
    assert store.path.read_bytes() == before and store.prompt_snippet() == ""
    assert not store.follow_history(entry, redo=False)
    store.record_applied_edit(entry.before, entry.after, history_entry=entry)
    assert store.follow_history(entry, redo=False)
    store.add_preference("Keep low contrast.")
    assert not store.follow_history(entry, redo=True)
    assert StyleMemoryStore(store.path).preferences() == ("Keep low contrast.",)


def test_style_memory_learns_changed_controls_and_skips_unchanged_base(tmp_path):
    from dataclasses import replace

    path = tmp_path / "preferences.json"
    store = StyleMemoryStore(path)
    store.set_enabled(True)
    baseline = EditValues(base_rendering="natural_v1")
    original = path.read_bytes()
    store.record_applied_edit(baseline, baseline)
    assert path.read_bytes() == original and store.preferences() == ()
    store.record_applied_edit(baseline, replace(baseline, highlights=-0.3, shadows=0.25))
    reloaded = StyleMemoryStore(path)
    prefs = reloaded.preferences()
    assert len(prefs) == 2 and "Highlights" in prefs[0] and "Shadows" in prefs[1]
    assert "natural_v1" not in reloaded.prompt_snippet()
    assert reloaded.style_profile()["sample_count"] == 1


def test_playbook_rag_bilingual_retrieval_and_runtime_injection():
    rag = PlaybookRAG()
    hits_en = rag.search("sharpening halos edge masking noise 100%", top_k=3)
    assert any("detail" in h["id"] for h in hits_en)

    hits_zh = rag.search("金色山脊 丁达尔 斜射光", top_k=3)
    assert any("mountain_beam" in h["id"] for h in hits_zh)

    hits_hl = rag.search("高光过曝 天空 传感器 宽容度", top_k=3)
    assert any(h["id"] in ("pb_highlights_sky", "pb_cfa_headroom") for h in hits_hl)

    # Verify PlaybookRAG integrates into AgentRuntime observe context
    store = StateStore()
    state = store.activate(Path("test.ARW"), "test-id")
    px = np.full((32, 48, 3), 80, dtype=np.uint8)
    req = build_request(state, state, [], px, px, question="How do I sharpen without sky halos?")
    captured = []

    def transport(cfg, key, payload_bytes, cancel):
        captured.append(json.loads(payload_bytes.decode("utf-8")))
        ans = {f: "Check 100% crop first." for f in api.FEEDBACK_FIELDS}
        ans["actions"] = []
        ans["workflow"] = {
            "version": 1, "decision": "inspect", "objective": "Inspect at 100% first.",
            "findings": [{"region": "whole", "observation": "Reduced preview.", "interpretation": "Needs 100% check.",
                          "category": "technical", "confidence": "medium"}],
            "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Check 100% edges."}],
            "uncertainty": "Reduced preview cannot verify sharpening.",
        }
        return 200, json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(ans)}]}}]}).encode()

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    runtime = AgentRuntime(
        api.ApiCoach(cfg, "k", transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2),
        playbook=rag,
        style_memory_snippet="Prefers subtle highlight protection.",
        working_memory_snippet="- v0 Q='initial' -> stop",
    )
    res = runtime.run(req, state=state)
    assert res.feedback.agent_report.status == "no_edit"
    user_payload = captured[0]["contents"][0]["parts"][0]["text"]
    assert "playbook_hints" in user_payload
    assert "user_style_preferences" in user_payload
    assert "session_working_memory" in user_payload


def test_compact_conversation_six_turn_full_retouch_multi_image_stress():
    from photocoach.agent_memory import _estimate_message_tokens

    px = np.full((24, 24, 3), 110, dtype=np.uint8)
    # Turn 0 initial user images + 5 sequential tool_results turns (last turn holds 3 images + non-JSON Path payload)
    messages = [
        {"role": "user", "text": "x" * 1600, "images": [("Before", px), ("Current", px)]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "inspect_region_100pct"}}]},
        {"role": "tool_results", "results": [ToolResult("c1", "inspect_region_100pct", True, {"crop": 1}, images=(ToolImage("Crop #1", px),))]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "propose_and_preview_trial"}}]},
        {"role": "tool_results", "results": [ToolResult("c2", "propose_and_preview_trial", True, {"trial": 1}, images=(ToolImage("Trial #1", px),))]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "inspect_region_100pct"}}]},
        {"role": "tool_results", "results": [ToolResult("c3", "inspect_region_100pct", True, {"crop": 2}, images=(ToolImage("Crop #2", px),))]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "propose_and_preview_trial"}}]},
        {"role": "tool_results", "results": [
            ToolResult("c4a", "detect_scene_lighting_anchors", True, {"anchors": 1}, images=(ToolImage("Overlay #1", px),)),
            ToolResult("c4b", "propose_and_preview_trial", True, {"trial": 2}, images=(ToolImage("Trial #2", px),)),
        ]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "propose_and_preview_trial"}}]},
        {"role": "tool_results", "results": [
            ToolResult("c5a", "inspect_region_100pct", True, {"ref": Path("safe-path-repr")}, images=(ToolImage("Crop #3", px),)),
            ToolResult("c5b", "detect_scene_lighting_anchors", True, {"anchors": 2}, images=(ToolImage("Overlay #2", px),)),
            ToolResult("c5c", "propose_and_preview_trial", True, {"trial": 3}, images=(ToolImage("Trial #3", px),)),
        ]},
    ]
    orig_payload_snapshot = dict(messages[2]["results"][0].payload)

    # Should not crash on Path in payload and should evict older turns + earlier intra-turn images in keep_idx
    assert _estimate_message_tokens(messages[-1]) > 0
    compacted = compact_conversation(messages, max_est_tokens=1200)
    assert len(compacted[0]["images"]) == 2
    for idx in (2, 4, 6, 8):
        for res in compacted[idx]["results"]:
            assert res.images == ()
            assert "compacted_images" in res.payload
    last_results = compacted[-1]["results"]
    assert last_results[0].images == () and last_results[0].payload["compacted_images"] == ["Crop #3"]
    assert last_results[1].images == () and last_results[1].payload["compacted_images"] == ["Overlay #2"]
    assert len(last_results[2].images) == 1 and last_results[2].images[0].label == "Trial #3"

    # Idempotency + input immutability
    compacted_again = compact_conversation(compacted, max_est_tokens=1200)
    assert compacted_again == compacted
    assert len(messages[2]["results"][0].images) == 1
    assert messages[2]["results"][0].payload == orig_payload_snapshot
    assert len(messages[-1]["results"][0].images) == 1

    # Early-return branch must still shallow-copy inner lists and handle empty/None/single-result overflow
    assert compact_conversation([], max_est_tokens=0) == []
    assert _estimate_message_tokens({"role": "user", "text": None, "images": None}) == 0
    assert _estimate_message_tokens({"role": "tool_results", "results": None}) == 0

    small_msgs = [
        {"role": "user", "text": "short", "images": [("Current", px)]},
        {"role": "tool_results", "results": [ToolResult("s1", "analyze_color_zones", True, {"ok": True}, images=(ToolImage("C", px),))]},
    ]
    small_compacted = compact_conversation(small_msgs, max_est_tokens=6000)
    small_compacted[0]["images"].append(("Extra", px))
    small_compacted[1]["results"].append("extra-marker")
    assert len(small_msgs[0]["images"]) == 1 and len(small_msgs[1]["results"]) == 1

    # Single ToolResult carrying multiple images under tight budget keeps only its final image pinned
    multi_img_single = [
        {"role": "user", "text": "hi", "images": [("Current", px)]},
        {"role": "tool_results", "results": [
            ToolResult("m1", "multi", True, {"k": 1}, images=(ToolImage("Img A", px), ToolImage("Img B", px), ToolImage("Img C", px))),
        ]},
    ]
    pre_budget = measure_conversation_budget(multi_img_single)
    assert pre_budget["images"] == 4 and pre_budget["tool_images"] == 3 and pre_budget["messages"] == 2
    trimmed, stats = compact_conversation_with_stats(multi_img_single, max_est_tokens=0)
    assert len(trimmed[1]["results"][0].images) == 1
    assert trimmed[1]["results"][0].images[0].label == "Img C"
    assert trimmed[1]["results"][0].payload["compacted_images"] == ["Img A", "Img B"]
    assert stats["applied"] is True and stats["images_evicted"] == 2 and stats["tokens_saved"] > 0
    assert stats["before_tool_images"] == 3 and stats["after_tool_images"] == 1
    assert measure_conversation_budget([]) == {"est_tokens": 0, "images": 0, "tool_images": 0, "messages": 0}
    _, empty_stats = compact_conversation_with_stats([], max_est_tokens=0)
    assert empty_stats["applied"] is False and empty_stats["tokens_saved"] == 0


def test_compact_conversation_bounds_ollama_num_ctx_over_six_turn_full_retouch():
    from photocoach.adjustments import render_edit
    from photocoach.imaging import quantize_srgb

    def _run_with_compactor(compactor_fn):
        store = StateStore()
        state = store.activate(Path("C:/secret-dir/six-turn.ARW"), "secret-hash-6turn")
        px = np.full((48, 64, 3), 65, dtype=np.uint8)
        req = build_request(state, state, store.events, px, px,
                            question="Do a 6-turn full retouch.", source_size=(64, 48))
        cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
        seen_image_counts: list[int] = []
        seen_ctxs: list[int] = []
        turn_n = {"i": 0}

        def _ollama_tool(name, args, call_id):
            return json.dumps({
                "done": True, "done_reason": "tool_calls",
                "message": {"role": "assistant", "content": "",
                            "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": args}}]},
                "prompt_eval_count": 200, "eval_count": 30,
            }).encode()

        wf = {
            "version": 1, "decision": "recommend", "objective": "6-turn retouch look.",
            "findings": [{"region": "whole", "observation": "Dim raw.", "interpretation": "Lift safely.",
                          "category": "technical", "confidence": "medium"}],
            "checks": [{"region": "whole", "metric": "mean_luminance", "direction": "increase", "expectation": "Brighter."}],
            "uncertainty": "Reduced preview.",
        }

        def transport(c, key, payload_bytes, cancel):
            turn_n["i"] += 1
            n = turn_n["i"]
            doc = json.loads(payload_bytes.decode("utf-8"))
            seen_image_counts.append(sum(len(m.get("images") or ()) for m in doc["messages"]))
            seen_ctxs.append(doc["options"]["num_ctx"])
            if n == 1:
                return 200, _ollama_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}, "c1")
            if n == 2:
                return 200, _ollama_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.3}], "workflow": wf,
                }, "c2")
            if n == 3:
                return 200, _ollama_tool("inspect_region_100pct", {"x_norm": 0.1, "y_norm": 0.1, "size_px": 128}, "c3")
            if n == 4:
                return 200, _ollama_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.4},
                                {"operation": "set", "parameter": "shadows", "value": 0.2}], "workflow": wf,
                }, "c4")
            if n == 5:
                return 200, _ollama_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.45},
                                {"operation": "set", "parameter": "shadows", "value": 0.25},
                                {"operation": "set", "parameter": "contrast", "value": 0.12}], "workflow": wf,
                }, "c5")
            final_doc = {f: "Complete 6-turn retouch." for f in api.FEEDBACK_FIELDS}
            final_doc["actions"] = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "shadows", "value": 0.25},
                {"operation": "set", "parameter": "contrast", "value": 0.12},
            ]
            final_doc["workflow"] = wf
            return 200, json.dumps({
                "done": True, "done_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(final_doc)},
                "prompt_eval_count": 400, "eval_count": 90,
            }).encode()

        runtime = AgentRuntime(
            api.ApiCoach(cfg, "", transport=transport),
            build_default_tool_registry(),
            run_budget=RunBudget(max_llm_turns=6, max_tool_calls=12, max_trial_renders=4, retouch_mode="full_retouch"),
            compactor=compactor_fn,
        )
        res = runtime.run(
            req, state=state,
            render_trial=lambda vals: quantize_srgb(render_edit(np.full((48, 64, 3), 0.1, np.float32), vals)),
            render_crop_100pct=lambda x, y, s, apply_current_edits=True: (px, {"rect_px": [0, 0, 64, 48]}),
        )
        return res, seen_image_counts, seen_ctxs

    res_comp, comp_imgs, comp_ctxs = _run_with_compactor(compact_conversation)
    _, uncomp_imgs, uncomp_ctxs = _run_with_compactor(None)
    assert res_comp.turns_used == 6 and res_comp.feedback.agent_report.can_apply is True
    assert len(res_comp.feedback.inspected_crops) == 2
    assert max(comp_imgs) == 3 and comp_imgs[-1] == 3
    assert max(uncomp_imgs) == 7 and uncomp_imgs[-1] == 7
    assert comp_ctxs[-1] < uncomp_ctxs[-1]


def test_playbook_rag_bilingual_en_zh_recall_across_all_30_cards_and_fuzz():
    from photocoach.agent_memory import PLAYBOOK_CARDS

    assert len(PLAYBOOK_CARDS) >= 30
    ids = [c.id for c in PLAYBOOK_CARDS]
    assert len(ids) == len(set(ids))
    rag = PlaybookRAG()

    natural_queries = {
        "pb_underexposure": ("photo is way too dark in the shadows", "画面太暗欠曝了怎么提亮"),
        "pb_highlights_sky": ("bright sky clouds are blown out white", "天空高光过曝一片死白"),
        "pb_cfa_headroom": ("can I recover highlights from the RAW sensor?", "RAW传感器高光溢出还有宽容度可恢复吗"),
        "pb_base_rendering": ("natural vs neutral vs legacy base rendering shoulder", "基础渲染自然和中性有什么区别"),
        "pb_mountain_beam": ("add warm golden hour beam on mountain ridge peak", "给金色山脊和山峰加上日落丁达尔光束"),
        "pb_spotlight": ("add a 3D subject spotlight and darken surroundings", "给主体打一个聚光灯并压暗周围增加立体感"),
        "pb_sunbeam": ("add an overhead sunbeam ray glow from top", "顶部加一道柔和的耶稣光顶光"),
        "pb_window_light": ("directional side window light for portrait interior", "营造室内人像的侧光窗户光明暗对比"),
        "pb_rim_backlight": ("backlit rim light halo separation on silhouette", "逆光人像轮廓光分离"),
        "pb_sky_filter": ("graduated neutral filter to darken sky above horizon", "用渐变滤镜沿地平线压暗天空"),
        "pb_foreground_fill": ("lift dark foreground road shadow at the bottom", "给底部偏暗的前景补光提亮"),
        "pb_whites_blacks": ("adjust whites and blacks endpoints for punch", "调整白位黑位让黑白更通透"),
        "pb_contrast_curve": ("add subtle S curve contrast to fix flat gray midtones", "画面发灰用曲线和对比度增加通透感"),
        "pb_faded_blacks": ("blacks look washed out matte gray black point lifted", "黑点抬太高画面发灰像雾感怎么处理"),
        "pb_vibrance_vs_saturation": ("vibrance vs global saturation for dull muted colors", "色彩发闷用自然饱和度还是全局饱和度"),
        "pb_skin_hsl": ("portrait face skin complexion looks too orange red", "人像肤色偏黄偏红怎么用橙色调整"),
        "pb_foliage_hsl": ("tame harsh digital green yellow trees foliage grass", "风景里树叶和绿色植物太刺眼怎么调"),
        "pb_sky_hsl": ("deepen sky blue and water cyan aqua depth", "让天空的蓝色和海水青色更深邃"),
        "pb_color_grading": ("cinematic teal orange split toning color grading wheels", "用三向色彩分级色轮做电影感青橙分离色调"),
        "pb_white_balance": ("fix warm yellow color cast with white balance tint", "画面偏色怎么调白平衡色温和色调"),
        "pb_detail_sharpening": ("sharpening blurry edges with edge masking without halo", "锐化怕出光晕怎么配合边缘蒙版提升清晰度"),
        "pb_detail_nr": ("high ISO grain color chroma and luminance noise reduction", "高感噪点和彩噪多怎么平衡明度降噪"),
        "pb_camera_raw_preset": ("what is the Camera Raw default detail baseline preset", "Camera Raw默认细节预设参数是多少"),
        "pb_lens_corrections": ("fix lens barrel distortion vignette and purple lateral CA fringe", "消除镜头畸变暗角和边缘紫边彩边色差"),
        "pb_stop_abstain": ("is this dark low key silhouette already good enough to stop", "这张暗调剪影是不是已经完成不需要改了"),
        "pb_follow_up_review": ("follow up review did my adjustment help or should I undo revert", "效果复盘我刚才的调整有帮助吗还是撤销比较好"),
        "pb_spots_cleanup": ("remove sensor dust specks and distractions with spot heal or clone", "画面有传感器灰尘和杂物怎么用污点修复和仿制去除"),
        "pb_split_compare": ("compare before and after using split wipe divider hold backslash and snapshot A/B", "如何用分屏对比卷帘按住反斜杠和快照AB比较防止过度修图"),
        "pb_export_output": ("what export size max long edge jpeg quality and output sharpening for web", "网页分享导出选什么长边尺寸JPEG画质压缩和输出锐化"),
        "pb_look_presets": ("apply Warm Film starter look preset or import preset bundle JSON", "如何应用暖调胶片内置预设或导入导出预设包"),
    }
    assert set(natural_queries) == set(ids)
    for cid, (q_en, q_zh) in natural_queries.items():
        en_ids = [h["id"] for h in rag.search(q_en, top_k=3)]
        zh_ids = [h["id"] for h in rag.search(q_zh, top_k=3)]
        assert cid in en_ids, f"EN Recall@3 missed {cid}: {en_ids}"
        assert cid in zh_ids, f"ZH Recall@3 missed {cid}: {zh_ids}"

    # Guard against cross-card ranking collisions on common existing queries
    split_tone_ids = [h["id"] for h in rag.search("split tone", top_k=2)]
    assert split_tone_ids[0] == "pb_color_grading", split_tone_ids
    clean_edge_ids = [h["id"] for h in rag.search("clean edges at 100%", top_k=3)]
    assert "pb_spots_cleanup" not in clean_edge_ids, clean_edge_ids
    lighting_ids = [h["id"] for h in rag.search("How is the lighting?", top_k=2)]
    assert "pb_split_compare" not in lighting_ids, lighting_ids
    det_01_ids = [h["id"] for h in rag.search("Apply crisp sharpening without edge halos. Clean sharp landscape", top_k=2)]
    assert det_01_ids[0] == "pb_detail_sharpening" and "pb_export_output" not in det_01_ids and "pb_look_presets" not in det_01_ids, det_01_ids
    cam_raw_ids = [h["id"] for h in rag.search("what is the Camera Raw default detail baseline preset", top_k=2)]
    assert cam_raw_ids[0] == "pb_camera_raw_preset" and "pb_look_presets" not in cam_raw_ids, cam_raw_ids
    faded_ids = [h["id"] for h in rag.search("blacks look washed out matte gray black point lifted", top_k=2)]
    assert faded_ids[0] == "pb_faded_blacks" and "pb_look_presets" not in faded_ids, faded_ids
    preset_bundle_ids = [h["id"] for h in rag.search("How do I export a preset bundle JSON without overwriting existing presets?", top_k=2)]
    assert preset_bundle_ids[0] == "pb_look_presets", preset_bundle_ids

    spots_card = next(c for c in PLAYBOOK_CARDS if c.id == "pb_spots_cleanup")
    assert "64" in spots_card.guidance and "Spot removal" in spots_card.guidance
    assert spots_card.controls == ("spots",)
    split_card = next(c for c in PLAYBOOK_CARDS if c.id == "pb_split_compare")
    assert "Split Wipe" in split_card.guidance and "Hold (\\)" in split_card.guidance
    assert split_card.controls == ()
    export_card = next(c for c in PLAYBOOK_CARDS if c.id == "pb_export_output")
    assert "Coach actions cannot export files" in export_card.guidance and export_card.controls == ()
    presets_card = next(c for c in PLAYBOOK_CARDS if c.id == "pb_look_presets")
    assert all(
        name in presets_card.guidance
        for name in ("Warm Film", "Crisp Editorial", "Muted Matte", "High-Contrast B&W", "Cool Twilight", "photocoach-preset-bundle", "Apply WB", "Apply masks")
    )
    assert presets_card.controls == ()

    for empty_q in ("", "   \n\t", "!@#$%^&*()", "🎨📷", "\x00\x01"):
        assert rag.search(empty_q, top_k=3) == []
    assert rag.search(None, top_k=3) == []  # type: ignore[arg-type]
    assert len(rag.search("exposure shadows highlights color", top_k=99)) <= 5
    assert len(rag.search("exposure", top_k=0)) == 1
    assert isinstance(rag.search("exposure " * 500, top_k=2), list)


@pytest.mark.parametrize("kind", ["drag", "group", "preset"])
@pytest.mark.parametrize("last,expected_risk", [(1.25, True), (0.4, False)])
def test_trajectory_uses_committed_gesture_baseline(kind, last, expected_risk):
    store = StateStore()
    initial = store.activate(Path("sample.ARW"), "sample")
    store.begin_drag()
    store.set_exposure(-1.0)
    store.end_drag(cancel=True)
    if kind == "drag":
        store.begin_drag()
        store.set_exposure(0.2)
        store.set_exposure(0.6)
        store.end_drag()
    elif kind == "group":
        store.apply_changes([("contrast", 0.1), ("exposure_ev", 0.6)])
    else:
        store.apply_preset("Lift", EditValues(contrast=0.1, exposure_ev=0.6))
    store.set_exposure(last)
    events = store.project_events()
    end = events[-2]
    assert end["type"] == "gesture" and end["phase"] == "end"
    # The end marker itself makes no change in the project replay stream.
    assert end["edit_before"] == end["edit_after"]
    assert end["history_entry"]["before"] == initial.values.to_dict()
    memory = SessionWorkingMemory()
    for history in (events, events[-2:]):
        digest = memory.trajectory_digest(
            store.current.values, events=history, photo_id=initial.photo_id, session_id=initial.session_id,
        )
        assert digest["snapshots_analyzed"] == 3
        exposure = digest["axes"]["exposure_ev"]
        assert exposure["start"] == 0.0 and exposure["net_delta"] == last
        assert exposure["same_dir_steps"] == (2 if expected_risk else 0)
        assert ("exposure_ev" in digest["overcooking_risks"]) is expected_risk
        assert digest["reversing_parameters"] == []
        assert digest["risk_level"] == ("high" if expected_risk else "low")
    assert store.project_events() == events


def test_round36_trajectory_digest_and_cross_photo_style_profile(tmp_path):
    import pytest
    from photocoach.agent_memory import (
        evaluate_cross_photo_style_drift,
        evaluate_trial_trajectory_guard,
        summarize_edit_trajectory,
        validate_style_profile,
        validate_trajectory_digest,
    )

    # 1. Cumulative multi-step escalation + compound over-cooking + mask stack pressure
    snaps_esc = [
        EditValues(),
        EditValues(exposure_ev=0.60, saturation=1.22, contrast=0.20,
                   local_gradients=(LinearGradient("m1", "Sky", (0.0, 0.0), (1.0, 0.5)),)),
        EditValues(exposure_ev=1.10, saturation=1.35, contrast=0.32,
                   local_gradients=(
                       LinearGradient("m1", "Sky", (0.0, 0.0), (1.0, 0.5)),
                       LinearGradient("m2", "Ground", (0.0, 1.0), (1.0, 0.5)),
                   )),
        EditValues(exposure_ev=1.45, saturation=1.42, contrast=0.35,
                   local_gradients=(
                       LinearGradient("m1", "Sky", (0.0, 0.0), (1.0, 0.5)),
                       LinearGradient("m2", "Ground", (0.0, 1.0), (1.0, 0.5)),
                       LinearGradient("m3", "Rim", (0.2, 0.2), (0.8, 0.8)),
                   )),
    ]
    d_esc = summarize_edit_trajectory(snaps_esc)
    assert d_esc["snapshots_analyzed"] == 4
    assert d_esc["risk_level"] == "high"
    assert "exposure_ev" in d_esc["overcooking_risks"]
    assert "saturation" in d_esc["overcooking_risks"]
    assert d_esc["compound_overcooking"] is True
    assert d_esc["mask_count"] == 3
    assert any("Local masks accumulated" in w for w in d_esc["warnings"])

    # 2. Gentle single pullback (0.0 -> +0.60 -> +0.40) is NOT whipsaw reversing
    d_pullback = summarize_edit_trajectory([
        EditValues(),
        EditValues(exposure_ev=0.60),
        EditValues(exposure_ev=0.40),
    ])
    assert d_pullback["reversing_parameters"] == []
    assert d_pullback["risk_level"] == "low"

    # 3. True whipsaw reversals (0.0 -> +0.35 -> -0.25 -> +0.32) flagged cleanly
    d_whipsaw = summarize_edit_trajectory([
        EditValues(),
        EditValues(contrast=0.35),
        EditValues(contrast=-0.25),
        EditValues(contrast=0.32),
    ])
    assert "contrast" in d_whipsaw["reversing_parameters"]
    assert d_whipsaw["risk_level"] in ("moderate", "high")

    # 4. SessionWorkingMemory trajectory_digest merges StateStore events and strictly isolates photo switches
    store = StateStore()
    s0 = store.activate(Path(r"C:\Private\p1.ARW"), "hash-p1-secret")
    store.set_exposure(0.60)
    store.set_exposure(1.10)
    store.set_exposure(1.45)
    mem = SessionWorkingMemory()
    mem.record(s0.photo_id, s0.session_id, TurnSummary(0, "Lift", "recommend", "Brighten", parameters=s0.values.to_dict()))
    d_mem = mem.trajectory_digest(store.current.values, events=store.project_events(),
                                  photo_id=s0.photo_id, session_id=s0.session_id)
    assert "exposure_ev" in d_mem["overcooking_risks"]
    assert "Overcooking risk:" in mem.trajectory_prompt_snippet(
        store.current.values, events=store.project_events(), photo_id=s0.photo_id, session_id=s0.session_id
    )
    # Switching to photo-2 with same SessionWorkingMemory instance must NOT leak photo-1 snapshots
    d_other = mem.trajectory_digest(EditValues(), photo_id="photo-2", session_id="sess-2")
    assert d_other["snapshots_analyzed"] == 1 and d_other["overcooking_risks"] == [] and d_other["turns_recorded"] == 0

    # 5. Strict validation rejects paths, hashes, secrets, forbidden keys, NaN, bools, and oversize payloads
    bad_key = dict(d_esc, goal="leak")
    with pytest.raises(ValueError, match="Invalid trajectory digest structure"):
        validate_trajectory_digest(bad_key)
    bad_warn = dict(d_esc, warnings=[r"Read C:\Users\Private\7C204108.ARW"])
    with pytest.raises(ValueError, match="Unsafe literal"):
        validate_trajectory_digest(bad_warn)
    bad_hash = dict(d_esc, warnings=["Hash " + ("a" * 40)])
    with pytest.raises(ValueError, match="Hex hash"):
        validate_trajectory_digest(bad_hash)
    bad_bool = dict(d_esc, undo_count=True)
    with pytest.raises(ValueError, match="Invalid integer"):
        validate_trajectory_digest(bad_bool)

    # 6. StyleMemoryStore backwards-compatible 3-key load, opt-in profile, clear, and cross-photo drift guard
    legacy_path = tmp_path / "legacy-style.json"
    legacy_path.write_text(json.dumps({
        "schema_version": 1,
        "enabled": True,
        "preferences": ["Prefers subtle contrast."],
    }), encoding="utf-8")
    legacy_store = StyleMemoryStore(legacy_path)
    assert legacy_store.enabled is True
    assert legacy_store.preferences() == ("Prefers subtle contrast.",)
    assert legacy_store.style_profile()["sample_count"] == 0

    # Disabled store ignores record_applied_edit completely
    disabled_store = StyleMemoryStore(tmp_path / "disabled-style.json")
    disabled_store.record_applied_edit(EditValues(), EditValues(exposure_ev=0.35, contrast=0.15))
    assert disabled_store.style_profile()["sample_count"] == 0

    # Enabled store builds quantitative envelope across edits, persists across reload, and clears cleanly
    prof_path = tmp_path / "profile-style.json"
    st = StyleMemoryStore(prof_path)
    st.set_enabled(True)
    for ev_v, c_v, sat_v, vib_v in (
        (0.20, 0.08, 1.04, 0.12),
        (0.25, 0.06, 1.02, 0.15),
        (0.18, 0.10, 1.05, 0.10),
        (0.22, 0.07, 1.03, 0.14),
    ):
        st.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=c_v, saturation=sat_v, vibrance=vib_v))
    assert st.style_profile()["sample_count"] == 4
    assert "Typical applied range (4 edits)" in st.prompt_snippet(max_chars=450)
    reloaded = StyleMemoryStore(prof_path)
    assert reloaded.style_profile() == st.style_profile()
    drift_bad = reloaded.check_style_drift(EditValues(contrast=0.55, saturation=1.60))
    assert drift_bad["active"] is True and drift_bad["within_style"] is False
    assert {"contrast", "saturation"} <= set(drift_bad["drifted_parameters"])
    drift_ok = reloaded.check_style_drift(EditValues(exposure_ev=0.22, contrast=0.10, saturation=1.06, vibrance=0.16))
    assert drift_ok["within_style"] is True
    # Creative user intent (B&W high-contrast / ZH) overrides style-drift alarm
    drift_bw = reloaded.check_style_drift(EditValues(contrast=0.55, saturation=0.0), goal="高反差黑白摄影")
    assert drift_bw["within_style"] is True and drift_bw["override_detected"] is True
    reloaded.clear()
    assert reloaded.style_profile()["sample_count"] == 0 and reloaded.preferences() == ()

    # Corrupt style_profile fails closed safely
    corrupt_path = tmp_path / "corrupt-style.json"
    corrupt_path.write_text(json.dumps({
        "schema_version": 1,
        "enabled": True,
        "preferences": ["Prefers subtle contrast."],
        "style_profile": {"sample_count": -5, "preferred_base_rendering": {}, "axes": {}},
    }), encoding="utf-8")
    corrupt_store = StyleMemoryStore(corrupt_path)
    assert corrupt_store.enabled is False and corrupt_store.style_profile()["sample_count"] == 0

    # 7. evaluate_trial_trajectory_guard allows pullbacks and untouched extreme baselines, catches escalation/whipsaw
    g_push = evaluate_trial_trajectory_guard(
        d_esc, EditValues(exposure_ev=1.45, saturation=1.42), EditValues(exposure_ev=1.95, saturation=1.65)
    )
    assert g_push["within_guard"] is False and set(g_push["overcooking_violations"]) == {"exposure_ev", "saturation"}
    g_pull = evaluate_trial_trajectory_guard(
        d_esc, EditValues(exposure_ev=1.45, saturation=1.42), EditValues(exposure_ev=1.30, saturation=1.30)
    )
    assert g_pull["within_guard"] is True
    g_untouched = evaluate_trial_trajectory_guard(
        d_esc, EditValues(exposure_ev=1.45, saturation=1.42), EditValues(exposure_ev=1.45, saturation=1.42, shadows=0.12)
    )
    assert g_untouched["within_guard"] is True
    g_flip = evaluate_trial_trajectory_guard(d_whipsaw, EditValues(contrast=0.32), EditValues(contrast=-0.20))
    assert g_flip["within_guard"] is False and g_flip["reversal_violations"] == ["contrast"]
    g_unflip = evaluate_trial_trajectory_guard(d_whipsaw, EditValues(contrast=0.32), EditValues(contrast=0.14))
    assert g_unflip["within_guard"] is True
    with pytest.raises(ValueError, match="sample_count"):
        validate_style_profile({"sample_count": True, "preferred_base_rendering": {}, "axes": {}})
    assert evaluate_cross_photo_style_drift(None, EditValues())["active"] is False


def test_round37_dynamic_budget_phase3_compaction_negation_and_pullback(tmp_path):
    from photocoach.agent_memory import (
        _creative_override_axes,
        estimate_image_tokens,
        estimate_prompt_context_budget,
        estimate_text_tokens,
        evaluate_cross_photo_style_drift,
        summarize_edit_trajectory,
    )

    # 1. Dynamic CJK-aware text & protocol-aware image token estimation
    assert estimate_text_tokens("a" * 400, ascii_chars_per_token=4) == 100
    assert estimate_text_tokens("影" * 100, ascii_chars_per_token=4) > 100
    px_small = np.full((24, 24, 3), 100, dtype=np.uint8)
    px_hi = np.full((512, 768, 3), 100, dtype=np.uint8)
    px_sq = np.full((768, 768, 3), 100, dtype=np.uint8)
    assert estimate_image_tokens(px_small, protocol="gemini") == 256
    assert estimate_image_tokens(px_hi, protocol="gemini") == 532
    assert estimate_image_tokens(px_sq, protocol="gemini") == 784
    assert estimate_image_tokens(px_small, protocol="ollama") == 2200
    assert estimate_image_tokens(px_hi, protocol="ollama") == 2600
    assert estimate_image_tokens(px_sq, protocol="ollama") == 3200

    tools = build_default_tool_registry().specs()
    msgs_budget = [
        {"role": "user", "text": "CANARY_SECRET_QUESTION " + ("测试" * 40), "images": [("Current", px_hi)]},
        {"role": "assistant", "raw_message": {"role": "assistant", "content": "Calling tool", "thinking": "T" * 1000}},
        {"role": "tool_results", "results": [ToolResult("c1", "inspect_region_100pct", True, {"ok": True}, images=(ToolImage("Crop", px_sq),))]},
    ]
    ol_b = estimate_prompt_context_budget(msgs_budget, system_prompt="SYS" * 100, tools=tools, protocol="ollama")
    gem_b = estimate_prompt_context_budget(msgs_budget, system_prompt="SYS" * 100, protocol="gemini", has_final_schema=True)
    assert ol_b["image_tokens"] == 2600 + 3200
    assert ol_b["tool_schema_tokens"] > 0 and ol_b["format_schema_tokens"] == 0
    assert ol_b["context_limit"] >= 16384 and ol_b["headroom_tokens"] >= 0
    assert gem_b["image_tokens"] == 532 + 784
    assert gem_b["format_schema_tokens"] > 0 and gem_b["tool_schema_tokens"] == 0
    assert "CANARY_SECRET_QUESTION" not in json.dumps(ol_b)

    # 2. Phase-3 older-tool-payload compaction under pressure keeps latest turn & status keys, stays idempotent
    bulky_payload = {
        "source": "user_canvas_roi",
        "halo_risk": "low",
        "can_apply": True,
        "trial_index": 1,
        "score": {"total": 91.5, "extra_details": "z" * 1200},
        "huge_diagnostic_blob": ["item_" + str(i) for i in range(180)],
    }
    pressure_msgs = [
        {"role": "user", "text": "x" * 1600, "images": [("Current", px_small)]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "inspect_region_diagnostics"}}]},
        {"role": "tool_results", "results": [ToolResult("t1", "inspect_region_diagnostics", True, dict(bulky_payload), images=(ToolImage("ROI", px_small),))]},
        {"role": "assistant", "raw_parts": [{"functionCall": {"name": "propose_and_preview_trial"}}]},
        {"role": "tool_results", "results": [ToolResult("t2", "propose_and_preview_trial", True, dict(bulky_payload), images=(ToolImage("Trial #2", px_small),))]},
    ]
    compacted, stats = compact_conversation_with_stats(pressure_msgs, max_est_tokens=900)
    assert stats["applied"] is True and stats["images_evicted"] == 1 and stats["payloads_compacted"] == 1
    assert stats["tokens_saved"] > 200
    older_p = compacted[2]["results"][0].payload
    assert older_p["compacted_payload"] is True and older_p["compacted_images"] == ["ROI"]
    assert older_p["score"] == {"total": 91.5} and older_p["halo_risk"] == "low"
    # Latest tool turn remains completely uncompacted (both image and full payload preserved)
    latest_r = compacted[4]["results"][0]
    assert len(latest_r.images) == 1 and "compacted_payload" not in latest_r.payload and "huge_diagnostic_blob" in latest_r.payload
    # Input unmutated and re-compaction strictly idempotent
    assert "huge_diagnostic_blob" in pressure_msgs[2]["results"][0].payload
    compacted_again, stats_again = compact_conversation_with_stats(compacted, max_est_tokens=900)
    assert compacted_again == compacted and stats_again["applied"] is False and stats_again["payloads_compacted"] == 0

    # 3. Negation-aware creative override detection (EN/ZH)
    assert _creative_override_axes("Balanced look", "not too vivid — 不要太鲜艳") == set()
    assert _creative_override_axes("Avoid high contrast", "don't make it moody or matte") == set()
    assert "saturation" in _creative_override_axes("", "not too dark, but make colors vivid")
    assert "saturation" in _creative_override_axes("", "画面不够鲜艳，想更浓郁")
    assert {"saturation", "contrast"} <= _creative_override_axes("Dramatic high contrast B&W", "Black and white")

    st = StyleMemoryStore(tmp_path / "neg-style.json")
    st.set_enabled(True)
    for ev_v, c_v, sat_v in ((0.20, 0.08, 1.03), (0.24, 0.07, 1.04), (0.22, 0.09, 1.02)):
        st.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=c_v, saturation=sat_v))
    neg_drift = st.check_style_drift(
        EditValues(contrast=0.55, saturation=1.60),
        goal="Natural portrait",
        question="Keep it natural, not too vivid — 不要太鲜艳, avoid harsh contrast",
    )
    assert neg_drift["within_style"] is False and {"contrast", "saturation"} <= set(neg_drift["drifted_parameters"])

    # 4. Digest-level same-side pullback fix eliminates false overcooking/whipsaw/compound alarms
    for seq in (
        [EditValues(exposure_ev=1.80), EditValues(exposure_ev=1.50), EditValues(exposure_ev=1.25)],
        [EditValues(), EditValues(exposure_ev=1.60), EditValues(exposure_ev=1.25)],
        [EditValues(), EditValues(exposure_ev=0.30), EditValues(exposure_ev=0.70), EditValues(exposure_ev=0.15)],
    ):
        d_ok = summarize_edit_trajectory(seq)
        assert d_ok["overcooking_risks"] == [] and d_ok["escalated_parameters"] == [] and d_ok["reversing_parameters"] == []
        assert d_ok["risk_level"] == "low"

    d_sync_pull = summarize_edit_trajectory([
        EditValues(exposure_ev=1.60, contrast=0.50, saturation=1.45),
        EditValues(exposure_ev=1.25, contrast=0.35, saturation=1.30),
    ])
    assert d_sync_pull["compound_overcooking"] is False and d_sync_pull["risk_level"] == "low"

    d_extreme_still = summarize_edit_trajectory([EditValues(), EditValues(exposure_ev=2.40), EditValues(exposure_ev=2.10)])
    assert "exposure_ev" in d_extreme_still["overcooking_risks"]
    d_true_flip = summarize_edit_trajectory([EditValues(), EditValues(contrast=0.35), EditValues(contrast=-0.50)])
    assert "contrast" in d_true_flip["reversing_parameters"]

    # Round 37 audit edge cases: trailing negation, "不是", curly apostrophe, >48-char clause, conjunctive positive
    import pytest
    from photocoach.agent_memory import _validate_safe_digest_text

    assert _creative_override_axes("", "高反差就不用了，黑白不需要") == set()
    assert _creative_override_axes("", "保持自然，不是黑白") == set()
    assert _creative_override_axes("", "don’t make it vivid; a monochrome look is not desired") == set()
    assert _creative_override_axes("", "avoid pushing skin tones and background into overly harsh high contrast") == set()
    assert {"saturation", "vibrance"} <= _creative_override_axes("", "make it vivid and avoid harsh high contrast")
    with pytest.raises(ValueError, match="Unsafe literal"):
        _validate_safe_digest_text("sk-1234567890abcdef leaked", 120, "warnings")


def test_pass7_scene_classifier_isolation_persistence_and_undo(tmp_path):
    import numpy as np
    import pytest
    from dataclasses import replace
    from photocoach.agent_memory import (
        SCENE_STYLE_TAGS,
        StyleMemoryStore,
        classify_scene_tag,
        resolve_scene_style,
        validate_scene_profiles,
    )
    from photocoach.state import StateStore

    # 1. Deterministic classification across all 6 canonical lighting/tonal tags + invalid inputs
    assert SCENE_STYLE_TAGS == (
        "low_light", "high_contrast", "high_key", "warm_golden", "cool_twilight", "balanced"
    )
    assert classify_scene_tag(None) is None
    assert classify_scene_tag(np.zeros((2, 1, 3), dtype=np.uint8)) is None
    assert classify_scene_tag(np.full((16, 16, 3), 120, dtype=np.float32)) is None

    low_light = np.full((32, 32, 3), 45, dtype=np.uint8)
    high_contrast = np.zeros((32, 32, 3), dtype=np.uint8)
    high_contrast[:16, :] = 240
    high_key = np.full((32, 32, 3), 210, dtype=np.uint8)
    warm_golden = np.full((32, 32, 3), (200, 145, 95), dtype=np.uint8)
    cool_twilight = np.full((32, 32, 3), (95, 130, 195), dtype=np.uint8)
    balanced = np.full((32, 32, 3), 130, dtype=np.uint8)

    assert classify_scene_tag(low_light) == "low_light"
    assert classify_scene_tag(high_contrast) == "high_contrast"
    assert classify_scene_tag(high_key) == "high_key"
    assert classify_scene_tag(warm_golden) == "warm_golden"
    assert classify_scene_tag(cool_twilight) == "cool_twilight"
    assert classify_scene_tag(balanced) == "balanced"

    # 2. Scene isolation prevents cross-scene drift alarms and prompt leakage
    prof_path = tmp_path / "scene-style.json"
    st = StyleMemoryStore(prof_path)
    st.set_enabled(True)
    for ev_v, c_v in ((-0.10, 0.08), (-0.08, 0.06), (-0.12, 0.10)):
        st.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=c_v), scene_tag="high_key")

    assert st.style_profile_for_scene("high_key")[1] == "scene:high_key"
    assert st.style_profile_for_scene("low_light")[1] == "none"
    assert st.prompt_snippet(scene_tag="low_light") == ""
    assert st.check_style_drift(EditValues(exposure_ev=0.90, shadows=0.45), scene_tag="low_light")["active"] is False

    # Train independent low_light bucket
    for ev_v, sh_v in ((0.80, 0.40), (0.90, 0.50)):
        st.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, shadows=sh_v), scene_tag="low_light")

    assert "Scene (low light):" in st.prompt_snippet(scene_tag="low_light")
    assert st.check_style_drift(EditValues(exposure_ev=0.85), scene_tag="low_light")["within_style"] is True
    assert st.check_style_drift(EditValues(exposure_ev=0.85), scene_tag="high_key")["within_style"] is False

    # Thread-safe snapshot resolver matches preview classification
    snap = st.scene_snapshot()
    ll_snip, ll_prof, ll_tag = resolve_scene_style(snap, low_light)
    assert ll_tag == "low_light" and "Scene (low light):" in ll_snip and ll_prof is not None
    hk_snip, hk_prof, hk_tag = resolve_scene_style(snap, high_key)
    assert hk_tag == "high_key" and "Scene (high key):" in hk_snip and hk_prof is not None

    # 3. Reload persistence & exact Undo/Redo atomicity across global + scene buckets
    reloaded = StyleMemoryStore(prof_path)
    assert reloaded.scene_profiles() == st.scene_profiles()
    assert reloaded.style_profile() == st.style_profile()

    editor = StateStore()
    editor.activate(Path("twilight.arw"), "t" * 64)
    editor.apply_changes([("exposure_ev", 0.35), ("shadows", 0.25)])
    entry = editor.undo_stack[-1]
    before_global = reloaded.style_profile()
    before_scenes = reloaded.scene_profiles()
    reloaded.record_applied_edit(entry.before, entry.after, history_entry=entry, scene_tag="cool_twilight")
    after_global = reloaded.style_profile()
    after_scenes = reloaded.scene_profiles()
    assert "cool_twilight" in after_scenes and after_global["sample_count"] == before_global["sample_count"] + 1
    assert reloaded.follow_history(entry, redo=False) is True
    assert reloaded.style_profile() == before_global and reloaded.scene_profiles() == before_scenes
    assert reloaded.follow_history(entry, redo=True) is True
    assert reloaded.style_profile() == after_global and reloaded.scene_profiles() == after_scenes
    assert not reloaded.follow_history(replace(entry), redo=False)

    # 4. Corrupt scene_profiles fails closed; manual preference & legacy untagged fallback still work
    with pytest.raises(ValueError, match="Unknown scene tag"):
        validate_scene_profiles({"sunset_beach": {"preferences": [], "style_profile": {"sample_count": 0, "preferred_base_rendering": {}, "axes": {}}}})

    bad_path = tmp_path / "bad-scene.json"
    bad_path.write_text(json.dumps({
        "schema_version": 1,
        "enabled": True,
        "preferences": [],
        "scene_profiles": {"unknown_tag": {"preferences": [], "style_profile": {"sample_count": 0, "preferred_base_rendering": {}, "axes": {}}}},
    }), encoding="utf-8")
    bad_store = StyleMemoryStore(bad_path)
    assert bad_store.enabled is False and bad_store.scene_profiles() == {}

    manual_store = StyleMemoryStore(tmp_path / "manual-style.json")
    manual_store.set_enabled(True)
    manual_store.add_preference("Keep highlights natural.")
    assert manual_store.prompt_snippet(scene_tag="low_light") == "Keep highlights natural."

    legacy_path = tmp_path / "legacy-untagged.json"
    legacy_path.write_text(json.dumps({
        "schema_version": 1,
        "enabled": True,
        "preferences": ["Legacy rule."],
    }), encoding="utf-8")
    legacy = StyleMemoryStore(legacy_path)
    assert legacy.prompt_snippet(scene_tag="high_key") == "Legacy rule."
    assert legacy.style_profile_for_scene("high_key")[1] == "none"



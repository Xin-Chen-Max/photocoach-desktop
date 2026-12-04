"""Tests for Context Engineering: working memory, compaction, style memory privacy, and Playbook RAG."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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

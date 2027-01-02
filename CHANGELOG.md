# Release notes

## 0.12.11 (2027-01-02)

- Register existing system fonts for Windows offscreen desktop verification, keeping the sharpening controls fully within the viewport.
- Make the desktop self-check return prompt non-zero exit codes for invalid arguments and failures rather than hanging in a windowed exception dialog. Added regression coverage for geometry, error handling, and teardown; normal GUI launch and rendering are unchanged.

## 0.12.10 (2027-01-02)

- Keep AgentRuntime transport timeouts within the configured wall-clock budget, avoiding floating-point overshoot and negative elapsed times at the boundary.
- Added 26 deterministic regression and negative-control cases for bounded timeouts, expiration, cancellation, retry behavior and genuine transport errors; no changes to image rendering.

## 0.12.9 (2027-01-02)

- Avoid redundant native preview renders when returning from Compare or toggling clipping indicators on unchanged edits, reusing only exact, read-only cached frames.
- Added cache identity and negative-control tests for changed edits, sampling steps, partial regions and same-size coach previews. Tested RAW output remains pixel-identical; cached revisits are faster, new-edit latency is largely unchanged.

## 0.12.8 (2027-01-02)

- Reduce temporary memory for wide detail renders using overlapped horizontal tiles while preserving bit-exact float and 8/16-bit output in tested cases.
- Added regression coverage for tile seams and disjoint, in-place and overlapping output buffers. Two representative RAW inputs showed 33-40% lower peak working set in detail renders on the tested Windows host; speed varies by case and hardware.

## 0.12.7 (2027-01-01)

- Fixed a Color Grading issue where strong opposing luminance adjustments at low Blend could make lighter tones appear darker than neighboring tones in previews and exports.
- Added synthetic regression coverage for monotonic tone order, unaffected controls and 16-bit adjacent-code precision. Existing extreme grades may render differently; no real-photo or external-renderer accuracy claim.

## 0.12.6 (2027-01-01)

- Ignore remembered hue in candidate distance when either color-grading wheel has zero saturation, preventing inconsistent duplicate classification and eviction of neutral alternatives. Preserve active-color distance, saturation and luminance terms, thresholds and render behavior.
- Add synthetic regressions for shadows, midtones and highlights, including neutral equivalence, ranking and active-color controls. No renderer or real-photo color accuracy claim.

## 0.12.5 (2027-01-01)

- Count detail edge masking in trial distance when sharpening is active. Masking-only alternatives are no longer incorrectly treated as duplicates; no-sharpening masking remains a no-op.
- Add a synthetic regression and negative controls for duplicate detection, sharpening, and noise reduction. No renderer or color-processing changes.

## 0.12.4 (2026-12-31)

- When natural skin tones are explicitly requested, flag substantial warm skin-like color shifts from saturation, vibrance, or Color Mixer trials, including selected regions. Feed warnings into the existing scoring and repair loop so gentler candidates can rank higher. Manual Apply remains available; renderer and thresholds are unchanged.
- Add failing-before/passing-after synthetic regressions covering whole-image and selected-region cases, mild adjustments, and generic requests. No claim of face detection or universal color accuracy.

## 0.12.3 (2026-12-31)

- Preserve RAW identity across decode, camera comparison and batch export; reject replaced sources instead of mixing old and new pixels or metadata. Save portable relative RAW references when the RAW is within the project folder.
- Align editor and Coach reduced/detail previews with whole-region rendering, including non-divisible dimensions, all eight LibRaw orientation cases, native heal/clone color-aberration sampling, and edge-aware mask overlays.
- Strengthen the Coach verification gate for explicit brightness goals, foreground protection, warmth/style preservation, and magnitude limits on curve, detail, lens and grading changes. Improve flat-patch noise measurement and Bayer highlight estimates.
- Make current-only requests respect the comparison privacy setting throughout multi-turn tools; refresh batch style-memory preferences at start/retry, preserve undo/redo integrity, and bound the optional GPU probe.
- Expand synthetic regression tests and isolated-wheel checks. Native GPU, live-provider behavior and cross-renderer color accuracy require their own checks.

- Redact complete diagnostic filesystem paths when directory names contain dots or spaces, with regression coverage for Windows, UNC and POSIX styles.
- Correct neutral white-balance sampling geometry when viewing the uncropped Before baseline, while preserving saved edit state. Add an offline preview/export pixel comparison harness and regression tests.

## 0.12.2 (2026-12-28)

### Gallery Home, Focus View & Precision Darkroom Controls
- **Gallery Home & Interactive Compare**: Launches on a gallery Home page with drag-and-drop `.ARW`/`.NEF`/`.photocoach` loading, an interactive *Morning Alpenglow* (`denali.jpg`) RGB curve split comparison, **Resume editing** with live preview thumbnail, and local **Recent projects** (`recent_projects.json`, up to 3 paths).
- **Focus View & Compact Layout**: Press `F` (or click **Focus view**) to hide/restore side panels while preserving splitter widths and zoom; below `1140` logical pixels wide, Coach and editing tools share the right sidebar (**Back to edit**, middle-elided filenames).
- **40 Precision Sliders & Held-Key Undo**: Direct numeric input with range/decimal validation (`Click`, `F2`, or `Return` on macOS), held-arrow/page adjustment coalesced into one Undo step (`Esc` cancels), **Adjusted** section badges, neutral reset markers, incremental history list updates, refreshed Graphite vector icons & app icon (`PhotoCoach.png`/`.ico`), and non-blocking batched project saves (`64 MiB / 200,000-event` pre-write UTF-8 byte guard).

### Agent v2 Reliability, Streaming, Caching & Backlit Protection
- **Backlit Selected-Region Conflict Protection**: Freezes the encoded BT.709 bimodal dark-foreground mask on the *before* frame and blocks auto-apply (`SelectedRegionForegroundConflict`) when an aligned user-selected ROI brightens (`> +0.0005` linear) while the dark foreground darkens (`< -0.0005` linear), unless explicitly requested. Trial preview offers a Cancel-default **Apply anyway** confirmation with pre/post-modal state verification; unattended batch routes conflicted reports to `needs_review` with zero exported files.
- **Selected-Region Bimodal Spotlight Override**: Keeps spotlight isolation scoped strictly to `selected_region` + `spotlight` while preserving recipe parity elsewhere.
- **Ollama Streaming, Prompt Caching & Loopback OTel**: Added NDJSON `/api/chat` streaming with per-line cancellation and `2 MiB` bounds, session-scoped `prompt_cache_key` for `api.openai.com` with cross-protocol `cached_input_tokens` capture, and loopback-only OpenTelemetry / Arize Phoenix export (`otel_local.py`, `scripts/inspect_otel_traces.py`).
- **Adaptive Budgets & Per-Run Exact Render Cache**: Added bounded `PerRunRenderCache` (`max_entries=16`, `max_bytes=32 MiB`, keyed strictly by full immutable `EditValues`), Auto-only pruning of exhausted trial tools, and conservative two-consecutive-turn safe finalization.
- **Scene-Specific Style Memory & Diverse Ranking**: Opt-in per-scene preference buckets (`low_light`, `high_contrast`, `high_key`, `warm_golden`, `cool_twilight`, `balanced`) synced with Undo/Redo, multi-factor candidate tie-breaking with diversity-aware eviction, and **explicit user edit limits** checked before rendering/saving.
- **Selective Subset Verification & Batch Warning Gate**: Partial AI suggestion checkboxes re-render and verify only selected edits; unattended multi-turn batch routes unresolved warnings to `needs_review` with zero exported files; `TraceStore` uses collision-safe short filenames on Windows paths nearing `MAX_PATH`.

### Cross-Platform Support, Evaluation & P3 Polish
- **macOS Compatibility**: Added `platform_support.py`, `shortcuts.py`, `local_ai_controller.py`, `MacOSKeychainStore` (macOS Keychain persistence), Apple Silicon unified-memory GPU budgeting, POSIX `fcntl.flock` locking, and native `⌘` shortcut labels.
- **Benchmark Growth**: Expanded `photocoach-eval` to **101 deterministic scenarios / 30 categories** (`v1 26.7% -> v2 100.0%`).
- **P3 Fixes**:
  - macOS slider tooltip and accessible descriptions now report `Return or F2` / `Return` (Windows/Linux keep `F2` / `Enter`).
  - `verify_windows_bundle.py` checks `recent_projects.json` exclusion; `build_windows.py` bundles `LICENSE` and `THIRD_PARTY_NOTICES.md`.
  - `candidate_edit_distance` and `_mask_sort_key` now account for mask `angle`, `luma_feather`, and `edge_aware`.
  - `agent_eval.py` validates `--otel-endpoint` before creating output directories (exit code `2` on non-loopback endpoints).
  - `scripts/inspect_otel_traces.py` promotes `--trace-dir` (keeping `--trace-file` alias) and rejects regular files with exit code `2`.
  - `scripts/verify_wheel.py` passes `TMPDIR` and surfaces `pip wheel` `stdout`/`stderr` on failure.
- **Offline Verification**: **2,281 passed, 4 skipped** (public repo; Windows AMD64, Schema `15` / `phase1-sdr-srgb-v15`, zero new core runtime dependencies).

## 0.12.1

- Added Agent v2 bounded ReAct state-graph runtime (`AgentRuntime`: observe -> reason -> tool_call -> trial_render -> reflect -> finalize) with turn/tool/trial/timeout caps and deterministic checkpoint replay.
- Added Active Vision tools: 1:1 demosaiced crop inspection (`inspect_region_100pct`), normalized Bayer CFA sensor headroom probing (`probe_sensor_headroom`), and 8-band HSL/CIELAB zoning (`analyze_hsl_zones`).
- Added Visual Reflexion trial criticism loop (`propose_and_preview_trial`): renders trial edits through the live linear pipeline to self-repair overexposure, clipping, or no-op adjustments before final suggestions.
- Unified multi-protocol tool calling across Gemini (`thoughtSignature` + multimodal `$ref` `FunctionResponse.parts`), OpenAI Responses, Chat Completions, and local Ollama (`qwen3.6:27b`).
- Added Model Context Protocol (MCP `2025-06-18`) stdio server (`photocoach-mcp`) exposing editing, sensor diagnostics, and playbook tools to external MCP agents.
- Added 25-scenario evaluation and benchmark harness (`photocoach-eval`) testing reasoning, trial self-repair recovery, prompt-injection resilience, and tool robustness.
- Added zero-dependency bilingual BM25 Playbook RAG (24 pipeline-calibrated recipe cards) and privacy-preserving user style memory.
- Added 3D spotlight rig lighting masks, calibrated Detail engine, seamless zoom pyramid, and darkroom UI polish.

## 0.12.0

- Fixed sharpening and NR previews that used a larger effective radius during dragging than after refinement. Spatial filters now run before display reduction; inspect detail at 100%.
- Added manual lens correction, detail controls, Natural/Neutral base modes and schema 9 migration that keeps old project rendering in Legacy.
- Added explicit structured Coach actions, fixed target values, single-step application, stale-reply protection and a simpler collapsible Coach panel.
- Added optional local Ollama model preparation and English/Chinese controls.
- Added a standalone unsigned Windows AMD64 ZIP with licenses, dependency/source metadata and isolated runtime verification.
- Updated real-image verification scripts for settled detail frames, safe timeout messages and source-only public documentation.

## 0.10.2

Initial public source release.

- Non-destructive Sony ARW editing with tone controls, white balance, RGB curves, and HSL mixing.
- Linear/radial local adjustments, crop/straighten, grouped undo/redo, and schema 7 projects.
- Progressive adjustment previews with retained images during refinement.
- Full-resolution JPEG and 16-bit TIFF export.
- Optional manual AI coaching, saved connections, model selection, credential integration, and request limits.
- English documentation, offline regression tests, and local workflow/build verification tools.

Lens correction and other planned editing tools are not part of this release.

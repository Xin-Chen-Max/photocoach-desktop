# Testing and verification

## Current release: 0.12.11 (Schema 15 / `phase1-sdr-srgb-v15`)

Version 0.12.11 fixes two desktop self-check reliability issues: Windows offscreen font availability and prompt non-zero exits on invalid inputs or errors in a windowed bundle. Source-level regression tests preserve viewport containment, error diagnostics where a stream is available, and normal GUI launch. Image rendering is unchanged.

Version 0.12.10 corrects a deterministic remaining-wall-time calculation edge: a 15-second configured budget could previously produce 15.000000000000114 seconds for the transport. The correction preserves cancellation, expiration and genuine transport error handling; 26 new offline tests cover this boundary and related controls.

Version 0.12.9 reuses exact full-frame native preview results already in the bounded display cache. Comparison return and clipping-overlay toggles avoid redundant rendering while preserving source, edit, geometry and sampling identity. In one Nikon 21MP example (three paired runs), comparison return went from 2782 ms to 0.65 ms and clipping enabled from 2803 ms to 26.9 ms at the engine layer. These are medians for cached revisits, not P95 or new-edit latency.

Version 0.12.8 tiles wide detail-processing strips horizontally while keeping existing halo and output precision. On two representative full-resolution RAW inputs, all six decode/preview/export comparisons matched before/after hashes; peak working set during detail rendering fell 33-40% on the measured Windows host. Three samples per case are insufficient to estimate P95; actual results vary by hardware and edits.

Version 0.12.7 bounds opposing Color Grading luminance adjustments to preserve the order of nearby tones. In a synthetic comparison of 2,445 settings, the 246 reversing cases became ordered and the other 2,199 were bit-identical. Near-flat grades may receive a conservative adjustment; 16-bit precision uses extra working storage only when limiting is needed. No real-photo or external-renderer accuracy claim.

Version 0.12.6 makes zero-saturation color-wheel hue irrelevant to candidate distance. The synthetic regression checks all three grading zones, consistent near-duplicate ranking and active-color controls; rendering, thresholds and real-photo behavior have not been changed.

Version 0.12.5 distinguishes trials that differ only in detail masking when sharpening is active. If sharpening is disabled, masking remains a render no-op and does not contribute to candidate edit distance. This is a synthetic, offline candidate-diversity regression; the renderer is unchanged.

Version 0.12.4 adds an explicit natural-skin-tone check for saturation, vibrance and Color Mixer trials, including selected regions. It ranks gentler candidates when a significant skin-like color shift is detected. This advisory heuristic is verified with synthetic fixtures, not face detection or a guarantee of real-photo color accuracy. The renderer is unchanged.

Version 0.12.3 integrates RAW identity and preview/export consistency fixes, neutral white-balance geometry, AI verification and privacy improvements, and expanded offline regressions. See the changelog for details.

The `0.12.2` release includes Gallery Home with interactive *Morning Alpenglow* comparison, Focus view, compact `< 1140 px` layout, 40 precision sliders (`F2` / `Return` on macOS) with held-key Undo, Ollama NDJSON streaming, OpenAI `prompt_cache_key` & `cached_input_tokens`, loopback-only OpenTelemetry / Phoenix export, `PerRunRenderCache`, Auto trial-exhaustion pruning, backlit selected-region dark-foreground conflict protection, scene-specific style memory, diverse candidate ranking, multi-turn batch warning gating, Windows `MAX_PATH`-safe `TraceStore`, macOS Keychain & DMG support, and the 6 P3 fixes (**2,281 passed, 4 skipped** offline).

Run the offline checks locally without camera files or paid API calls:

```powershell
python -m pytest -q -rs
python scripts/run_agent_eval.py
python scripts/verify_wheel.py --output verification-runs/wheel-check
```

### Offline Agent evaluation (`scripts/run_agent_eval.py`)

The deterministic **101-scenario / 30-category** harness (`photocoach-eval`) measures v1 single-shot baseline vs v2 ReAct runtime across **26** rate metrics (`v1 26.7% -> v2 100.0%`), covering:

- Per-channel RGB clipping grounding (`clip_01..clip_03`)
- RGB curve & tonal-contrast grounding (`crv_01..crv_04`)
- Shadow near-black & split-tone grounding (`shd_01..shd_04`)
- 3-way color grading & neutral-gray balance grounding (`cbg_01..cbg_04`)
- Local-mask stack overfill, feather & backdrop halo grounding (`msk_01..msk_04`)
- Batch verification gating, mid-photo cloud-budget stop & sanitized replay (`batch_01..batch_04`)
- Prompt-injection defense, tool-fault recovery, trajectory/style-drift guards, ROI diagnostics, and context-budget compaction

### UI & layout verification

Offscreen Qt verification (`QT_QPA_PLATFORM=offscreen`) checks layout integrity across `1280×800` and `1920×1080` in English and Chinese:

```powershell
python scripts/verify_ux_layout.py --output verification-runs/ux-layout
python scripts/verify_gradients_layout.py --output verification-runs/gradients-layout
python scripts/verify_lens_layout.py --output verification-runs/lens-layout
python scripts/verify_auto_coach_layout.py --output verification-runs/auto-coach-layout
```

## Windows package checks

```powershell
python -m pip install -r requirements-build.txt
python scripts/build_windows.py --output dist/win64
python scripts/verify_windows_bundle.py dist/win64/PhotoCoach-0.12.11-win64.zip verification-runs/bundle --raw path/to/sample.ARW
```

## Evidence limits

- Real-RAW validation used owner-supplied Sony `.ARW` and Nikon `.NEF` files that are not redistributed.
- Screenshots in `README.md` are captured offscreen from the live Qt UI using processed showcase image fixtures and offline Coach text.
- Live cloud provider aesthetic quality, physical High-DPI monitor calibration, and code-signed binaries remain outside offline CI checks.

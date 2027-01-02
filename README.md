# PhotoCoach

A non-destructive RAW photo editor and bounded multimodal AI coaching agent (`observe -> reason -> tool_call -> trial_render -> reflect -> finalize`) with linear 16-bit processing, active 1:1 demosaiced crop and Bayer CFA sensor inspection, five deterministic visual grounding checks, batch auto-retouching with verification gates, and a read-only Model Context Protocol (MCP) server.

Original `.ARW` and `.NEF` files stay strictly read-only. Editing, project recovery, and export run locally. Multimodal coaching starts only when you ask for it, and suggested edits apply only on explicit confirmation.

![PhotoCoach gallery Home in English showing Morning Alpenglow and primary actions](docs/images/showcase/home-gallery-en.jpg)

![PhotoCoach gallery Home in Chinese with interactive Compare sample split view](docs/images/showcase/home-compare-zh.jpg)

![PhotoCoach refreshed Graphite darkroom editor with live histogram and AI Coach dock](docs/images/showcase/editor-workspace-en.jpg)

*Gallery sample: [Morning Alpenglow](https://npgallery.nps.gov/AssetDetail/e885fa3a-6679-4523-858e-9af1ae55d4b5) (public domain, NPS Photo / Mary Lewandowski), bundled locally in `src/photocoach/assets/denali.jpg`.*

## Before & After Showcase

All edits below run through PhotoCoach's non-destructive linear/sRGB RAW pipeline (**Schema 15 / `phase1-sdr-srgb-v15`**) with read-only `.ARW`/`.NEF` originals and single-step Undo.

**Twilight Cityscape (`DSC_0900.NEF` · Local `qwen3.6:27b` Full Retouch · 11 edits / 4 trials)** — `Exposure +1.8 EV`, `Shadows +0.7`, `Highlights -0.4`, `Contrast +0.1`, S-curve, warm sunset & blue sky HSL, Teal/Orange 3-way Color Grading, `Vignetting -0.4 EV`:

![Twilight cityscape before and after full retouch](docs/images/showcase/twilight-cityscape-before-after.jpg)

**Dusk Skyline Sunset (`DSC_0906.NEF` · Local `qwen3.6:27b` Full Retouch · 8 edits / 5 trials)** — `Exposure +1.8 EV`, `Highlights -0.7`, `Shadows +0.7`, `Contrast +0.25`, S-curve, sunset red/orange/yellow HSL + cool shadow / warm highlight Color Grading, `Vignetting -0.6 EV`:

![Dusk skyline sunset before and after full retouch](docs/images/showcase/sunset-skyline-before-after.jpg)

**Sunlit Rocky Hillside (`7C204108.ARW` · Local `qwen3.6:27b` Full Retouch · 10 edits / 2 trials)** — `Exposure +1.5 EV`, `Shadows +0.6`, `Highlights -0.2`, `Contrast +0.2`, S-curve, warm midtone / cool shadow Color Grading, earthy HSL boost, `Vignetting -0.5 EV`:

![Sunlit rocky hillside before and after full retouch](docs/images/showcase/sunlit-hillside-before-after.jpg)

**Edge-Aware Luminance-Range Local Masking (Anti-Halo)** — 4-panel comparison of dusk silhouette lighting (`Before` vs. `Unmasked Orb Halo` vs. `Luma Range + Edge-Aware Guided Filter` vs. `Effective Mask Overlay`):

![Edge-aware luminance-range local masking before and after anti-halo comparison](docs/images/showcase/local-mask-antihalo-before-after.png)

## Download (Windows & macOS)

- **Windows 64-bit (`v0.12.11`)**: Download **`PhotoCoach-0.12.11-win64.zip`** and `SHA256SUMS.txt` from the [v0.12.11 release](https://github.com/Xin-Chen-Max/photocoach-desktop/releases/tag/v0.12.11) — extract the entire ZIP and run **PhotoCoach/PhotoCoach.exe** (keep `_internal` beside it).
- **macOS Apple Silicon (`arm64`, `v0.12.11`)**: Download **`PhotoCoach-0.12.11-macos-arm64.dmg`** and `SHA256SUMS.txt` from the [v0.12.11 release](https://github.com/Xin-Chen-Max/photocoach-desktop/releases/tag/v0.12.11) — open the DMG and drag `PhotoCoach.app` into `Applications`.
  - *macOS first launch (ad-hoc signed)*: open **System Settings → Privacy & Security → Open Anyway**, or run `xattr -dr com.apple.quarantine /Applications/PhotoCoach.app`.
  - App data lives in `%LOCALAPPDATA%\PhotoCoach\` (Windows), `~/Library/Application Support/PhotoCoach/` (macOS), or `$XDG_DATA_HOME/PhotoCoach` (Linux). Saved cloud API keys use Windows Credential Manager on Windows and **macOS Keychain** on macOS (or remain session-only in memory).
- Python and required image/UI libraries are bundled; Ollama and AI model weights are separate. Verify downloads against `SHA256SUMS.txt`.

> Current release: **0.12.11** · Project schema **15** / pipeline **`phase1-sdr-srgb-v15`** · Offline regression suite: see [Testing](docs/testing.md) · Eval benchmark: **101 scenarios / 30 categories** (`v1 26.7% -> v2 100.0%`). Built automatically by [`.github/workflows/release-desktop.yml`](.github/workflows/release-desktop.yml) on `windows-latest` + `macos-15`.

## Key Features

### Darkroom Editing & UI Ergonomics
- **Full non-destructive RAW pipeline**: Sony `.ARW` and Nikon `.NEF` decoded read-only via LibRaw in linear float32 light (**Schema 15 / `phase1-sdr-srgb-v15`**).
- **Color, Tone & Detail**: Exposure, Highlights, Shadows, Whites, Blacks, Contrast, Vibrance, Saturation, Sensor White Balance (`Warmth` / `Tint` + neutral patch picker), Natural / Neutral / Legacy base renderings, shared RGB curve (with keyboard nudging), 8-color HSL Mixer, 3-way Color Grading wheels, and native-scale Detail (`Sharpening`, `Edge masking`, `Luminance NR`, `Color NR`, `DETAIL_HALO_PX = 20`).
- **Local Masks, Geometry & Presets**: Crop/straighten, manual Lens Distortion, Vignetting, Lateral CA (`ca_red` / `ca_blue`), healing/clone `SpotRemoval`, up to 4 Linear/Radial/Brush masks with luminance-range & edge-aware guided filtering (`MASK_EDGE_HALO_PX = 16`), Named Snapshots A/B, and reusable look presets (`presets.json` + portable JSON bundles).
- **Gallery Home, Focus View & Precision Controls**: Drag-and-drop launcher with interactive *Morning Alpenglow* curve comparison, **Resume editing** live thumbnail, local **Recent projects**, **`F`** Focus view, compact `< 1140 px` shared sidebar, **40** sliders with direct numeric entry (`F2`, or `Return` on macOS) and one-step Undo for held arrow keys, **Adjusted** badges, and non-blocking batched saves (`64 MiB / 200,000-event` UTF-8 pre-write limit).
- **Clear Darkroom Ergonomics**: High-contrast Graphite labels (`#f2f2f2` primary, `#a8d1ff` active / `#cfd4da` neutral values), bordered **Compare** group (`Before ▾` / `After` / `Split` / `Hold`), clear **Save project** vs **Export image** actions with an amber **`● Unsaved`** badge, and **collapsible right-side Coach dock** with 3 draft-only starter questions.
- **Full bilingual interface (`中文 / EN`)**: Top-bar language toggle with accessible names, native `⌘` shortcuts on macOS, focus rings, keyboard Tab order, and High-DPI layout verification.
- **Export**: Full-resolution or Lanczos-downscaled (no upscale) **JPEG (8-bit sRGB)** and **TIFF (16-bit sRGB)** with configurable JPEG quality, output sharpening, embedded sRGB ICC profile, and zero source EXIF/GPS.

### Bounded Multimodal AI Agent (Agent v2)
- **Modular acyclic grounding kernel**: `coach_grounding.py`, `coach_mask_grounding.py`, `coach_scoring.py`, and `coach_agent.py` (all under 2,000 LOC, zero `PySide6` widget imports), paired with declarative `GROUNDING_SPECS` telemetry in `telemetry.py`.
- **Five deterministic visual grounding checks**:
  1. Per-channel RGB highlight clipping vs all-channel 255 blowout
  2. RGB curve monotonicity, black-lift, shadow-crush & midtone slope
  3. Shadow near-black (`<= 5` / `= 0`) crush vs warm split-tone & blue-hour shadows
  4. 3-way CIELAB color grading, neutral-gray anchor, skin-band & WB conflict checks
  5. Local-mask stack EV overfill, feather hardness & bright/dark backdrop halo bleed
- **Active Vision & Reflexion**: 1:1 demosaiced crop (`inspect_region_100pct`), Bayer CFA headroom probing (`probe_sensor_headroom`), canvas ROI diagnostic probes (`inspect_region_diagnostics`), multi-candidate **Trial Ledger** with auto-backtracking, and interactive bilingual **Refine…** candidate steering.
- **Batch Auto-Retouch**: Queue folders or multiple `.ARW`/`.NEF`/`.photocoach` files with upfront confirmation, cloud hard call/USD caps, strict verification gating, outcome count/filter pills (`All` / `Needs review` / `Failed`), expandable gate disclosure, and sanitized replay.
- **Backlit Safety, Selective Apply & Adaptive Budgets**: Enforces explicit user edit limits before rendering/saving, re-verifies selected partial-suggestion subsets against their own pixels, guards backlit selected-region dark foregrounds with a Cancel-default **Apply anyway** confirmation, keeps opt-in per-scene style memory synced with Undo/Redo, ranks diverse candidates, caches exact `EditValues` renders within each run (`PerRunRenderCache`), and prunes exhausted trial tools in Auto mode.
- **Multi-protocol Streaming, Prompt Cache & MCP**: Gemini, OpenAI Responses (session `prompt_cache_key` & `cached_input_tokens`), Chat Completions, local Ollama (`qwen3.6:27b` with NDJSON streaming & cancellation), loopback-only OpenTelemetry / Arize Phoenix trace replay (`scripts/inspect_otel_traces.py --trace-dir`), bilingual BM25 Playbook RAG, read-only MCP stdio server (`photocoach-mcp`, protocol `2025-06-18`), and a **101-scenario / 30-category** offline evaluation benchmark (`photocoach-eval`, `v1 26.7% -> v2 100.0%`).

## Run from Source

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.\.venv\Scripts\python.exe -m photocoach
```

Or run the offline verification suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/run_agent_eval.py
```

## Documentation

- [Architecture and processing order](docs/architecture.md)
- [Usage guide](docs/usage.md)
- [Testing and verification](docs/testing.md)
- [Release notes](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

MIT — see [LICENSE](LICENSE).

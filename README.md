# PhotoCoach

A non-destructive RAW photo editor and bounded multimodal AI coaching agent (`observe -> reason -> tool_call -> trial_render -> reflect -> finalize`) with linear 16-bit processing, active 1:1 demosaiced crop and Bayer CFA sensor inspection, five deterministic visual grounding checks, batch auto-retouching with verification gates, and a read-only Model Context Protocol (MCP) server.

Original `.ARW` and `.NEF` files stay strictly read-only. Editing, project recovery, and export run locally. Multimodal coaching starts only when you ask for it, and suggested edits apply only on explicit confirmation.

![PhotoCoach editor workspace](docs/images/editor.png)

*Live PhotoCoach Qt interface with high-contrast Graphite darkroom controls, bordered **Compare** group, **Save project** / **Export image** clarity, amber **`● Unsaved`** badge, and collapsible right-side **Coach** dock (captured offscreen with a processed showcase fixture and offline Coach text).*

<details>
<summary><b>Empty-state Open / drag-and-drop workspace</b></summary>

![PhotoCoach empty-state drag-and-drop hero](docs/images/editor-empty.png)

</details>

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

- **Windows 64-bit (Latest Published Release)**: [PhotoCoach 0.12.0 portable ZIP](https://github.com/Xin-Chen-Max/photocoach-desktop/releases/tag/v0.12.0) — extract the entire ZIP and run **PhotoCoach/PhotoCoach.exe** (keep `_internal` beside it).
- **Windows x64 & macOS Apple Silicon (Automated Release Pipeline)**: [`.github/workflows/release-desktop.yml`](.github/workflows/release-desktop.yml) builds and verifies both **`PhotoCoach-<version>-win64.zip`** (Windows AMD64) and **`PhotoCoach-<version>-macos-arm64.dmg`** (macOS Apple Silicon `arm64`, ad-hoc signed) whenever a `v*` tag is pushed or triggered via **Actions → Run workflow**.
  - *macOS first launch (unsigned)*: right-click `PhotoCoach.app` → Open, or run `xattr -cr /Applications/PhotoCoach.app`. On macOS, API keys remain session-only in memory.
- Python and required image/UI libraries are bundled; Ollama and AI model weights are separate. Verify downloads against `SHA256SUMS.txt`.

> **Note**: Current source is at **0.12.1** plus post-0.12.1 darkroom UI ergonomics, modular Agent grounding, and batch retouch updates. Publish a new `v*` tag (or run the Release workflow manually) to generate updated Windows + macOS downloads.

## Key Features

### Darkroom Editing & UI Ergonomics
- **Full non-destructive RAW pipeline**: Sony `.ARW` and Nikon `.NEF` decoded read-only via LibRaw in linear float32 light (**Schema 15 / `phase1-sdr-srgb-v15`**).
- **Color, Tone & Detail**: Exposure, Highlights, Shadows, Whites, Blacks, Contrast, Vibrance, Saturation, Sensor White Balance (`Warmth` / `Tint` + neutral patch picker), Natural / Neutral / Legacy base renderings, shared RGB curve (with keyboard nudging), 8-color HSL Mixer, 3-way Color Grading wheels, and native-scale Detail (`Sharpening`, `Edge masking`, `Luminance NR`, `Color NR`, `DETAIL_HALO_PX = 20`).
- **Local Masks, Geometry & Presets**: Crop/straighten, manual Lens Distortion, Vignetting, Lateral CA (`ca_red` / `ca_blue`), healing/clone `SpotRemoval`, up to 4 Linear/Radial/Brush masks with luminance-range & edge-aware guided filtering (`MASK_EDGE_HALO_PX = 16`), Named Snapshots A/B, and reusable look presets (`presets.json` + portable JSON bundles).
- **Clear Darkroom Ergonomics**: High-contrast Graphite labels (`#f2f2f2` primary, `#a8d1ff` active / `#cfd4da` neutral values), bordered **Compare** group (`Before ▾` / `After` / `Split` / `Hold`), clear **Save project** vs **Export image** actions with an amber **`● Unsaved`** badge and window-title marker, **collapsible right-side Coach dock**, and an interactive **Open / drag-and-drop hero** supporting `.ARW`, `.NEF`, and `.photocoach`.
- **Full bilingual interface (`中文 / EN`)**: Top-bar language toggle with accessible names, focus rings, keyboard Tab order, and High-DPI layout verification.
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
- **Multi-protocol & MCP**: Gemini, OpenAI Responses, Chat Completions, local Ollama (`qwen3.6:27b`), bilingual BM25 Playbook RAG, read-only MCP stdio server (`photocoach-mcp`, protocol `2025-06-18`), and a **96-scenario / 29-category** offline evaluation benchmark (`photocoach-eval`, `v1 27.1% -> v2 100.0%`).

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

# Architecture

PhotoCoach is a single-process desktop RAW editor (Windows primary target; cross-platform pure-Python/Qt core). It has no hosted photo storage or database. Optional cloud requests and the separately managed local Ollama process sit outside the image-rendering worker.

```mermaid
flowchart LR
    UI[PySide6 darkroom UI] --> State[Validated immutable snapshots]
    State --> Render[Coalesced image worker]
    Render --> Guard[Photo, revision and viewport checks]
    Guard --> View[Preview & histogram]
    State --> Export[Formal JPEG / TIFF export]
    State --> Project[Local .photocoach project & history]
    State --> Review[Matching previews & request review]
    Review --> Runtime[AgentRuntime ReAct state graph]
    Runtime --> Ground[Grounding modules & trial scoring]
    Runtime --> Tools[1:1 crop, CFA probe, HSL & ROI probes]
    Ground --> Runtime
    Tools --> Runtime
    Runtime --> Feedback[Validated feedback & fixed targets]
    Feedback --> Apply[Explicit one-step application]
    Apply --> State
    MCP[MCP stdio server] --> Tools
```

## Module boundaries

| Area | Modules | Responsibility |
| --- | --- | --- |
| Desktop | `app.py`, `cli.py`, `home_ui.py`, `workspace_ui.py`, `workspace_widgets.py`, `preview_view.py`, `histogram.py`, `theme.py`, `i18n.py`, `ui_icons.py`, `shortcuts.py`, `platform_support.py` | Gallery Home, Focus view, compact `< 1140 px` shared sidebar, high-contrast Graphite layout, bordered Compare group, Save project vs Export image, collapsible right-side Coach dock, platform guards, bilingual EN/ZH controls |
| State | `state.py`, `composition.py`, `lens.py`, `detail.py`, `color_mixer.py`, `color_grading.py`, `gradients.py`, `snapshots.py`, `spots.py`, `presets.py` | Validated parameters, geometry, named snapshots, spot healing, reusable look presets and grouped undo/redo |
| Rendering | `imaging.py`, `adjustments.py`, `preview.py`, `detail_cache.py`, `scratch.py`, `render_timing.py` | RAW decoding, linear tone/spot/spatial processing, strips, `Scratch.stage()` recycling, cache reuse and timings |
| Controls | `curve.py`, `composition_ui.py`, `lens_ui.py`, `detail_ui.py`, `color_mixer_ui.py`, `color_grading_ui.py`, `gradient_ui.py`, `gradient_view.py`, `snapshots_ui.py`, `spots_ui.py`, `presets_ui.py`, `white_balance.py`, `edit_controls.py` | Parameter interaction and source-coordinate handles/picking/overlay |
| Persistence | `project.py`, `safe_io.py` | Versioned Schema 15 projects, migration/replay, hashing and atomic protected writes |
| Coach & Batch | `coach.py`, `api_coach.py`, `coach_actions.py`, `coach_view.py`, `coach_ui.py`, `auto_coach.py`, `batch_retouch.py`, `batch_ui.py`, `devmode.py` | Context, provider protocols, action validation, interactive trial comparison, candidate steering, batch auto-retouch gate & sanitized outcome filters |
| Agent Kernel | `agent_runtime.py`, `agent_runtime_cache.py`, `agent_runtime_diagnostics.py`, `agent_runtime_grounding.py`, `coach_agent.py`, `coach_grounding.py`, `coach_mask_grounding.py`, `coach_scoring.py`, `agent_tools.py`, `agent_memory.py`, `agent_eval.py`, `agent_eval_fixtures.py`, `agent_eval_grounding.py`, `agent_eval_transports.py`, `agent_eval_verifiers.py` | Bounded ReAct loop, `PerRunRenderCache`, Auto trial-exhaustion pruning, acyclic grounding/scoring modules (including backlit dark-foreground conflict protection & diverse ranking), active 1:1 & CFA tools, per-scene BM25 Playbook RAG & Undo-synced style memory, and 101-scenario eval harness |
| MCP & Telemetry | `mcp_server.py`, `telemetry.py`, `otel_local.py` | Read-only MCP stdio server (`2025-06-18`), declarative `GROUNDING_SPECS`, sanitized diagnostics, Windows long-path-safe `TraceStore`, path/key redaction, and loopback-only OpenTelemetry / Arize Phoenix export |
| Connections | `connections.py`, `settings.py`, `credentials.py`, `model_catalog.py`, `budget.py`, `text_probe.py`, `models.py` | Nonsecret settings, local `recent_projects.json`, Windows Credential Manager / macOS Keychain stores, catalogs, budgets, and compatibility names |
| Local AI | `ollama_client.py`, `local_runtime.py`, `local_ai_controller.py`, `local_models_ui.py` | Fixed loopback protocol with NDJSON streaming, owned process, Apple Silicon unified-memory budgeting, model preparation, and cancellation |

## Rendering order

RAW is opened strictly read-only. LibRaw handles sensor black/white levels, camera/custom sensor white balance, demosaicing and camera-to-linear-sRGB conversion. Its uint16 output becomes float32. Gamma is linear at decode and sRGB encoding occurs once downstream.

1. Crop, straighten and manual distortion sampling in linear light.
2. Linear vignetting, lateral CA scaling (`ca_red` / `ca_blue`), linear spot removal/healing (`spots.py`), continuous highlight-guarded exposure and luminance-weighted global/local highlights, shadows, and local warmth gated by perceptual luminance-range and edge-aware guided masks (`gradients.py`, `16`-pixel halo overlap).
3. Versioned base rendering, SDR clipping and sRGB encoding.
4. Whites/blacks, contrast, saturation and vibrance.
5. 3-way Color Grading (`color_grading.py`), HSL mixing (`color_mixer.py`), and shared RGB curve.
6. Encoded luminance/chroma detail filters (`DETAIL_HALO_PX = 20`).
7. Display reduction where needed and one output quantization.

Retained linear buffers share a 512 MiB limit and display buffers a 64 MiB limit. Large views use bounded strip workers inside the single active image job. `Scratch.stage()` recycles aligned temporary buffers per stage without altering numerical output.

## Privacy & safety boundaries

- Source `.ARW` and `.NEF` files are never modified, overwritten, or moved.
- Cloud AI requests require explicit user confirmation (unless explicitly skipped for the current session) and send only resized previews and compact edit summaries — never raw files, source EXIF/GPS, or API keys.
- Run diagnostics and batch outcome replay scrub filesystem paths, UNC paths, API keys, and hidden reasoning tokens via `telemetry.py`.
- All headless agent, grounding, scoring, telemetry, and batch modules import zero `PySide6` UI widgets.

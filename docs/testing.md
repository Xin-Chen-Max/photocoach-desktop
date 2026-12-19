# Testing and verification

## Current source snapshot (Schema 15 / `phase1-sdr-srgb-v15`, post-0.12.1)

The source snapshot includes darkroom UI ergonomics (high-contrast Graphite palette, bordered **Compare** group, **Save project** vs **Export image**, `● Unsaved` badge, collapsible right-side Coach dock, and interactive Open/drag-and-drop hero), modular acyclic Agent grounding (`coach_grounding.py`, `coach_mask_grounding.py`, `coach_scoring.py`, `coach_agent.py`), declarative `GROUNDING_SPECS` telemetry consolidation, and Batch Auto-Retouch verification gating.

Run the offline checks locally without camera files or paid API calls:

```powershell
python -m pytest -q -rs
python scripts/run_agent_eval.py
python scripts/verify_wheel.py --output verification-runs/wheel-check
```

### Offline Agent evaluation (`scripts/run_agent_eval.py`)

The deterministic **96-scenario / 29-category** harness (`photocoach-eval`) measures v1 single-shot baseline vs v2 ReAct runtime across **26** rate metrics (`v1 27.1% -> v2 100.0%`), covering:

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
python scripts/verify_windows_bundle.py dist/win64/PhotoCoach-0.12.1-win64.zip verification-runs/bundle --raw path/to/sample.ARW
```

## Evidence limits

- Real-RAW validation used owner-supplied Sony `.ARW` and Nikon `.NEF` files that are not redistributed.
- Screenshots in `README.md` are captured offscreen from the live Qt UI using processed showcase image fixtures and offline Coach text.
- Live cloud provider aesthetic quality, physical High-DPI monitor calibration, and code-signed binaries remain outside offline CI checks.

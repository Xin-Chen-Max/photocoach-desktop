PhotoCoach for macOS (Apple Silicon / arm64)
=============================================

Install
-------
1. Open the downloaded DMG (`PhotoCoach-<version>-macos-arm64.dmg`).
2. Drag `PhotoCoach.app` into the `Applications` folder.

First Launch (Unsigned Build / Gatekeeper)
------------------------------------------
This release is ad-hoc signed without a paid Apple Developer notarization certificate.
If macOS says the app cannot be opened or is from an unidentified developer:
- Right-click `PhotoCoach.app` in `Applications` -> Open -> Open, OR
- Open System Settings -> Privacy & Security -> click "Open Anyway", OR
- Run in Terminal:
    xattr -cr /Applications/PhotoCoach.app

Notes
-----
- Original `.ARW` and `.NEF` RAW files stay strictly read-only.
- Python and required image/UI libraries are bundled inside the `.app`.
- Ollama and AI model weights are separate downloads.
- API key storage currently uses Windows Credential Manager on Windows; on macOS,
  keys remain session-only in memory and are never written to project files.
- Keyboard shortcuts: use `Ctrl` or `Cmd` equivalents in Qt menus; `Hold \` peeks Before.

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
- Open System Settings -> Privacy & Security -> scroll to Security -> click "Open Anyway", OR
- Run in Terminal to remove only the quarantine flag:
    xattr -dr com.apple.quarantine /Applications/PhotoCoach.app

Notes
-----
- On Home, drop a photo or project, or use Open RAW photo (⌘O). Compare
  sample lets you try the divider without opening a file. Click the PhotoCoach
  icon in the editor to return home, then Resume editing to continue.
- With the photo focused, press F to hide or restore the side panels.
- Click any editing slider's value or press Return on the slider. Type the
  displayed units. Return confirms. Esc cancels typing or a drag.
- Hold an arrow to adjust a slider. Release to finish one edit.
  Esc cancels the hold. Separate key taps remain separate edits.
- Double-click a slider to reset it. Choose Apply white balance to commit
  Warmth, Tint or RGB gains. Brush size and feather affect the next stroke.
- Clear list removes recent project paths only. It leaves project files intact.
- Keep .photocoach files private. They contain the RAW reference, goal and history.
  Save beside the RAW to store just its filename. Copy both files together.
  Projects saved elsewhere may include a full path with your username.
  If prompted, locate the identical RAW. Use Export image for a JPEG or 16-bit TIFF.
- Original `.ARW` and `.NEF` RAW files stay strictly read-only.
- Python and required image/UI libraries are bundled inside the `.app`.
- Ollama and AI model weights are separate downloads. If `Ollama.app` is already
  running on `127.0.0.1:11434`, choose Existing local Ollama service.
- Settings, UI preferences, and user presets live in
  `~/Library/Application Support/PhotoCoach/`.
- Saved cloud API keys use macOS Keychain (or remain session-only in memory) and
  are never written to settings JSON or project files.
- Keyboard shortcuts use `⌘` (Cmd) equivalents (`⌘Z`, `⇧⌘Z`, `⌘O`, `⌘S`,
  `⌘Return`); `Hold \` peeks Before.

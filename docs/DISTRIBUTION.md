# Building the installers

Two installers for the Free edition, built on a Mac with Apple Silicon:

| | Mac | Windows |
|---|---|---|
| File | `ChurchTranslate-Pro-<version>-free-mac.pkg` | `ChurchTranslate-Pro-<version>-free-windows.zip` |
| Install | the standard Mac installer window | unzip, double-click `Install.cmd` (no administrator needed) |
| Opens as | its own app window (Tauri) | its own app window (Microsoft Edge app mode, part of Windows 10/11) |
| Inside | Python 3.12, the AI engine (MLX), screens, cloudflared | Python 3.12, the AI engine (faster-whisper with NVIDIA CUDA 12 / cuDNN 9), screens, cloudflared |
| AI models | not inside: downloaded in the app (Models page) | same |

Everything works offline once the models are on the computer. Nothing is downloaded during a service.

```
scripts/package/build_mac.sh free
scripts/package/build_windows.sh free      # assembled on the Mac (Windows packages via uv --python-platform)
```

- Build files stay on an APFS disk image (`.cache/package/build.sparseimage`, mounted at `/Volumes/CTBuild`).
- The Python runtime is python-build-standalone 3.12 with exactly the packages in `backend/uv.lock`; it is rebuilt
  whenever that list changes, and each installer records its runtime id (an update that needs other Python parts
  asks for the full installer).
- `edition.json` in the app holds only `edition`, `church_name` and `defaults`.
- cloudflared is pinned (`CLOUDFLARED_VERSION`, Apache-2.0) and bundled.

## Updates and releases
`scripts/release/release.sh X.Y.Z --notes notes.txt` checks everything, writes the version, builds the update
(backend + screens, signed with the maintainer's Ed25519 key) and, with `--full`, the installers, then publishes a
GitHub release. The app reads `latest-<edition>.json` (+ `.sig`) from the newest release. Forks must create their
own signing key (`scripts/release/keygen.py`) and set `FEED` in `backend/churchtranslate/update/__init__.py`.

## Signing (honest costs)
The installers are **not signed with paid certificates**. They work; the first start shows one warning:
- **Mac:** System Settings → Privacy & Security → *Open Anyway* (once). To remove it: Apple Developer Program
  (US$99 per year), Developer ID certificate, hardened runtime, notarization.
- **Windows:** SmartScreen → *More info* → *Run anyway*. To remove it: a code-signing certificate (for example
  Microsoft Artifact Signing, about US$10 per month); reputation builds over time.

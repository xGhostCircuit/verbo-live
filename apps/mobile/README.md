# Verbo Live phone app (listeners)

Owner 2026-11-23: a free app for listeners, downloaded from verbolive.com, no App Store / Google Play, no fees.

## What it is
- `android/`: a small native Android app (Java, no framework). One full-screen WebView:
  - no church yet → its own start page (`assets/start.html`: scan the church QR code, type the address, recent churches);
  - a church → that church's own phone page (the same `listener/static/` page browsers get). In the app the page
    detects `window.VerboApp` and only shows text and controls; `ListenService` keeps the connection and plays the
    sound (Media3 ExoPlayer) as a foreground "media playback" service, so it goes on with the screen locked.
    The audio rules are a copy of `listen.js` (`onSpeak`/`playNext`: in order, once, 4 s after the church voice began
    it, 1.15× only when really behind). **Change both together.**
- Bridge page → app: `{type: attach | start | volume | skip | resume | switch}`; app → page: the server's own events
  plus `_conn`, `_started`, `_audio`, `_paused`. In a phone browser nothing changes.
- Only real Verbo Live addresses open (the app checks `/healthz` first); other links open in the phone's browser.
- The Android browser page shows "Open it in the app" (`intent://open?url=…`, falls back to verbolive.com/app).
- `website/app/index.html`: the download page for verbolive.com/app (put `verbo-live.apk` next to it).
- iPhone: not built. A real iPhone app needs Apple's $99/year account, which the owner declined; the free unofficial
  route (SideStore/AltStore .ipa, re-signed every 7 days by the listener) needs Xcode first. Until then iPhones use
  the phone page in Safari.

## Build (all tools on the USB drive, never the Mac's own disk: owner rule)
```
cd apps/mobile/android && source ./env.sh      # Java, Android SDK, Gradle caches → .cache/android on the drive
gradle assembleRelease                         # → app/build/outputs/apk/release/app-release.apk (signed)
```
- The Android SDK and the test phone live in an APFS disk-image FILE on the drive (`.cache/android/avd.sparseimage`,
  mounted at /Volumes/VerboAVD by env.sh): the emulator hangs on exFAT (no hard links for its file locks).
- `env.sh` uses the space-free link `/Volumes/Projects/.verbo-android` → `.cache/android` (tools break on spaces).
- **Signing key**: `.cache/android/signing/verbo-release.jks` + `signing.properties` (passwords). Not in git. **Keep a
  backup copy**: without it phones cannot install updates over the old app.
- Raise `versionCode`/`versionName` in `app/build.gradle.kts` for every new download.

## Test (TEST fixture, not a real service)
```
cd backend && uv run python ../scripts/mobile/fake_service.py      # beeps + "TEST sentence N", port 8899
source apps/mobile/android/env.sh; emulator -avd verbo_test -no-window -no-audio &
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -a android.intent.action.VIEW -d "verbolive://open?url=http://10.0.2.2:8899"
```
Measured 2026-11-23 on the emulator (Android 16 image, no real phone yet): screen locked 60 s and 3 min, every
TEST clip kept downloading and the player stayed playing; page reload keeps playing and stays started; deep link
opens the church on first launch. **Not yet tested: a real Android phone, Doze after a long time locked, Bluetooth
headphones, the church Wi-Fi → direct switch, the QR scanner (needs Google Play services, not on the test image).**

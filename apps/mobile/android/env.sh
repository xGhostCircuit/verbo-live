# Source this before any Android build/emulator command. Owner rule: ALL tools, downloads and caches live on the
# external drive (.cache/android), NEVER on the Mac's own disk (no ~/.gradle, ~/.android, ~/.m2).
ROOT="$(cd "$(dirname "${(%):-%x}")/../../.." 2>/dev/null && pwd)"; [[ -d "$ROOT/.cache" ]] || ROOT="/Volumes/Projects/Mac/Verbo Live Translator"
# Tools break on the space in "Verbo Live Translator": use the space-free link /Volumes/Projects/.verbo-android
# (on the same USB drive) that points to .cache/android.
C="/Volumes/Projects/.verbo-android"; [[ -e "$C" ]] || ln -sfn "$ROOT/.cache/android" "$C"
[[ -d /Volumes/VerboAVD ]] || hdiutil attach "$C/avd.sparseimage" -mountpoint /Volumes/VerboAVD -nobrowse >/dev/null 2>&1
export JAVA_HOME="$(ls -d "$C"/jdk/*/Contents/Home | head -1)"
export ANDROID_HOME="/Volumes/VerboAVD/sdk" ANDROID_SDK_ROOT="/Volumes/VerboAVD/sdk"  # inside the APFS image (exFAT hangs the emulator)
export ANDROID_USER_HOME="$C/user-home" ANDROID_EMULATOR_HOME="$C/user-home"
# the test phone cannot run on exFAT (it hangs): it lives in an APFS disk-image FILE on the same USB drive
export ANDROID_AVD_HOME="/Volumes/VerboAVD/avd"
export GRADLE_USER_HOME="$C/gradle-home"
export KOTLIN_DAEMON_DIR="$C/kotlin-daemon"
export JAVA_TOOL_OPTIONS="-Duser.home=$C/user-home"
export PATH="$JAVA_HOME/bin:$C/gradle-9.9.2/bin:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"
mkdir -p "$ANDROID_AVD_HOME" "$GRADLE_USER_HOME"
# adb ignores ANDROID_USER_HOME for its key (~/.android/adbkey): give it the drive as home
adb() { HOME="$ANDROID_USER_HOME" command adb "$@"; }
emulator() { HOME="$ANDROID_USER_HOME" command emulator "$@"; }

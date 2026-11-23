"""Put the AI models into an installer's "AI models" folder (step 18; owner 2026-11-14: every installer installs
its models). Real files only (no Hugging Face cache links: they break on exFAT drives, USB sticks and Windows),
only the version each model's refs/main points to. Re-running only copies what changed.

  python3 export_models.py mac      <drive models/>                         <dest "AI models">
  python3 export_models.py windows  <drive models/> <drive models-windows/>  <dest "AI models">
"""

import subprocess
import sys
from pathlib import Path

NOT_USED = ("models--coqui--", "models--ESpeech--")  # evaluated once, not in the app
VOICES = ("silero", "piper", "kokoro-onnx", "voice_samples")  # every platform


def rsync(src: Path, dst: Path, *opts: str) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", *opts, "--exclude", "._*", f"{src}/", f"{dst}/"], check=True)


def export_cache(cache: Path, dst: Path, skip: tuple[str, ...]) -> list[str]:
    done = []
    for repo in sorted(cache.glob("models--*")):
        ref = repo / "refs" / "main"
        if repo.name.startswith(skip) or not ref.is_file():
            continue
        rev = ref.read_text().strip()
        snap = repo / "snapshots" / rev
        if not snap.is_dir():
            continue
        out = dst / "cache" / repo.name
        rsync(snap, out / "snapshots" / rev, "-L")  # follow the links: real files
        (out / "refs").mkdir(parents=True, exist_ok=True)
        (out / "refs" / "main").write_text(rev)
        done.append(repo.name.removeprefix("models--").replace("--", "/"))
    return done


def main() -> None:
    platform, *paths = sys.argv[1:]
    models, dst = Path(paths[0]), Path(paths[-1])
    if platform == "mac":
        repos = export_cache(models / "cache", dst, NOT_USED + ("models--Systran--",))
    else:
        win = Path(paths[1])
        repos = export_cache(win / "cache", dst, ())
        if (win / "llama.cpp").is_dir():
            rsync(win / "llama.cpp", dst / "llama.cpp", "--exclude", "*-macos-*")
    for v in VOICES:
        if (models / v).is_dir():
            rsync(models / v, dst / v)
    (dst / "MODELS.txt").write_text(
        f"AI models for ChurchTranslate Pro ({platform}). The installer copies this folder into the app's\n"
        "models folder. Do not rename it or move it away from the installer.\n\n"
        + "\n".join(repos + [f"{v}/" for v in VOICES]) + "\n"
    )
    print(f"{dst}: {len(repos)} models + voices")


if __name__ == "__main__":
    main()

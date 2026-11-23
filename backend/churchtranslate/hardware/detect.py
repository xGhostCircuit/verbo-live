"""Hardware detection and performance-profile recommendation.

Recommendations here are a starting point based on memory and accelerator
presence. The benchmark (`churchtranslate bench`) measures real throughput and
is the authority for whether a profile keeps up with live speech.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

from churchtranslate.contracts import GpuInfo, HardwareProfile, PerformanceProfile
from churchtranslate.paths import data_dir


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_name() -> str:
    if sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    if sys.platform == "win32":
        name = os.environ.get("PROCESSOR_IDENTIFIER")
        if name:
            return name
    return platform.processor() or platform.machine()


def nvidia_smi() -> str | None:
    """nvidia-smi is in System32 on current drivers; older Windows drivers put it under Program Files."""
    found = shutil.which("nvidia-smi")
    if found or sys.platform != "win32":
        return found
    old = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
    return str(old) if old.exists() else None


def detect_nvidia() -> list[GpuInfo]:
    smi = nvidia_smi()
    if not smi:
        return []
    out = _run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus: list[GpuInfo] = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            mem = int(parts[1]) if parts[1].isdigit() else None
            gpus.append(GpuInfo(vendor="NVIDIA", name=parts[0], memory_mb=mem, driver=parts[2], backend="cuda"))
    return gpus


def detect_metal() -> bool:
    try:
        import mlx.core as mx  # noqa: PLC0415 - optional, macOS only

        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001 - any import/runtime failure means "not available"
        return False


def recommend(
    ram_mb: int, unified: bool, gpus: list[GpuInfo], metal: bool
) -> tuple[PerformanceProfile, str, list[str]]:
    warnings: list[str] = []
    if metal and unified:
        if ram_mb >= 32_000:
            return (
                PerformanceProfile.HIGH_PERFORMANCE,
                f"Apple Silicon with {ram_mb // 1024} GB unified memory",
                warnings,
            )
        if ram_mb >= 16_000:
            return PerformanceProfile.BALANCED, f"Apple Silicon with {ram_mb // 1024} GB unified memory", warnings
        warnings.append("Under 16 GB unified memory: running ASR, translation and TTS together may be slow.")
        return PerformanceProfile.LIGHTWEIGHT, f"Apple Silicon with {ram_mb // 1024} GB unified memory", warnings
    cuda = [g for g in gpus if g.backend == "cuda"]
    if cuda:
        vram = max(g.memory_mb or 0 for g in cuda)
        if vram >= 16_000:
            return PerformanceProfile.HIGH_PERFORMANCE, f"NVIDIA GPU with {vram // 1024} GB VRAM", warnings
        if vram >= 8_000:
            return PerformanceProfile.BALANCED, f"NVIDIA GPU with {vram // 1024} GB VRAM", warnings
        warnings.append("Under 8 GB VRAM: use smaller models; translation may fall back to CPU.")
        return PerformanceProfile.LIGHTWEIGHT, f"NVIDIA GPU with {vram // 1024} GB VRAM", warnings
    warnings.append("No supported GPU acceleration detected (CUDA or Metal). Live use is unlikely to keep up.")
    return PerformanceProfile.LIGHTWEIGHT, "CPU only", warnings


def detect_hardware() -> HardwareProfile:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(data_dir())
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    cpu = _cpu_name()
    gpus = detect_nvidia()
    metal = detect_metal() if sys.platform == "darwin" else False
    accel: list[str] = []
    if metal:
        accel.append("metal")
        gpus.append(GpuInfo(vendor="Apple", name=f"{cpu} GPU", memory_mb=None, backend="metal"))
    if any(g.backend == "cuda" for g in gpus):
        accel.append("cuda")
    ram_mb = vm.total // (1024 * 1024)
    profile, basis, warnings = recommend(ram_mb, is_apple_silicon, gpus, metal)
    os_version = platform.mac_ver()[0] if sys.platform == "darwin" else platform.version()
    return HardwareProfile(
        os={"darwin": "macOS", "win32": "Windows"}.get(sys.platform, sys.platform),
        os_version=os_version,
        machine=platform.machine(),
        cpu=cpu,
        cpu_cores_physical=psutil.cpu_count(logical=False),
        cpu_cores_logical=psutil.cpu_count(logical=True),
        ram_total_mb=ram_mb,
        ram_available_mb=vm.available // (1024 * 1024),
        unified_memory=is_apple_silicon,
        disk_free_mb=disk.free // (1024 * 1024),
        apple_chip=cpu if is_apple_silicon else None,
        gpus=gpus,
        acceleration=accel,
        recommended_profile=profile,
        recommendation_basis=basis,
        warnings=warnings,
    )


def default_translation_model(hw: HardwareProfile, profile: str = "auto") -> str:
    """Best-ranked translation model that fits next to speech recognition (models/recommend.py)."""
    from churchtranslate.models.catalog import by_task, variant_for  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    entry = recommend(hw, profile).translation or by_task("translation")[-1]  # smallest if nothing fits (warned)

    v = variant_for(entry)
    assert v is not None
    return v.repo


def default_asr(hw: HardwareProfile, profile: str = "auto") -> tuple[str, str]:
    """(provider, model) of the best-ranked speech model that fits this computer."""
    from churchtranslate.models.catalog import variant_for  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    v = variant_for(recommend(hw, profile).asr)
    assert v is not None
    return v.runtime, v.repo

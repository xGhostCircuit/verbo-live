"""Ranked catalog of every local AI model ChurchTranslate offers, on both platforms.

Owner requirement: Windows and Mac both offer all options, ranked best -> least
good, so less powerful computers still have a choice. Rank reflects measured
quality first (meaning errors on real sermon passages), then speed.
Measurements are from the M2 Max benchmark (docs/architecture/BENCHMARKS.md);
Windows variants are the same models in GGUF/CTranslate2 form and are marked
unverified until benchmarked on NVIDIA hardware.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from typing import Literal

Task = Literal["asr", "translation"]


@dataclass(frozen=True)
class Variant:
    runtime: Literal["mlx", "mlx_whisper", "llama_cpp", "faster_whisper"]
    repo: str
    file: str | None = None  # single-file formats (GGUF)
    size_gb: float = 0.0
    verified: bool = False  # actually run and measured on this platform
    memory_gb: float | None = None  # measured memory on this platform, when it differs from the entry's (Mac) figure


@dataclass(frozen=True)
class ModelEntry:
    id: str
    task: Task
    rank: int  # 1 = best
    name: str
    summary: str
    memory_gb: float  # approx. memory needed while running
    license: str
    mac: Variant | None
    windows: Variant | None
    measured: dict = field(default_factory=dict)
    caution: str | None = None


CATALOG: list[ModelEntry] = [
    # ------------------------------------------------------------------ translation
    ModelEntry(
        "qwen3.6-35b-a3b",
        "translation",
        1,
        "Qwen3.6 35B-A3B",
        "Best tested: no meaning errors in 74 sermon sentences; Synodal-style Scripture; fastest.",
        memory_gb=21,
        license="Apache-2.0",
        mac=Variant("mlx", "mlx-community/Qwen3.6-35B-A3B-4bit", size_gb=20.4, verified=True),
        windows=Variant("llama_cpp", "ggml-org/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-Q4_K_M.gguf", 20.5),
        measured={"median_ms": 684, "p95_ms": 1635, "on": "M2 Max 64 GB"},
        caution="Guessed a store name once when speech recognition misheard it.",
    ),
    ModelEntry(
        "qwen3.8-27b",
        "translation",
        2,
        "Qwen3.8 27B",
        "Very accurate (0 automatic flags) but about 7x slower than the best model.",
        memory_gb=18,
        license="Apache-2.0",
        mac=Variant("mlx", "mlx-community/Qwen3.8-27B-4bit", size_gb=16.1, verified=True),
        windows=Variant("llama_cpp", "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf", 16.5),
        measured={"median_ms": 4530, "p95_ms": 10435, "on": "M2 Max 64 GB"},
    ),
    ModelEntry(
        "gemma-4-31b",
        "translation",
        3,
        "Gemma 4 31B",
        "Accurate; some stiff phrasing; slowest of the accurate models.",
        memory_gb=20,
        license="Apache-2.0",
        mac=Variant("mlx", "mlx-community/gemma-4-31b-it-4bit", size_gb=18.4, verified=True),
        windows=Variant("llama_cpp", "unsloth/gemma-4-31B-it-GGUF", "gemma-4-31B-it-Q4_K_M.gguf", 18.3),
        measured={"median_ms": 5317, "p95_ms": 12507, "on": "M2 Max 64 GB"},
    ),
    ModelEntry(
        "mistral-small-3.2-24b",
        "translation",
        4,
        "Mistral Small 3.2 24B",
        "Fits mid-size computers; made two faithfulness errors in testing.",
        memory_gb=15,
        license="Apache-2.0",
        mac=Variant("mlx", "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit", size_gb=13.3, verified=True),
        windows=Variant(
            "llama_cpp",
            "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
            "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            14.3,
        ),
        measured={"median_ms": 3929, "p95_ms": 9868, "on": "M2 Max 64 GB"},
        caution="Dropped a negation once and changed a Psalm number on its own.",
    ),
    ModelEntry(
        "qwen3.5-9b",
        "translation",
        5,
        "Qwen3.5 9B",
        "For smaller computers (8-16 GB). Fast, but least reliable in testing.",
        memory_gb=6.5,  # measured peak 6.1 GB + margin
        license="Apache-2.0",
        mac=Variant("mlx", "mlx-community/Qwen3.5-9B-4bit", size_gb=6.0, verified=True),
        # Windows: 5.4 GB graphics memory with the 8192-token context (RTX 3070, 2026-12-07)
        windows=Variant(
            "llama_cpp", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5.7, verified=True, memory_gb=5.4
        ),
        measured={"median_ms": 1455, "p95_ms": 4029, "on": "M2 Max 64 GB"},
        caution="One meaning error and one repetition loop in testing (loops are now detected and retried).",
    ),
    # ------------------------------------------------------------------ speech recognition
    ModelEntry(
        "whisper-large-v3-turbo",
        "asr",
        1,
        "Whisper large-v3-turbo",
        "Best accuracy; 0 omitted/duplicated passages on a 35-minute sermon.",
        memory_gb=3,
        license="MIT",
        mac=Variant("mlx_whisper", "mlx-community/whisper-large-v3-turbo", size_gb=1.6, verified=True),
        # Windows: float16 on the GPU = 2.2 GB graphics memory (RTX 3070, 2026-12-07)
        windows=Variant(
            "faster_whisper", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", size_gb=1.62, verified=True, memory_gb=2.2
        ),
        measured={"compute_per_audio": 0.83, "commit_lag_p95_s": 1.9, "on": "M2 Max 64 GB"},
    ),
    ModelEntry(
        "whisper-small",
        "asr",
        2,
        "Whisper small",
        "For slower computers; about 3x faster, less accurate on difficult audio.",
        memory_gb=1,
        license="MIT",
        mac=Variant("mlx_whisper", "mlx-community/whisper-small-mlx", size_gb=0.5, verified=True),
        windows=Variant("faster_whisper", "Systran/faster-whisper-small.en", size_gb=0.48),
        measured={"compute_per_audio": 0.26, "on": "M2 Max 64 GB (synthetic speech)"},
    ),
]


def platform_key() -> Literal["mac", "windows"]:
    return "windows" if sys.platform == "win32" else "mac"


def memory_of(entry: ModelEntry) -> float:
    """Memory the model needs on THIS platform: the measured platform figure if there is one, else the entry's."""
    v = variant_for(entry)
    return v.memory_gb if v and v.memory_gb is not None else entry.memory_gb


def variant_for(entry: ModelEntry) -> Variant | None:
    return entry.mac if platform_key() == "mac" else entry.windows


def by_task(task: Task) -> list[ModelEntry]:
    return sorted((e for e in CATALOG if e.task == task), key=lambda e: e.rank)


def find_by_repo(repo: str) -> ModelEntry | None:
    return next((e for e in CATALOG if repo in {v.repo for v in (e.mac, e.windows) if v}), None)


def is_installed(v: Variant) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

        probe = v.file or ("model.bin" if v.runtime == "faster_whisper" else "config.json")
        if v.runtime in ("faster_whisper", "llama_cpp"):
            from churchtranslate.models.manager import local_snapshot  # noqa: PLC0415

            return local_snapshot(v.repo, probe) is not None
        return isinstance(try_to_load_from_cache(v.repo, probe), str)
    except Exception:  # noqa: BLE001
        return False


def describe(task: Task, memory_budget_gb: float, recommended_repo: str | None) -> list[dict]:
    out = []
    for e in by_task(task):
        v = variant_for(e)
        d = asdict(e) | {
            "variant": asdict(v) if v else None,
            "available_on_this_platform": v is not None,
            "installed": bool(v and is_installed(v)),
            "fits_this_computer": memory_of(e) <= memory_budget_gb,
            "recommended": bool(v and v.repo == recommended_repo),
        }
        out.append(d)
    return out

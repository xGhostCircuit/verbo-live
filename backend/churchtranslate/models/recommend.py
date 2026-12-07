"""Automatic model recommendation from this computer's actual resources.

Picks the best-ranked speech-recognition model and the best-ranked translation
model that fit TOGETHER in the memory available for AI, and explains why.
The operator can override either choice in Settings (value != "auto").
"""

from __future__ import annotations

from dataclasses import dataclass, field

from churchtranslate.contracts import HardwareProfile
from churchtranslate.models.catalog import ModelEntry, by_task, memory_of, variant_for

HEADROOM_GB = 1.0  # buffers, the app itself, browser
# Performance profile override (Settings → Hardware): plan models as if the AI budget were at most this much
# (= the budget of a 16 GB / 32 GB Apple Silicon Mac). "high_performance" and "auto" use this computer's real budget.
PROFILE_BUDGET_GB = {"lightweight": 11.2, "balanced": 22.4}
PROFILE_NAMES = {"lightweight": "Lightweight", "balanced": "Balanced", "high_performance": "High Performance"}


@dataclass
class Recommendation:
    memory_budget_gb: float
    budget_basis: str
    asr: ModelEntry
    translation: ModelEntry | None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        def brief(e: ModelEntry | None) -> dict | None:
            if e is None:
                return None
            v = variant_for(e)
            return {"id": e.id, "name": e.name, "rank": e.rank, "repo": v.repo if v else None,
                    "runtime": v.runtime if v else None, "memory_gb": memory_of(e)}  # fmt: skip

        return {"memory_budget_gb": self.memory_budget_gb, "budget_basis": self.budget_basis,
                "asr": brief(self.asr), "translation": brief(self.translation),
                "reasons": self.reasons, "warnings": self.warnings}  # fmt: skip


def memory_budget(hw: HardwareProfile) -> tuple[float, str]:
    cuda = [g for g in hw.gpus if g.backend == "cuda" and g.memory_mb]
    if hw.unified_memory:
        gb = hw.ram_total_mb * 0.7 / 1024
        return gb, f"70% of {hw.ram_total_mb / 1024:.0f} GB unified memory (the rest stays free for macOS)"
    if cuda:
        # the whole card: HEADROOM_GB below already keeps 1 GB free for Windows and other programs (2026-12-07,
        # RTX 3070 8 GB: other programs used 0.75-1.1 GB)
        vram = max(g.memory_mb or 0 for g in cuda) / 1024
        return vram, f"{vram:.0f} GB graphics memory on {cuda[0].name}"
    gb = hw.ram_total_mb * 0.5 / 1024
    return gb, f"50% of {hw.ram_total_mb / 1024:.0f} GB system memory (no GPU acceleration)"


def recommend(hw: HardwareProfile, profile: str = "auto") -> Recommendation:
    budget, basis = memory_budget(hw)
    detected = str(hw.recommended_profile)
    order = list(PROFILE_NAMES)
    pre_warnings: list[str] = []
    if profile != "auto":
        cap = PROFILE_BUDGET_GB.get(profile)
        if cap is not None and cap < budget:
            budget, basis = cap, f"{PROFILE_NAMES[profile]} profile chosen in Settings: at most {cap:g} GB ({basis})"
        else:
            basis = f"{PROFILE_NAMES[profile]} profile chosen in Settings ({basis})"
        if order.index(profile) > order.index(detected):
            pre_warnings.append(f"This computer was detected as {PROFILE_NAMES[detected]}; "
                                f"{PROFILE_NAMES[profile]} may not keep up with live speech.")  # fmt: skip
    asr_models = [e for e in by_task("asr") if variant_for(e)]
    tr_models = [e for e in by_task("translation") if variant_for(e)]
    no_gpu = not hw.acceleration
    reasons: list[str] = []
    warnings: list[str] = pre_warnings

    # Speech recognition: best that fits; without a GPU only the small model can keep up.
    asr_choices = asr_models[-1:] if no_gpu else asr_models
    asr = next((e for e in asr_choices if memory_of(e) + HEADROOM_GB <= budget), asr_models[-1])
    reasons.append(f"Speech recognition: {asr.name} (rank {asr.rank}) — best that fits in {budget:.0f} GB.")
    if no_gpu:
        warnings.append(
            "No GPU acceleration: live use is unlikely to keep up. A Mac with Apple Silicon or an NVIDIA GPU is needed."
        )

    left = budget - memory_of(asr) - HEADROOM_GB
    translation = next((e for e in tr_models if memory_of(e) <= left), None)
    if translation is not None:
        skipped = [e.name for e in tr_models if e.rank < translation.rank]
        why = f" (higher-ranked {', '.join(skipped)} need more memory)" if skipped else ""
        reasons.append(
            f"Translation: {translation.name} (rank {translation.rank}) — fits in the {left:.0f} GB left{why}."
        )
        median = translation.measured.get("median_ms")
        if median and median > 3000:
            warnings.append(
                f"{translation.name} is accurate but slow (~{median / 1000:.1f} s per thought when tested, more "
                "while speech recognition shares the computer). Listeners will hear Russian later."
            )
        if translation.caution and translation.rank >= 4:
            warnings.append(f"{translation.name} was less reliable in testing: {translation.caution}")
    else:
        warnings.append(f"Only {left:.0f} GB left after speech recognition: no translation model fits. "
                        "Translation would be very slow or fail; more memory is needed.")  # fmt: skip
    if hw.os == "Windows" and not all(
        v and v.verified for v in (variant_for(asr), translation and variant_for(translation))
    ):
        warnings.append(
            "Only Whisper large-v3-turbo and Qwen3.5 9B are measured on Windows (RTX 3070 8 GB); "
            "the models chosen here are not yet measured on Windows."
        )
    return Recommendation(round(budget, 1), basis, asr, translation, reasons, warnings)

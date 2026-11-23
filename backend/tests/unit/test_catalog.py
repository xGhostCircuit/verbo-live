from churchtranslate.models.catalog import CATALOG, by_task, describe


def test_every_model_has_both_platforms_and_unique_ranks():
    for task in ("asr", "translation"):
        entries = by_task(task)
        assert [e.rank for e in entries] == list(range(1, len(entries) + 1))
        for e in entries:
            assert e.mac and e.windows, f"{e.name} must be offered on Mac and Windows"
            assert e.license in {"Apache-2.0", "MIT"}


def test_only_measured_windows_variants_would_be_marked_verified():
    assert all(not e.windows.verified for e in CATALOG if e.windows)  # nothing run on Windows yet


def test_describe_marks_fit_and_recommended():
    d = describe("translation", memory_budget_gb=10, recommended_repo="mlx-community/Qwen3.5-9B-4bit")
    assert d[0]["name"].startswith("Qwen3.6") and not d[0]["fits_this_computer"]
    small = next(x for x in d if x["id"] == "qwen3.5-9b")
    assert small["fits_this_computer"] and small["recommended"]


def hw(os="macOS", ram_gb=64, unified=True, vram_gb=None, accel=("metal",)):
    from churchtranslate.contracts import GpuInfo, HardwareProfile, PerformanceProfile  # noqa: PLC0415

    gpus = [GpuInfo(vendor="NVIDIA", name="RTX test", memory_mb=vram_gb * 1024, backend="cuda")] if vram_gb else []
    return HardwareProfile(os=os, os_version="x", machine="x", cpu="x", cpu_cores_physical=8, cpu_cores_logical=8,
                           ram_total_mb=ram_gb * 1024, ram_available_mb=ram_gb * 512, unified_memory=unified,
                           disk_free_mb=10**6, gpus=gpus, acceleration=list(accel),
                           recommended_profile=PerformanceProfile.BALANCED, recommendation_basis="test")  # fmt: skip


def test_recommendation_picks_best_models_that_fit_together():
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    cases = {
        "mac64": (hw(ram_gb=64), "whisper-large-v3-turbo", "qwen3.6-35b-a3b"),
        "mac32": (hw(ram_gb=32), "whisper-large-v3-turbo", "qwen3.8-27b"),  # faithfulness over speed
        "mac16": (hw(ram_gb=16), "whisper-large-v3-turbo", "qwen3.5-9b"),
        "win24": (hw("Windows", 32, False, 24, ("cuda",)), "whisper-large-v3-turbo", "mistral-small-3.2-24b"),
        "win12": (hw("Windows", 32, False, 12, ("cuda",)), "whisper-large-v3-turbo", "qwen3.5-9b"),
    }
    for name, (h, asr, tr) in cases.items():
        r = recommend(h)
        assert (r.asr.id, r.translation.id if r.translation else None) == (asr, tr), name
        assert r.asr.memory_gb + (r.translation.memory_gb if r.translation else 0) + 1 <= r.memory_budget_gb, name
        assert r.reasons


def test_small_or_gpu_less_computers_get_honest_warnings():
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    r8 = recommend(hw(ram_gb=8))
    assert r8.translation is None and any("no translation model fits" in w for w in r8.warnings)
    cpu = recommend(hw("Windows", 16, False, None, ()))
    assert cpu.asr.id == "whisper-small" and any("No GPU" in w for w in cpu.warnings)
    assert any("accurate but slow" in w for w in recommend(hw(ram_gb=32)).warnings)
    assert any("not yet tested on NVIDIA" in w for w in recommend(hw("Windows", 32, False, 24, ("cuda",))).warnings)


def test_defaults_used_by_sessions_follow_the_recommendation():
    from churchtranslate.hardware.detect import default_asr, default_translation_model  # noqa: PLC0415

    assert default_translation_model(hw(ram_gb=64)) == "mlx-community/Qwen3.6-35B-A3B-4bit"
    assert default_asr(hw(ram_gb=64)) == ("mlx_whisper", "mlx-community/whisper-large-v3-turbo")


def test_performance_profile_override_caps_what_auto_picks():
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    big = hw(ram_gb=64)  # detected Balanced in this helper; real budget 44.8 GB
    assert recommend(big).translation.id == "qwen3.6-35b-a3b"
    light = recommend(big, "lightweight")
    assert light.memory_budget_gb == 11.2 and light.translation.id == "qwen3.5-9b"
    assert "Lightweight profile chosen in Settings" in light.budget_basis
    assert recommend(big, "balanced").translation.id == recommend(hw(ram_gb=32)).translation.id
    high = recommend(big, "high_performance")
    assert high.memory_budget_gb == recommend(big).memory_budget_gb  # never more than the computer really has
    assert any("may not keep up" in w for w in high.warnings)
    assert not any("may not keep up" in w for w in light.warnings)

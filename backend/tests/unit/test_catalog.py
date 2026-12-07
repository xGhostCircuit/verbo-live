import sys

from churchtranslate.models.catalog import CATALOG, by_task, describe, memory_of, variant_for


def repo_of(model_id: str) -> str:
    """This platform's repo of a catalog entry (MLX on the Mac, GGUF/CTranslate2 on Windows)."""
    v = variant_for(next(e for e in CATALOG if e.id == model_id))
    assert v is not None
    return v.repo


def test_every_model_has_both_platforms_and_unique_ranks():
    for task in ("asr", "translation"):
        entries = by_task(task)
        assert [e.rank for e in entries] == list(range(1, len(entries) + 1))
        for e in entries:
            assert e.mac and e.windows, f"{e.name} must be offered on Mac and Windows"
            assert e.license in {"Apache-2.0", "MIT"}


def test_only_measured_windows_variants_would_be_marked_verified():
    # measured on an RTX 3070 8 GB on 2026-12-07; the others are not yet run on Windows
    assert {e.id for e in CATALOG if e.windows and e.windows.verified} == {"whisper-large-v3-turbo", "qwen3.5-9b"}


def test_windows_cards_use_the_measured_windows_memory(monkeypatch):
    """Measured on an RTX 3070 (2026-12-07): Whisper float16 2.2 GB, Qwen3.5 9B 5.4 GB. 8 GB is honestly too small
    for both on the card; 10 GB and up fit them."""
    import churchtranslate.models.catalog as cat  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    monkeypatch.setattr(cat, "platform_key", lambda: "windows")
    r8 = recommend(hw(os="Windows", ram_gb=16, unified=False, vram_gb=8, accel=("cuda",)))
    assert r8.asr.id == "whisper-large-v3-turbo" and r8.translation is None
    assert any("no translation model fits" in w for w in r8.warnings)
    r10 = recommend(hw(os="Windows", ram_gb=16, unified=False, vram_gb=10, accel=("cuda",)))
    assert r10.translation is not None and r10.translation.id == "qwen3.5-9b"
    assert not any("not yet measured" in w for w in r10.warnings)


def test_install_downloads_a_translator_even_when_none_fits(monkeypatch):
    """The app then runs the smallest translator (slowly, warned); the installer must not leave it missing."""
    import churchtranslate.models.catalog as cat  # noqa: PLC0415
    from churchtranslate import doctor  # noqa: PLC0415

    monkeypatch.setattr(cat, "platform_key", lambda: "windows")
    ids = {it.id for it in doctor.needed_items(hw(os="Windows", ram_gb=16, unified=False, vram_gb=8, accel=("cuda",)))}
    assert "translation:qwen3.5-9b" in ids and "engine:llama.cpp" in ids


def test_mac_memory_figures_are_unchanged():
    from churchtranslate.models.catalog import memory_of  # noqa: PLC0415

    if sys.platform == "darwin":
        assert {e.id: memory_of(e) for e in CATALOG} == {e.id: e.memory_gb for e in CATALOG}


def test_describe_marks_fit_and_recommended():
    d = describe("translation", memory_budget_gb=10, recommended_repo=repo_of("qwen3.5-9b"))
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


def test_recommendation_picks_best_models_that_fit_together(monkeypatch):
    import churchtranslate.models.catalog as cat  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    monkeypatch.setattr(cat, "platform_key", lambda: "mac")  # catalog figures; Windows-measured ones: test below

    cases = {
        "mac64": (hw(ram_gb=64), "whisper-large-v3-turbo", "qwen3.6-35b-a3b"),
        "mac32": (hw(ram_gb=32), "whisper-large-v3-turbo", "qwen3.8-27b"),  # faithfulness over speed
        "mac16": (hw(ram_gb=16), "whisper-large-v3-turbo", "qwen3.5-9b"),
        # NVIDIA: the whole card is the budget (1 GB headroom kept below), 2026-12-07
        "win24": (hw("Windows", 32, False, 24, ("cuda",)), "whisper-large-v3-turbo", "qwen3.8-27b"),
        "win12": (hw("Windows", 32, False, 12, ("cuda",)), "whisper-large-v3-turbo", "qwen3.5-9b"),
    }
    for name, (h, asr, tr) in cases.items():
        r = recommend(h)
        assert (r.asr.id, r.translation.id if r.translation else None) == (asr, tr), name
        assert memory_of(r.asr) + (memory_of(r.translation) if r.translation else 0) + 1 <= r.memory_budget_gb, name
        assert r.reasons


def test_small_or_gpu_less_computers_get_honest_warnings(monkeypatch):
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415

    r8 = recommend(hw(ram_gb=8))
    assert r8.translation is None and any("no translation model fits" in w for w in r8.warnings)
    cpu = recommend(hw("Windows", 16, False, None, ()))
    assert cpu.asr.id == "whisper-small" and any("No GPU" in w for w in cpu.warnings)
    assert any("accurate but slow" in w for w in recommend(hw(ram_gb=32)).warnings)
    import churchtranslate.models.catalog as cat  # noqa: PLC0415

    monkeypatch.setattr(cat, "platform_key", lambda: "windows")  # the Windows variants, as on a Windows PC
    assert any("not yet measured on Windows" in w for w in recommend(hw("Windows", 32, False, 24, ("cuda",))).warnings)


def test_defaults_used_by_sessions_follow_the_recommendation():
    from churchtranslate.hardware.detect import default_asr, default_translation_model  # noqa: PLC0415

    assert default_translation_model(hw(ram_gb=64)) == repo_of("qwen3.6-35b-a3b")
    runtime = "faster_whisper" if sys.platform == "win32" else "mlx_whisper"
    assert default_asr(hw(ram_gb=64)) == (runtime, repo_of("whisper-large-v3-turbo"))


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

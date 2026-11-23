from pathlib import Path

from churchtranslate.models.location import PROJECT_ROOT, use_project_model_cache


def test_uses_project_cache_when_present(tmp_path: Path) -> None:
    (tmp_path / "models" / "cache").mkdir(parents=True)
    env: dict[str, str] = {}
    assert use_project_model_cache(tmp_path, env) == tmp_path / "models" / "cache"
    assert env["HF_HUB_CACHE"] == str(tmp_path / "models" / "cache")


def test_no_folder_keeps_default(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    assert use_project_model_cache(tmp_path, env) is None
    assert env == {}


def test_explicit_choice_wins(tmp_path: Path) -> None:
    (tmp_path / "models" / "cache").mkdir(parents=True)
    for key in ("HF_HOME", "HF_HUB_CACHE"):
        env = {key: "/elsewhere"}
        assert use_project_model_cache(tmp_path, env) is None
        assert env == {key: "/elsewhere"}


def test_project_root_is_repo_root() -> None:
    assert (PROJECT_ROOT / "backend" / "churchtranslate").is_dir()

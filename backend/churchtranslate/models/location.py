"""Where downloaded AI models live.

Default is the Hugging Face cache in the user's home folder. If the project has a
`models/cache/` folder (e.g. the project sits on an external drive with the models
next to it), that folder is used instead, so the terminal and the .app both find them.
An explicit HF_HOME / HF_HUB_CACHE always wins. Must run before huggingface_hub is imported.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def use_project_model_cache(root: Path = PROJECT_ROOT, env: MutableMapping[str, str] = os.environ) -> Path | None:
    """Point HF_HUB_CACHE at <root>/models/cache if it exists and nothing else was chosen."""
    if "HF_HUB_CACHE" in env or "HF_HOME" in env:
        return None
    cache = root / "models" / "cache"
    if not cache.is_dir():
        if not env.get("CT_RESOURCES"):
            return None
        # installed copy (step 18): models live in the app's data folder (the Full installer copies them there)
        from churchtranslate.paths import data_dir  # noqa: PLC0415

        cache = data_dir() / "models" / "cache"
        cache.mkdir(parents=True, exist_ok=True)
    env["HF_HUB_CACHE"] = str(cache)
    return cache

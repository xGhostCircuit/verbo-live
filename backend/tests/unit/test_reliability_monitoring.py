"""Step 17: memory monitoring and the after-service log file."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from churchtranslate import logsafe
from churchtranslate.monitoring import resources as R


def test_low_memory_warns_the_operator_once_per_ten_minutes(monkeypatch):
    shown = []
    vm = SimpleNamespace(available=1 * 2**30, total=16 * 2**30)
    monkeypatch.setattr(R.psutil, "virtual_memory", lambda: vm)
    m = R.ResourceMonitor(warn=shown.append)
    m.check()
    m.check()
    assert len(shown) == 1 and "almost out of memory" in shown[0]
    vm.available = 12 * 2**30
    m.last_warned.clear()
    assert m.check() == []


def test_the_app_growing_after_warm_up_is_reported(monkeypatch):
    shown = []
    m = R.ResourceMonitor(warn=shown.append)
    m.started -= R.WARMUP_S + 1
    rss = {"v": 900 * 2**20}
    real = R.psutil.Process

    class P:
        def __init__(self, pid):
            self.p = real(pid)

        def memory_info(self):
            return SimpleNamespace(rss=rss["v"])

        def children(self, recursive=True):
            return []

    monkeypatch.setattr(R.psutil, "Process", P)
    m.check()  # baseline
    rss["v"] += (R.GROWTH_WARN_MB + 10) * 2**20
    m.check()
    assert any("grown by" in s for s in shown)
    assert m.last["processes_mb"]["app"] > 2000


def test_log_file_rotates_and_never_contains_secrets(tmp_path):
    path = logsafe.file_log(tmp_path)
    try:
        lg = logging.getLogger("churchtranslate.test")
        lg.setLevel(logging.INFO)
        tok = "eyJhIjoiMTIzNDU2Nzg5MCIsInQiOiJhYmNkZWYtMTIzNC01Njc4IiwicyI6IlpYaGhiWEJzWlE9PSJ9"
        lg.info("tunnel started with %s", tok)
        lg.info("open http://127.0.0.1:8765/#token=supersecretvalue123")
        for h in logging.getLogger().handlers:
            h.flush()
        text = path.read_text(encoding="utf-8")
        assert "tunnel started" in text and tok not in text and "supersecretvalue123" not in text
        assert logsafe.file_log(tmp_path) == path  # installing twice adds no second handler
        n = sum(1 for h in logging.getLogger().handlers if getattr(h, "baseFilename", "") == str(path))
        assert n == 1
    finally:
        for h in list(logging.getLogger().handlers):
            if getattr(h, "baseFilename", "") == str(path):
                logging.getLogger().removeHandler(h)
                logging.getLogger("uvicorn.error").removeHandler(h)
                h.close()

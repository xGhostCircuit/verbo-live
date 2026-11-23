"""Audio input. On Windows, ASIO drivers (pro mixers and interfaces) are enabled here, before sounddevice loads."""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping


def enable_asio(platform: str = sys.platform, env: MutableMapping[str, str] = os.environ) -> bool:
    """Ask sounddevice to load its PortAudio build with ASIO (shipped in the sounddevice wheel, Windows only).

    Step 15 (A2): mixers such as Behringer X32/XR18 or Allen & Heath expose all their channels through ASIO.
    `CT_ASIO=0` turns it off (e.g. a broken ASIO driver). The device watcher process never loads ASIO: an ASIO
    driver serves one program at a time and the watcher must not take it from the app."""
    if platform != "win32" or env.get("CT_ASIO") == "0" or env.get("CT_AUDIO_WATCHER") == "1":
        return False
    env.setdefault("SD_ENABLE_ASIO", "1")
    return True


ASIO_ENABLED = enable_asio()
ASIO_HOST = "ASIO"

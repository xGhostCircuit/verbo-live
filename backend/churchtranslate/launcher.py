"""`churchtranslate app`: opens ChurchTranslate as its own window (Windows installed copy, step 18).

On the Mac the desktop app (Tauri) does this. On Windows the installed copy starts with this command: it runs the
engine in this process, opens the operator console in an app window of Microsoft Edge (part of Windows 10/11: its
own window and taskbar icon, no address bar or tabs), and when that window is closed it stops the engine cleanly so
a running session is saved as ended. If the engine is already running it only opens the window.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

PORT = 8765


def healthy(port: int = PORT) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
            return r.status == 200
    except OSError:
        return False


def find_app_browser() -> str | None:
    """Microsoft Edge (every Windows 10/11 PC), else Google Chrome: both can show a page as an app window."""
    roots = [os.environ.get(k) for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
    names = [r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"]
    if sys.platform == "darwin":
        mac = ["/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]  # fmt: skip
        return next((p for p in mac if Path(p).is_file()), None)
    for name in names:
        for root in roots:
            if root and (Path(root) / name).is_file():
                return str(Path(root) / name)
    return None


def window_command(browser: str, url: str, profile: Path) -> list[str]:
    # A separate profile: the window is its own program (closing it ends this command), and the church's normal
    # browser, history and sign-ins are never touched.
    return [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
            "--window-size=1440,900", "--disable-features=Translate"]  # fmt: skip


def show_error(message: str) -> None:
    try:
        import tkinter  # noqa: PLC0415
        from tkinter import messagebox  # noqa: PLC0415

        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("ChurchTranslate Pro", message)
        root.destroy()
    except Exception:  # noqa: BLE001 - no display library: the message goes to the log
        sys.stderr.write(message + "\n")


def run(port: int = PORT) -> int:
    import uvicorn  # noqa: PLC0415

    from churchtranslate import logsafe  # noqa: PLC0415
    from churchtranslate.api.app import create_app, operator_token  # noqa: PLC0415
    from churchtranslate.paths import data_dir  # noqa: PLC0415

    token = operator_token()
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    if not healthy(port):
        app = create_app(token)
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))
        server = srv
        logsafe.install()
        logsafe.file_log(data_dir() / "logs")
        thread = threading.Thread(target=srv.run, name="engine", daemon=True)
        thread.start()
        t0 = time.monotonic()
        while not healthy(port):
            if not thread.is_alive() or time.monotonic() - t0 > 180:
                show_error(f"The speech engine did not start. Details: {data_dir() / 'logs'}")
                return 1
            time.sleep(0.25)
    url = f"http://127.0.0.1:{port}/#token={token}"
    browser = find_app_browser()
    if browser is None:  # no Edge or Chrome: an ordinary browser tab still works
        webbrowser.open(url)
        if thread:
            thread.join()
        return 0
    from churchtranslate import update  # noqa: PLC0415

    window = subprocess.Popen(window_command(browser, url, data_dir() / "window"))
    update.on_restart(lambda: setattr(server, "should_exit", True) if server else None)
    while window.poll() is None and not update.RESTART.is_set():
        time.sleep(0.5)
    if update.RESTART.is_set():  # "Restart now" after an update (owner 2026-11-20)
        window.terminate()
    if server and thread:
        server.should_exit = True  # clean shutdown: the session is saved as ended
        thread.join(timeout=20)
    if update.RESTART.is_set():
        start_again()
    return 0


def start_again() -> None:
    """Windows: start the app once more (a new process picks the updated version), then this one ends."""
    pyw = os.environ.get("CT_RESOURCES")
    script = Path(pyw) / "ChurchTranslate Pro.pyw" if pyw else None
    if script is None or not script.is_file():
        return
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, str(script)], creationflags=flags, close_fds=True)

//! ChurchTranslate Pro desktop shell.
//!
//! Owns the lifecycle of the local Python engine:
//!   1. reuse an engine already listening on 127.0.0.1:8765, or start one;
//!   2. wait until /api/health answers;
//!   3. read the per-install operator token and open the console in this window;
//!   4. stop the engine we started when the app quits.
//! No Tauri IPC is exposed to the page; the console talks to the engine over
//! localhost HTTP/WebSocket exactly as in a browser.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, Url};

const PORT: u16 = 8765;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
/// The engine exits with this code for "Restart now" after an update (churchtranslate/update): start it again.
const RESTART_EXIT_CODE: i32 = 75;

struct Engine(Mutex<Option<Child>>);

fn app_data_dir() -> PathBuf {
    let base = dirs::data_dir().expect("no user data directory");
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        base.join("ChurchTranslate Pro")
    } else {
        base.join("churchtranslate-pro")
    }
}

/// Installed copy (step 18): the app carries its own Python runtime, backend and screens in its Resources folder
/// (Contents/Resources on the Mac, next to the .exe on Windows). None for a development build.
fn bundled_resources() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let res = if cfg!(target_os = "macos") { dir.join("../Resources") } else { dir.to_path_buf() };
    res.join("runtime").is_dir().then_some(res)
}

/// Backend location: CT_BACKEND_DIR, else the installed copy's, else the repository's backend/ (development builds).
fn backend_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CT_BACKEND_DIR") {
        return PathBuf::from(p);
    }
    if let Some(res) = bundled_resources() {
        return res.join("backend");
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../backend")
}

fn python_path(backend: &PathBuf) -> PathBuf {
    if let Some(res) = bundled_resources() {
        let rt = res.join("runtime");
        return if cfg!(windows) { rt.join("python.exe") } else { rt.join("bin").join("python3") };
    }
    if cfg!(windows) {
        backend.join(".venv").join("Scripts").join("python.exe")
    } else {
        backend.join(".venv").join("bin").join("python")
    }
}

fn engine_healthy() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(400)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    if s.write_all(b"GET /api/health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200")
}

fn start_engine() -> Result<Child, String> {
    let backend = backend_dir();
    let python = python_path(&backend);
    if !python.exists() {
        return Err(format!(
            "The speech engine is not installed at {}. Reinstall ChurchTranslate Pro (or, in the project folder, run scripts/macos/setup.sh).",
            backend.display()
        ));
    }
    let logs = app_data_dir().join("logs");
    fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join("engine.log"))
        .map_err(|e| e.to_string())?;
    let log_err = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&python);
    if let Some(res) = bundled_resources() {
        // the installed copy's parts (churchtranslate/install.py); never writes into the signed app
        cmd.env("CT_RESOURCES", &res).env("PYTHONDONTWRITEBYTECODE", "1").env("PYTHONNOUSERSITE", "1");
    }
    let port = PORT.to_string();
    // installed copy: ct_boot.py picks the installed code or a verified update (owner 2026-11-20)
    let boot = backend.join("ct_boot.py");
    let entry: Vec<&str> = if bundled_resources().is_some() && boot.is_file() {
        vec!["ct_boot.py", "serve"]
    } else {
        vec!["-m", "churchtranslate", "serve"]
    };
    cmd.args(entry)
        .args(["--no-browser", "--port", port.as_str()])
        .current_dir(&backend)
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err)
        .spawn()
        .map_err(|e| format!("Could not start the speech engine: {e}"))
}

/// Ask the engine to shut down cleanly (so the live session is saved as "ended"),
/// then force it after a grace period.
fn stop_engine(mut child: Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill").args(["-TERM", &child.id().to_string()]).status();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(8) {
            if child.try_wait().ok().flatten().is_some() {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn show_error(window: &tauri::WebviewWindow, msg: &str) {
    let js = format!(
        "document.querySelector('h1').textContent='ChurchTranslate could not start';\
         document.querySelector('p').textContent={msg:?};\
         document.querySelector('.spin').remove();"
    );
    let _ = window.eval(&js);
}

/// After "Restart now" (update installed) the engine exits with RESTART_EXIT_CODE: start it again (ct_boot.py then
/// runs the new version) and reload the window. Any other exit is left alone, as before.
fn restart_watch(handle: &tauri::AppHandle, window: &tauri::WebviewWindow, url: Url) {
    loop {
        thread::sleep(Duration::from_millis(500));
        let code = {
            let state = handle.state::<Engine>();
            let mut guard = state.0.lock().unwrap();
            match guard.as_mut().map(|c| c.try_wait()) {
                Some(Ok(Some(status))) => {
                    guard.take();
                    status.code()
                }
                Some(Ok(None)) => continue,
                _ => return, // not started by us, or already gone: nothing to watch
            }
        };
        if code != Some(RESTART_EXIT_CODE) {
            return;
        }
        match start_engine() {
            Ok(child) => *handle.state::<Engine>().0.lock().unwrap() = Some(child),
            Err(e) => return show_error(window, &e),
        }
        let t0 = Instant::now();
        while !engine_healthy() {
            if t0.elapsed() > STARTUP_TIMEOUT {
                let log = app_data_dir().join("logs").join("engine.log");
                return show_error(window, &format!("The speech engine did not start. Details: {}", log.display()));
            }
            thread::sleep(Duration::from_millis(250));
        }
        let _ = window.navigate(url.clone());
    }
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Engine(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            thread::spawn(move || {
                let window = handle.get_webview_window("main").expect("main window");
                if !engine_healthy() {
                    match start_engine() {
                        Ok(child) => *handle.state::<Engine>().0.lock().unwrap() = Some(child),
                        Err(e) => return show_error(&window, &e),
                    }
                }
                let t0 = Instant::now();
                while !engine_healthy() {
                    let exited = handle
                        .state::<Engine>()
                        .0
                        .lock()
                        .unwrap()
                        .as_mut()
                        .is_some_and(|c| c.try_wait().ok().flatten().is_some());
                    if exited || t0.elapsed() > STARTUP_TIMEOUT {
                        let log = app_data_dir().join("logs").join("engine.log");
                        return show_error(
                            &window,
                            &format!("The speech engine did not start. Details: {}", log.display()),
                        );
                    }
                    thread::sleep(Duration::from_millis(250));
                }
                let token = match fs::read_to_string(app_data_dir().join("operator.token")) {
                    Ok(t) => t.trim().to_string(),
                    Err(e) => return show_error(&window, &format!("Operator token missing: {e}")),
                };
                let url = Url::parse(&format!("http://127.0.0.1:{PORT}/#token={token}")).expect("valid url");
                let _ = window.navigate(url.clone());
                restart_watch(&handle, &window, url);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building ChurchTranslate");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(child) = handle.state::<Engine>().0.lock().unwrap().take() {
                stop_engine(child);
            }
        }
    });
}

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs::{self, OpenOptions},
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU16, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use uuid::Uuid;
use webview2_com::{Microsoft::Web::WebView2::Win32::*, ProcessFailedEventHandler};
use windows_sys::Win32::{
    Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE},
    System::Threading::CreateMutexW,
    UI::WindowsAndMessaging::*,
};

const PREFERRED_PORT: u16 = 8766;

fn saved_port(directory: &Path) -> u16 {
    fs::read_to_string(directory.join("desktop.port"))
        .ok()
        .and_then(|text| text.trim().parse::<u16>().ok())
        .filter(|port| *port > 0)
        .unwrap_or(PREFERRED_PORT)
}

const LIMIT_WINDOW: Duration = Duration::from_secs(120);

struct Station {
    directory: PathBuf,
    executable: PathBuf,
    port: AtomicU16,
    secret: String,
    process_fault: AtomicBool,
    closing: AtomicBool,
    log_lock: Mutex<()>,
    window_label: Mutex<String>,
}
type Shared = Arc<Station>;

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}
fn message(text: &str, flags: u32) -> i32 {
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            wide(text).as_ptr(),
            wide("ReefVision Edge 1.1").as_ptr(),
            flags | MB_SETFOREGROUND,
        )
    }
}

impl Station {
    fn window(&self, app: &AppHandle) -> Option<tauri::WebviewWindow> {
        let label = self
            .window_label
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        app.get_webview_window(&label)
    }
    fn log(&self, event: &'static str) {
        let Ok(_guard) = self.log_lock.lock() else {
            return;
        };
        let folder = self.directory.join("diagnostics");
        let _ = fs::create_dir_all(&folder);
        let file = folder.join("desktop.jsonl");
        if fs::metadata(&file).is_ok_and(|m| m.len() >= 256 * 1024) {
            let previous = folder.join("desktop.previous.jsonl");
            let _ = fs::remove_file(&previous);
            let _ = fs::rename(&file, previous);
        }
        if let Ok(mut f) = OpenOptions::new().append(true).create(true).open(file) {
            let when = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let _ = writeln!(f, "{{\"utc_epoch\":{when},\"event\":\"{event}\"}}");
        }
    }
    fn port(&self) -> u16 {
        self.port.load(Ordering::Acquire)
    }
    fn refresh_port(&self) {
        self.port
            .store(saved_port(&self.directory), Ordering::Release);
    }
    fn verified_version(&self, port: u16) -> Option<String> {
        let challenge = Uuid::new_v4().simple().to_string();
        let proof: String = Sha256::digest(format!("{}:{}", challenge, self.secret))
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let reply = http(
            port,
            "GET",
            &format!("/api/recovery/identity/{challenge}"),
            None,
        )?;
        (reply["proof"].as_str() == Some(proof.as_str()))
            .then(|| reply["version"].as_str().unwrap_or("previous").to_owned())
    }
    fn identity(&self) -> bool {
        self.verified_version(self.port()).as_deref() == Some(env!("CARGO_PKG_VERSION"))
    }
    fn launch(&self) -> Result<(), String> {
        self.refresh_port();
        let current = self.port();
        let mut ports = vec![current];
        if current != PREFERRED_PORT {
            ports.push(PREFERRED_PORT);
        }
        for port in ports {
            if let Some(version) = self.verified_version(port) {
                if version != env!("CARGO_PKG_VERSION") {
                    self.log("previous-service-active");
                    return Err("An earlier Edge service is running. Stop it in its own monitoring interface before reopening this version.".into());
                }
                self.port.store(port, Ordering::Release);
                self.log("service-reattached");
                return Ok(());
            }
        }
        let cwd = self
            .executable
            .parent()
            .ok_or("Backend folder unavailable")?;
        let mut child: Child = Command::new(&self.executable)
            .args(["-I", "-B", "-m", "backend_entry"])
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &current.to_string(),
                "--data-dir",
            ])
            .arg(&self.directory)
            .current_dir(cwd)
            .env("REEFVISION_EDGE_DESKTOP_SECRET", &self.secret)
            .env_remove("REEFVISION_EDGE_AUTH_USERNAME")
            .env_remove("REEFVISION_EDGE_AUTH_PASSWORD")
            .env_remove("REEFVISION_EDGE_TLS_CERT")
            .env_remove("REEFVISION_EDGE_TLS_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|_| "The packaged service could not start")?;
        let started = Instant::now();
        let mut starting_elsewhere = false;
        while started.elapsed() < Duration::from_secs(90) {
            self.refresh_port();
            if self.identity() {
                if self.port() != PREFERRED_PORT {
                    self.log("alternate-loopback-port");
                }
                self.log("service-ready");
                return Ok(());
            }
            if !starting_elsewhere {
                if let Some(status) = child.try_wait().map_err(|_| "Could not inspect service")? {
                    if status.code() == Some(75) {
                        starting_elsewhere = true;
                    } else {
                        self.log("service-start-failed");
                        return Err("The packaged monitoring service exited during startup. Inspect the local diagnostics and the installation.".into());
                    }
                }
            }
            thread::sleep(Duration::from_millis(150));
        }
        // Retain the service on a slow storage mount. A later launch can attach.
        self.log("service-start-timeout");
        Err("Service readiness timed out. Reopen the interface to reconnect.".into())
    }
}

fn http(port: u16, method: &str, path: &str, secret: Option<&str>) -> Option<Value> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_millis(400)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(1)))
        .ok()?;
    let auth = secret.map_or_else(String::new, |k| format!("X-Edge-Desktop: {k}\r\n"));
    write!(stream, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Content-Length: 0\r\nConnection: close\r\n\r\n").ok()?;
    let mut raw = String::new();
    stream.take(16384).read_to_string(&mut raw).ok()?;
    let (headers, body) = raw.split_once("\r\n\r\n")?;
    if !headers.starts_with("HTTP/1.1 200 ") {
        return None;
    }
    serde_json::from_str(body).ok()
}

fn secret(directory: &Path) -> std::io::Result<String> {
    let path = directory.join("desktop.identity");
    if path.is_file() {
        let saved = fs::read_to_string(path)?;
        if saved.len() == 64 && saved.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Ok(saved);
        }
        return Err(std::io::Error::other("Invalid desktop identity"));
    }
    let value = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let mut writer = OpenOptions::new().create_new(true).write(true).open(path)?;
    writer.write_all(value.as_bytes())?;
    writer.sync_all()?;
    Ok(value)
}

struct Instance(HANDLE);
impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}
fn instance() -> Result<Option<Instance>, std::io::Error> {
    let raw = unsafe {
        CreateMutexW(
            std::ptr::null(),
            1,
            wide("Local\\ReefVisionEdgeDesktopV02").as_ptr(),
        )
    };
    if raw.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    let exists = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
    let guard = Instance(raw);
    Ok(if exists { None } else { Some(guard) })
}

fn open_window(app: &AppHandle, station: &Shared, fallback: bool) -> tauri::Result<()> {
    let origin = format!("http://127.0.0.1:{}", station.port());
    let url = if fallback {
        WebviewUrl::App("index.html".into())
    } else {
        WebviewUrl::External(origin.parse().unwrap())
    };
    let init = format!("if(location.origin==='{origin}'){{document.cookie='edge_desktop={}; Path=/api; SameSite=Strict';}}else{{addEventListener('DOMContentLoaded',()=>{{const a=document.getElementById('retry');if(a){{a.href='{origin}/';a.hidden=false;}}}});}}", station.secret);
    let navigation = station.clone();
    let label = format!("monitor-{}", Uuid::new_v4().simple());
    let window = WebviewWindowBuilder::new(app, &label, url)
        .title("ReefVision Edge 1.1")
        .inner_size(1440., 900.)
        .min_inner_size(880., 520.)
        .data_directory(station.directory.join("WebView2"))
        .on_navigation(
            move |url| match url.origin().ascii_serialization().as_str() {
                value
                    if value == origin
                        && value == format!("http://127.0.0.1:{}", navigation.port()) =>
                {
                    navigation.identity()
                }
                "http://tauri.localhost" | "https://tauri.localhost" => true,
                _ => false,
            },
        )
        .initialization_script(init)
        .build()?;
    let state = station.clone();
    *station
        .window_label
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = label.clone();
    let hook = window.with_webview(move |webview| unsafe {
        let Ok(core) = webview.controller().CoreWebView2() else {
            state.log("webview-hook-unavailable");
            return;
        };
        let mut token = 0;
        let logger = state.clone();
        let handler = ProcessFailedEventHandler::create(Box::new(move |_, args| {
            if *logger
                .window_label
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                != label
            {
                return Ok(());
            }
            if let Some(args) = args {
                let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND::default();
                args.ProcessFailedKind(&mut kind)?;
                match kind {
                    COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED
                    | COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED
                    | COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE => {
                        logger.log(
                            if kind == COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED {
                                "webview-browser-failed"
                            } else {
                                "webview-renderer-failed"
                            },
                        );
                        logger.process_fault.store(true, Ordering::Release);
                    }
                    COREWEBVIEW2_PROCESS_FAILED_KIND_GPU_PROCESS_EXITED => {
                        logger.log("webview-gpu-failed")
                    }
                    _ => logger.log("webview-subprocess-failed"),
                }
            }
            Ok(())
        }));
        if core.add_ProcessFailed(&handler, &mut token).is_err() {
            state.log("webview-hook-unavailable");
        }
    });
    if hook.is_err() {
        station.log("webview-hook-unavailable");
    }
    Ok(())
}

fn close_dialog(app: &AppHandle, station: &Shared) {
    let result=message("Close the interface?\n\nYes — Continue monitoring in the background. Active recording will continue. Reopen ReefVision Edge 1.1 to reconnect.\n\nNo — Stop monitoring and recording and shut down the service.\n\nCancel — Keep the interface open.", MB_YESNOCANCEL|MB_ICONQUESTION|MB_DEFBUTTON3);
    if result == IDYES {
        station.log("background-selected");
        station.closing.store(true, Ordering::Release);
        app.exit(0);
    } else if result == IDNO {
        shutdown(app, station);
    }
}
fn shutdown(app: &AppHandle, station: &Shared) {
    if station.identity()
        && http(
            station.port(),
            "POST",
            "/api/recovery/shutdown",
            Some(&station.secret),
        )
        .is_some()
    {
        station.log("shutdown-requested");
        station.closing.store(true, Ordering::Release);
        app.exit(0);
    } else {
        message("The service did not acknowledge shutdown. Check service status before leaving the station.", MB_OK|MB_ICONWARNING);
    }
}

fn take_attempt(history: &mut VecDeque<Instant>, now: Instant, limit: usize) -> bool {
    while history
        .front()
        .is_some_and(|t| now.duration_since(*t) >= LIMIT_WINDOW)
    {
        history.pop_front();
    }
    if history.len() >= limit {
        return false;
    }
    history.push_back(now);
    true
}

fn supervise(app: AppHandle, station: Shared) {
    let mut interface_attempts = VecDeque::new();
    let mut service_attempts = VecDeque::new();
    let mut failures = 1;
    let mut safe = false;
    let mut last_rebuild = Instant::now();
    let mut previous_instance = String::new();
    loop {
        thread::sleep(Duration::from_secs(2));
        if station.closing.load(Ordering::Acquire) {
            return;
        }
        let reply = if station.identity() {
            http(
                station.port(),
                "GET",
                "/api/recovery/native",
                Some(&station.secret),
            )
        } else {
            None
        };
        let mut rebuild =
            station.process_fault.swap(false, Ordering::AcqRel) || station.window(&app).is_none();
        if let Some(state) = reply {
            let id = state["instance"].as_str().unwrap_or_default();
            rebuild |= failures > 0 || (!previous_instance.is_empty() && previous_instance != id);
            previous_instance = id.into();
            failures = 0;
            let age = state["heartbeat_age"].as_f64().unwrap_or_default();
            if safe && age < 5. {
                safe = false;
                last_rebuild = Instant::now();
            }
            // Chromium throttles minimized windows. The process-failure callback remains active.
            let visible = station
                .window(&app)
                .is_some_and(|w| !w.is_minimized().unwrap_or(false));
            rebuild |=
                !safe && visible && age > 35. && last_rebuild.elapsed() > Duration::from_secs(35);
            match state["action"].as_str() {
                Some("close") => {
                    if let Some(w) = station.window(&app) {
                        let _ = w.close();
                    }
                }
                Some("shutdown") => {
                    shutdown(&app, &station);
                    if station.closing.load(Ordering::Acquire) {
                        return;
                    }
                }
                _ => {}
            }
        } else {
            failures += 1;
            if failures >= 3 && take_attempt(&mut service_attempts, Instant::now(), 3) {
                station.log("service-disconnected");
                let _ = station.launch();
            }
        }
        if rebuild {
            let permitted = take_attempt(&mut interface_attempts, Instant::now(), 2);
            if safe && !permitted {
                continue;
            }
            safe = !permitted;
            last_rebuild = Instant::now();
            // Register the replacement under a fresh label before retiring the old window.
            // Destroying the last WebView first races Windows/Tauri's deferred destruction.
            let previous = station.window(&app);
            match open_window(&app, &station, safe) {
                Ok(()) => {
                    if let Some(window) = previous {
                        let _ = window.destroy();
                    }
                    station.log(if safe {
                        "safe-interface"
                    } else {
                        "interface-reconstructed"
                    });
                }
                Err(_) => {
                    station.log("window-build-failed");
                    station.process_fault.store(true, Ordering::Release);
                }
            }
        }
    }
}

fn main() {
    let _guard = match instance() {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            message("The ReefVision Edge 1.1 desktop is already open.", MB_OK);
            return;
        }
        Err(_) => return,
    };
    let app = tauri::Builder::default()
        .setup(|app| {
            let local =
                std::env::var_os("LOCALAPPDATA").ok_or("Local application data unavailable")?;
            let directory = PathBuf::from(local).join("ReefVision-Edge-Preview1");
            fs::create_dir_all(&directory)?;
            let executable = app
                .path()
                .resource_dir()?
                .join(selected_runtime()).join("python.exe");
            let state = Arc::new(Station {
                secret: secret(&directory)?,
                port: AtomicU16::new(saved_port(&directory)),
                directory,
                executable,
                process_fault: AtomicBool::default(),
                closing: AtomicBool::default(),
                log_lock: Mutex::new(()),
                window_label: Mutex::new(String::new()),
            });
            app.manage(state.clone());
            open_window(app.handle(), &state, true)?;
            let handle = app.handle().clone();
            thread::spawn(move || {
                if let Err(reason) = state.launch() {
                    if let Some(window) = state.window(&handle) {
                        let message = serde_json::to_string(&reason).unwrap_or_default();
                        let _ = window.eval(format!(
                            "document.querySelector('#status').textContent={message}"
                        ));
                    }
                }
                supervise(handle, state);
            });
            Ok(())
        })
        .build(tauri::generate_context!());
    let app = match app {
        Ok(a) => a,
        Err(_) => {
            message(
                "ReefVision Edge could not initialize the desktop.",
                MB_OK | MB_ICONERROR,
            );
            return;
        }
    };
    app.run(|handle, event| match event {
        tauri::RunEvent::WindowEvent {
            event: WindowEvent::CloseRequested { api, .. },
            ..
        } => {
            api.prevent_close();
            if let Some(state) = handle.try_state::<Shared>() {
                close_dialog(handle, &state);
            }
        }
        tauri::RunEvent::ExitRequested {
            api, code: None, ..
        } => {
            api.prevent_exit();
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retries_are_bounded_and_recover_after_window() {
        let t = Instant::now();
        let mut attempts = VecDeque::new();
        assert!(take_attempt(&mut attempts, t, 2));
        assert!(take_attempt(&mut attempts, t, 2));
        assert!(!take_attempt(&mut attempts, t, 2));
        assert!(take_attempt(&mut attempts, t + LIMIT_WINDOW, 2));
    }
    #[test]
    fn saved_endpoint_is_local_and_invalid_values_restore_default() {
        let directory = std::env::temp_dir().join(Uuid::new_v4().to_string());
        fs::create_dir(&directory).unwrap();
        assert_eq!(saved_port(&directory), PREFERRED_PORT);
        for v in ["65536", "0", "http://other/", "", "-1"] {
            fs::write(directory.join("desktop.port"), v).unwrap();
            assert_eq!(saved_port(&directory), PREFERRED_PORT);
        }
        fs::write(directory.join("desktop.port"), "50315\n").unwrap();
        assert_eq!(saved_port(&directory), 50315);
        fs::remove_file(directory.join("desktop.port")).unwrap();
        fs::remove_dir(directory).unwrap();
    }
    #[test]
    fn identity_is_persistent_and_per_directory() {
        let dir = std::env::temp_dir().join(Uuid::new_v4().to_string());
        fs::create_dir(&dir).unwrap();
        let a = secret(&dir).unwrap();
        assert_eq!(a.len(), 64);
        assert_eq!(a, secret(&dir).unwrap());
        fs::remove_file(dir.join("desktop.identity")).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}

// The preview launcher sets this only after a successful functional GPU probe.
fn selected_runtime() -> &'static str {
    if std::env::var("REEFVISION_PREVIEW_RUNTIME").as_deref() == Ok("cuda") {
        "cuda"
    } else {
        "cpu"
    }
}

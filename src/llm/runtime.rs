//! Starts llama.cpp's llama-server for lookman-ai-v1 and keeps it private to this process: a loopback port that
//! llama-server takes itself (`--port 0`, so no other program can grab it first) and reports in its log, a random
//! API key passed in a file (so other programs on the PC cannot use the model), the discrete GPU chosen
//! explicitly (llama.cpp would otherwise also consider an integrated GPU), and on Windows a job object so
//! llama-server closes with lookman-ai however lookman-ai ends.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use regex::Regex;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use super::LlmConfig;

const READY_TIMEOUT: Duration = Duration::from_secs(300);
const LOG_LINES_KEPT: usize = 40;

#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    pub id: String,
    pub name: String,
}

/// `llama-server --list-devices` lines such as `  Vulkan1: NVIDIA GeForce RTX 5070 (11943 MiB, 11175 MiB free)`.
pub fn parse_devices(listing: &str) -> Vec<Device> {
    let line = Regex::new(r"^\s*([A-Za-z_-]+[0-9]+): (.+) \([0-9]+ MiB, [0-9]+ MiB free\)\s*$").unwrap();
    listing
        .lines()
        .filter_map(|l| line.captures(l))
        .map(|c| Device { id: c[1].to_string(), name: c[2].to_string() })
        .collect()
}

/// The discrete GPU if there is one (an integrated GPU reports shared system memory, so size is no guide),
/// otherwise the first device.
pub fn choose_device(devices: &[Device]) -> Option<&Device> {
    const DISCRETE: [&str; 7] = ["nvidia", "geforce", "quadro", "rtx", "radeon rx", "radeon pro", "arc(tm)"];
    devices
        .iter()
        .find(|d| {
            let name = d.name.to_lowercase();
            DISCRETE.iter().any(|k| name.contains(k))
        })
        .or(devices.first())
}

pub struct LlamaServer {
    pub base_url: String,
    pub api_key: String,
    /// The GPU the model runs on, or "CPU".
    pub device_name: String,
    log: Arc<Mutex<VecDeque<String>>>,
    #[cfg(windows)]
    _job: Option<job::Job>,
    child: Mutex<Child>,
}

/// Deletes the API key file once llama-server has read it (or failed to start).
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn require_file(path: &Path, what: &str, variable: &str) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!("{what} not found: {} (set {variable} in .env)", path.display()))
    }
}

fn random_hex(bytes: usize) -> Result<String, String> {
    let mut buf = vec![0u8; bytes];
    getrandom::getrandom(&mut buf).map_err(|e| format!("No random numbers from the OS: {e}"))?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// The port in llama-server's `listening on http://127.0.0.1:PORT` log line (b12977; older builds wrote
/// `server is listening on http://127.0.0.1:PORT - starting the main loop`).
pub fn listening_port(line: &str) -> Option<u16> {
    static LISTENING: OnceLock<Regex> = OnceLock::new();
    let re = LISTENING.get_or_init(|| {
        Regex::new(r"listening on http://127\.0\.0\.1:([0-9]{1,5})(?: - starting the main loop)?\s*$").unwrap()
    });
    re.captures(line).and_then(|c| c[1].parse().ok()).filter(|p| *p > 0)
}

impl LlamaServer {
    pub async fn start(cfg: &LlmConfig) -> Result<Self, String> {
        require_file(&cfg.llama_server, "llama-server", "LOOKMAN_LLAMA_SERVER")?;
        require_file(&cfg.model, "Model", "LOOKMAN_GGUF_MODEL")?;
        if let Some(mmproj) = &cfg.mmproj {
            require_file(mmproj, "Vision projector", "LOOKMAN_GGUF_MMPROJ")?;
        }

        let listing = Command::new(&cfg.llama_server)
            .arg("--list-devices")
            .stdin(Stdio::null())
            .output()
            .await
            .map_err(|e| format!("Cannot run {}: {e}", cfg.llama_server.display()))?;
        let listing =
            format!("{}{}", String::from_utf8_lossy(&listing.stdout), String::from_utf8_lossy(&listing.stderr));
        let devices = parse_devices(&listing);
        let (device_arg, device_name) = match cfg.device.as_deref() {
            Some(d) if d.eq_ignore_ascii_case("none") || d.eq_ignore_ascii_case("cpu") => {
                (Some("none".to_string()), "CPU".to_string())
            }
            Some(d) => {
                let name = devices.iter().find(|x| x.id == d).map(|x| x.name.clone()).unwrap_or_else(|| d.to_string());
                (Some(d.to_string()), name)
            }
            None => match choose_device(&devices) {
                Some(d) => (Some(d.id.clone()), d.name.clone()),
                None => (Some("none".to_string()), "CPU".to_string()),
            },
        };

        let api_key = random_hex(24)?;
        let key_file = std::env::temp_dir().join(format!("lookman-llama-{}-{}.key", std::process::id(), &api_key[..8]));
        std::fs::write(&key_file, &api_key).map_err(|e| format!("Cannot write {}: {e}", key_file.display()))?;
        let _key_file = RemoveOnDrop(key_file.clone());

        let threads = std::thread::available_parallelism().map(|n| n.get() / 2).unwrap_or(4).clamp(2, 8);
        let mut cmd = Command::new(&cfg.llama_server);
        cmd.arg("-m").arg(&cfg.model);
        if let Some(mmproj) = &cfg.mmproj {
            // About 1024x1024 pixels per image, the size the PyTorch server scaled images down to.
            cmd.arg("--mmproj").arg(mmproj).args(["--image-max-tokens", "1024"]);
        }
        cmd.args(["--host", "127.0.0.1", "--port", "0"])
            .arg("--api-key-file")
            .arg(&key_file)
            .args(["--offline", "--no-ui", "--no-slots", "-np", "1"])
            .args(["-c", &cfg.ctx_size.to_string(), "-t", &threads.to_string()]);
        match device_arg.as_deref() {
            Some("none") => cmd.args(["--device", "none", "-ngl", "0"]),
            Some(d) => cmd.args(["--device", d, "-ngl", "all"]),
            None => cmd.args(["-ngl", "0"]),
        };
        if let Some(dir) = cfg.llama_server.parent() {
            cmd.current_dir(dir);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true);
        let mut child = cmd.spawn().map_err(|e| format!("Cannot start {}: {e}", cfg.llama_server.display()))?;

        #[cfg(windows)]
        let job = match job::Job::kill_on_close(&child) {
            Ok(j) => Some(j),
            Err(e) => {
                eprintln!("[Lookman AI] Warning: llama-server may outlive this process if it is killed: {e}");
                None
            }
        };

        let log = Arc::new(Mutex::new(VecDeque::with_capacity(LOG_LINES_KEPT)));
        let port = Arc::new(OnceLock::new());
        if let Some(stderr) = child.stderr.take() {
            let (log, port, echo) = (log.clone(), port.clone(), cfg.show_llama_log);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if echo {
                        eprintln!("[llama-server] {line}");
                    }
                    if port.get().is_none() {
                        if let Some(p) = listening_port(&line) {
                            let _ = port.set(p);
                        }
                    }
                    let mut log = log.lock().unwrap();
                    if log.len() == LOG_LINES_KEPT {
                        log.pop_front();
                    }
                    log.push_back(line);
                }
            });
        }

        let mut server = Self {
            base_url: String::new(),
            api_key,
            device_name,
            log,
            #[cfg(windows)]
            _job: job,
            child: Mutex::new(child),
        };
        server.wait_until_ready(&port).await?;
        Ok(server)
    }

    /// Waits for llama-server to report its port, then for its /health to answer. The key is only sent to the
    /// port llama-server itself said it is listening on.
    async fn wait_until_ready(&mut self, port: &OnceLock<u16>) -> Result<(), String> {
        let http =
            reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build().map_err(|e| e.to_string())?;
        let started = Instant::now();
        loop {
            if let Some(port) = port.get() {
                self.base_url = format!("http://127.0.0.1:{port}");
                let res = http.get(format!("{}/health", self.base_url)).bearer_auth(&self.api_key).send().await;
                if res.is_ok_and(|r| r.status().is_success()) {
                    return Ok(());
                }
            }
            if self.exited() {
                tokio::time::sleep(Duration::from_millis(300)).await; // let the log reader take the last lines
                return Err(format!(
                    "llama-server stopped while loading the model. Its last output:\n{}",
                    self.log_tail()
                ));
            }
            if started.elapsed() > READY_TIMEOUT {
                let port_note = if port.get().is_none() {
                    " It never logged \"listening on http://127.0.0.1:PORT\" (use llama.cpp b12977 or newer)."
                } else {
                    ""
                };
                return Err(format!(
                    "llama-server was not ready after {}s.{port_note} Its last output:\n{}",
                    READY_TIMEOUT.as_secs(),
                    self.log_tail()
                ));
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    /// True once llama-server has exited (crash or kill).
    pub fn exited(&self) -> bool {
        !matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }

    /// llama-server's most recent log lines, for error messages.
    pub fn log_tail(&self) -> String {
        self.log.lock().unwrap().iter().cloned().collect::<Vec<_>>().join("\n")
    }
}

#[cfg(windows)]
mod job {
    use std::ffi::c_void;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// A job object that ends its processes when its last handle closes; Windows closes the handle when
    /// lookman-ai exits for any reason, including being killed.
    pub struct Job(HANDLE);

    // The handle is only closed, once, in Drop.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        pub fn kill_on_close(child: &tokio::process::Child) -> Result<Job, String> {
            let process = child.raw_handle().ok_or("llama-server has already exited")?;
            // SAFETY: plain Win32 calls on handles we own; `info` is a zeroed, correctly sized struct.
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if handle.is_null() {
                    return Err(format!("CreateJobObjectW: {}", std::io::Error::last_os_error()));
                }
                let job = Job(handle);
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    return Err(format!("SetInformationJobObject: {}", std::io::Error::last_os_error()));
                }
                if AssignProcessToJobObject(job.0, process as HANDLE) == 0 {
                    return Err(format!("AssignProcessToJobObject: {}", std::io::Error::last_os_error()));
                }
                Ok(job)
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: the handle came from CreateJobObjectW and is closed only here.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_discrete_gpu() {
        let listing = "load_backend: loaded Vulkan backend from ggml-vulkan.dll\nAvailable devices:\n  Vulkan0: Intel(R) UHD Graphics 770 (32626 MiB, 32626 MiB free)\n  Vulkan1: NVIDIA GeForce RTX 5070 (11943 MiB, 11175 MiB free)\n";
        let devices = parse_devices(listing);
        assert_eq!(devices.len(), 2);
        assert_eq!(
            choose_device(&devices).unwrap(),
            &Device { id: "Vulkan1".into(), name: "NVIDIA GeForce RTX 5070".into() }
        );
        let only_igpu = &devices[..1];
        assert_eq!(choose_device(only_igpu).unwrap().id, "Vulkan0");
        assert!(choose_device(&[]).is_none());
    }

    #[test]
    fn reads_the_port_llama_server_listens_on() {
        // b12977 with --port 0, as logged on this PC.
        assert_eq!(
            listening_port("0.01.056.750 I srv  server_on_li: listening on http://127.0.0.1:54714"),
            Some(54714)
        );
        assert_eq!(
            listening_port("main: server is listening on http://127.0.0.1:8080 - starting the main loop"),
            Some(8080)
        );
        assert_eq!(listening_port("listening on http://127.0.0.1:0"), None);
        assert_eq!(listening_port("listening on http://0.0.0.0:8080"), None);
        assert_eq!(listening_port("load_model: loading model 'x.gguf'"), None);
        assert_eq!(listening_port("loading model 'D:\\listening on http://127.0.0.1:1234'"), None);
    }
}

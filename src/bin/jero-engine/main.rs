//! Standalone binary for `jero-engine`: Isolated compute worker for the `SpacemiT` K3 platform.
//!
//! Executes forward passes with zero-copy shared memory tensor dispatch,
//! enforces read-only model weight residency with advisory locking (`flock(LOCK_SH)`),
//! and maintains strict core affinity with conditional `/proc/set_ai_thread` registration.

#![allow(
    clippy::pedantic,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

use std::env;
use std::os::fd::FromRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use jero_engine::worker::affinity::{
    A100_CLUSTER_MASK, DEFAULT_X100_COMPUTE_CAP_MASK, cores_from_mask, parse_affinity_spec,
    pin_worker_core, verify_cluster_capabilities_full,
};
use jero_engine::worker::cli::WorkerConfig;
use jero_engine::worker::error::{EXIT_INVALID_ARGS, EXIT_PROTOCOL_ERROR};
use jero_engine::worker::weights::LockedWeights;
use jero_engine::worker::worker::WorkerEngine;
use mu_ci_isolation::{DaemonSandboxSpec, MAX_K3_MEMLOCK_KB, apply_daemon_self_sandbox};

const ENV_ENFORCE_LANDLOCK: &str = "JERO_ENGINE_ENFORCE_LANDLOCK";

fn resolve_enforce_landlock() -> bool {
    match env::var(ENV_ENFORCE_LANDLOCK) {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => cfg!(target_os = "linux"),
    }
}

fn bounded_memlock_limit_kb(ceiling_kb: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes to a valid stack-allocated `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rlim) };
        if rc == 0 && rlim.rlim_max != libc::RLIM_INFINITY {
            let hard_kb = rlim.rlim_max / 1024;
            if hard_kb > 0 {
                return ceiling_kb.min(hard_kb);
            }
        }
    }
    ceiling_kb
}

fn resolve_absolute_path(path: &Path) -> Option<PathBuf> {
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        env::current_dir().ok().map(|cwd| cwd.join(path))
    }
}

fn build_daemon_sandbox_spec(config: &WorkerConfig) -> DaemonSandboxSpec {
    let mut read_paths = vec![
        PathBuf::from("/proc"),
        PathBuf::from("/sys/devices/system/cpu"),
        PathBuf::from("/usr"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/urandom"),
    ];
    if let Some(abs_model) = resolve_absolute_path(&config.model_path) {
        if let Some(parent) = abs_model.parent()
            && !parent.as_os_str().is_empty()
        {
            read_paths.push(parent.to_path_buf());
        }
        read_paths.push(abs_model);
    }

    let mut write_paths = vec![
        PathBuf::from("/run/jero-runner"),
        PathBuf::from("/run/k3"),
        PathBuf::from("/tmp"),
        PathBuf::from("/proc/set_ai_thread"),
    ];
    let tmp = env::temp_dir();
    if tmp.is_absolute() && !write_paths.iter().any(|p| p == &tmp) {
        write_paths.push(tmp);
    }
    if let Some(ref sock_path) = config.socket_path
        && let Some(abs_sock) = resolve_absolute_path(sock_path)
        && let Some(parent) = abs_sock.parent()
        && !parent.as_os_str().is_empty()
        && !write_paths.iter().any(|p| p == parent)
    {
        write_paths.push(parent.to_path_buf());
    }

    DaemonSandboxSpec {
        service_name: "jero-engine".to_owned(),
        memlock_limit_kb: bounded_memlock_limit_kb(MAX_K3_MEMLOCK_KB),
        enforce_landlock: resolve_enforce_landlock(),
        set_no_new_privs: true,
        require_selinux: false,
        require_apparmor: false,
        read_paths,
        write_paths,
        exec_paths: Vec::new(),
        bind_tcp_ports: Vec::new(),
        connect_tcp_ports: Vec::new(),
        scope_abstract_unix: false,
        scope_signal: false,
    }
}

#[allow(clippy::too_many_lines)]
#[tokio::main]
async fn main() -> ExitCode {
    let args = env::args();
    let config = match WorkerConfig::parse_args(args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[jero-engine error] {err}");
            eprintln!("Run 'jero-engine --help' for usage information.");
            return ExitCode::from(EXIT_INVALID_ARGS as u8);
        }
    };

    if config.verbose {
        eprintln!(
            "[jero-engine] starting worker: model={}, cluster={}, threads={:?}, affinity={:?}",
            config.model_path.display(),
            config.cluster,
            config.threads,
            config.affinity
        );
    }

    // 1. Validate cluster, threads, affinity, and hardware capabilities
    if let Err(e) = verify_cluster_capabilities_full(
        &config.cluster,
        config.affinity.as_deref(),
        config.threads,
        env::var("K3_SIMULATE_A100").ok().as_deref(),
    ) {
        eprintln!("[jero-engine error] capability verification failed: {e}");
        return ExitCode::from(e.exit_code() as u8);
    }

    // 2. Open and lock (or zero-copy demand-page with --no-mlock / --mmap) model weights read-only
    let weights = match LockedWeights::open_with_options(&config.model_path, config.no_mlock) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("[jero-engine error] failed to load model weights: {e}");
            return ExitCode::from(e.exit_code() as u8);
        }
    };

    if config.verbose {
        eprintln!(
            "[jero-engine] model weights mapped successfully: {} bytes (mlocked: {}, shared_mmap: {}, oversized_mmap: {})",
            weights.len(),
            weights.is_locked(),
            weights.is_shared_mmap(),
            weights.is_oversized_mmap()
        );
    }

    // 3. Pin primary thread affinity
    let compute_mask = if let Some(spec) = &config.affinity {
        match parse_affinity_spec(spec) {
            Ok((_, mask)) => mask,
            Err(e) => {
                eprintln!("[jero-engine error] invalid affinity spec: {e}");
                return ExitCode::from(EXIT_INVALID_ARGS as u8);
            }
        }
    } else if config.cluster.eq_ignore_ascii_case("a100") {
        A100_CLUSTER_MASK
    } else {
        DEFAULT_X100_COMPUTE_CAP_MASK
    };

    let available_cores = cores_from_mask(compute_mask);
    if let Some(&primary_core) = available_cores.first() {
        // SAFETY: Scalar-only thread pinning routine avoids scalable vector register spills.
        let pin_res = unsafe { pin_worker_core(primary_core) };
        if let Err(e) = pin_res {
            eprintln!("[jero-engine error] failed to pin thread to core {primary_core}: {e}");
            return ExitCode::from(e.exit_code() as u8);
        }
        if config.verbose {
            eprintln!(
                "[jero-engine] pinned primary thread to core {primary_core} (mask: 0x{compute_mask:04X})"
            );
        }
    }

    // 3b. Apply startup Landlock self-sandbox & bounded RLIMIT_MEMLOCK after weight lock and core pinning
    let sandbox_spec = build_daemon_sandbox_spec(&config);
    match apply_daemon_self_sandbox(&sandbox_spec) {
        Ok(report) => {
            if config.verbose {
                eprintln!(
                    "[jero-engine] self-sandbox active: memlock_bytes={}, no_new_privs={}, landlock={:?}",
                    report.memlock_bytes, report.no_new_privs, report.landlock
                );
            }
        }
        Err(e) => {
            eprintln!("[jero-engine error] failed to apply startup self-sandbox: {e}");
            return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
        }
    }

    // 4. Connect to manager socket or bind listener
    let stream = if let Some(fd) = config.socket_fd {
        // SAFETY: fd was passed from supervisor via command line.
        unsafe { UnixStream::from_raw_fd(fd) }
    } else if let Some(path) = &config.socket_path {
        if config.listen {
            if path.exists() {
                let _ = std::fs::remove_file(path);
            }
            let listener = match UnixListener::bind(path) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!(
                        "[jero-engine error] failed to bind socket {}: {e}",
                        path.display()
                    );
                    return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
                }
            };
            if config.verbose {
                eprintln!("[jero-engine] listening on {}", path.display());
            }
            match listener.accept() {
                Ok((s, _)) => s,
                Err(e) => {
                    eprintln!(
                        "[jero-engine error] accept failed on {}: {e}",
                        path.display()
                    );
                    return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
                }
            }
        } else {
            // Attempt connecting to supervisor with retry
            let mut connected = None;
            for _ in 0..20 {
                if let Ok(s) = UnixStream::connect(path) {
                    connected = Some(s);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }

            match connected {
                Some(s) => s,
                None => {
                    // If target path does not exist, bind listener and wait for incoming connection
                    if !path.exists() {
                        let listener = match UnixListener::bind(path) {
                            Ok(l) => l,
                            Err(e) => {
                                eprintln!(
                                    "[jero-engine error] failed to connect or bind socket {}: {e}",
                                    path.display()
                                );
                                return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
                            }
                        };
                        match listener.accept() {
                            Ok((s, _)) => s,
                            Err(e) => {
                                eprintln!(
                                    "[jero-engine error] accept failed on {}: {e}",
                                    path.display()
                                );
                                return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
                            }
                        }
                    } else {
                        eprintln!(
                            "[jero-engine error] failed to connect to socket {}",
                            path.display()
                        );
                        return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
                    }
                }
            }
        }
    } else {
        return ExitCode::from(EXIT_INVALID_ARGS as u8);
    };

    // 5. Register OS signal handlers for graceful shutdown (exit code 0)
    let mut sigint = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[jero-engine error] failed to register SIGINT handler: {e}");
            return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
        }
    };

    let mut sigterm = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[jero-engine error] failed to register SIGTERM handler: {e}");
            return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
        }
    };

    let mut engine = match WorkerEngine::try_new(config, weights) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[jero-engine error] failed to initialize engine: {e}");
            return ExitCode::from(e.exit_code() as u8);
        }
    };

    // 6. Spawn event loop in background task to allow reactive signal interruption
    let worker_task = tokio::task::spawn_blocking(move || engine.run_event_loop(stream));

    tokio::select! {
        _ = sigint.recv() => {
            eprintln!("[jero-engine] received SIGINT (Ctrl+C), clean exit");
            std::process::exit(0);
        }
        _ = sigterm.recv() => {
            eprintln!("[jero-engine] received SIGTERM, clean exit");
            std::process::exit(0);
        }
        res = worker_task => {
            match res {
                Ok(Ok(())) => ExitCode::SUCCESS,
                Ok(Err(err)) => {
                    eprintln!("[jero-engine error] event loop failed: {err}");
                    ExitCode::from(err.exit_code() as u8)
                }
                Err(e) => {
                    eprintln!("[jero-engine error] worker task panicked: {e}");
                    ExitCode::from(EXIT_PROTOCOL_ERROR as u8)
                }
            }
        }
    }
}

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
use mu_ci_isolation::{
    DaemonSandboxReport, DaemonSandboxSpec, IsolationError, MAX_K3_MEMLOCK_KB,
    apply_daemon_self_sandbox, normalize_clean_path,
};
#[cfg(target_os = "linux")]
use mu_ci_isolation::{
    LandlockApplyOptions, LandlockRuleBuilder, SeccompFilterBuilder, detect_host_mac_posture,
};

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
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir().ok()?.join(path)
    };
    normalize_clean_path(&abs).or(Some(abs))
}

fn push_unique_path(target: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !target.iter().any(|p| p == &candidate) {
        target.push(candidate);
    }
}

fn push_normalized_and_canonical(target: &mut Vec<PathBuf>, raw: &Path) {
    if let Some(abs) = resolve_absolute_path(raw) {
        push_unique_path(target, abs.clone());
        if let Ok(canon) = std::fs::canonicalize(&abs) {
            push_unique_path(target, canon);
        }
    }
}

fn push_parent_dirs(target: &mut Vec<PathBuf>, raw: &Path) {
    if let Some(abs) = resolve_absolute_path(raw) {
        if let Some(parent) = abs.parent()
            && !parent.as_os_str().is_empty()
        {
            push_unique_path(target, parent.to_path_buf());
        }
        if let Ok(canon) = std::fs::canonicalize(&abs)
            && let Some(parent) = canon.parent()
            && !parent.as_os_str().is_empty()
        {
            push_unique_path(target, parent.to_path_buf());
        }
    }
}

fn build_daemon_sandbox_spec(
    config: &WorkerConfig,
    bind_tcp_ports: Vec<u16>,
    connect_tcp_ports: Vec<u16>,
) -> DaemonSandboxSpec {
    let mut read_paths = vec![
        PathBuf::from("/proc"),
        PathBuf::from("/sys/devices/system/cpu"),
        PathBuf::from("/sys/fs/cgroup"),
        PathBuf::from("/usr"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/urandom"),
    ];
    if !config.model_path.as_os_str().is_empty() {
        push_parent_dirs(&mut read_paths, &config.model_path);
        push_normalized_and_canonical(&mut read_paths, &config.model_path);
    }
    for tls_path in [&config.tls_ca, &config.tls_cert, &config.tls_key]
        .into_iter()
        .flatten()
    {
        push_parent_dirs(&mut read_paths, tls_path);
        push_normalized_and_canonical(&mut read_paths, tls_path);
    }
    if let Ok(store_root) = env::var("JERO_STORE_ROOT")
        && !store_root.trim().is_empty()
    {
        push_normalized_and_canonical(&mut read_paths, Path::new(store_root.trim()));
    }

    let mut write_paths = vec![
        PathBuf::from("/run/jero-runner"),
        PathBuf::from("/run/k3"),
        PathBuf::from("/tmp"),
        PathBuf::from("/proc/set_ai_thread"),
    ];
    let tmp = env::temp_dir();
    if tmp.is_absolute() {
        push_normalized_and_canonical(&mut write_paths, &tmp);
    }
    if let Some(ref sock_path) = config.socket_path {
        push_parent_dirs(&mut write_paths, sock_path);
    }

    let requested_kb = config.memlock_limit.map_or(MAX_K3_MEMLOCK_KB, |b| {
        (b / 1024).clamp(1, MAX_K3_MEMLOCK_KB)
    });

    DaemonSandboxSpec {
        service_name: "jero-engine".to_owned(),
        memlock_limit_kb: bounded_memlock_limit_kb(requested_kb),
        enforce_landlock: resolve_enforce_landlock(),
        set_no_new_privs: true,
        require_selinux: false,
        require_apparmor: false,
        read_paths,
        write_paths,
        exec_paths: Vec::new(),
        bind_tcp_ports,
        connect_tcp_ports,
        scope_abstract_unix: false,
        scope_signal: false,
    }
}

fn apply_engine_self_sandbox(
    spec: &DaemonSandboxSpec,
    weights_locked: bool,
) -> Result<DaemonSandboxReport, IsolationError> {
    #[cfg(target_os = "linux")]
    if !weights_locked {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes to a valid stack-allocated `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rlim) };
        if rc == 0 && rlim.rlim_max != libc::RLIM_INFINITY && rlim.rlim_max < 1024 {
            let mac_posture = detect_host_mac_posture();
            if spec.require_selinux && !mac_posture.selinux_enforcing {
                return Err(IsolationError::SandboxExecutionFailed(format!(
                    "daemon '{}' requires enforcing SELinux, but SELinux is not enforcing on this host",
                    spec.service_name
                )));
            }
            if spec.require_apparmor && !mac_posture.apparmor_active {
                return Err(IsolationError::SandboxExecutionFailed(format!(
                    "daemon '{}' requires AppArmor MAC confinement, but AppArmor is not active on this host",
                    spec.service_name
                )));
            }
            if spec.set_no_new_privs {
                SeccompFilterBuilder::enforce_no_new_privs()?;
            }
            let rules = LandlockRuleBuilder::build_rules_from_paths(
                &spec.read_paths,
                &spec.write_paths,
                &spec.exec_paths,
            )?;
            let landlock = if spec.enforce_landlock {
                let opts = LandlockApplyOptions {
                    bind_tcp_ports: spec.bind_tcp_ports.clone(),
                    connect_tcp_ports: spec.connect_tcp_ports.clone(),
                    scope_abstract_unix: spec.scope_abstract_unix,
                    scope_signal: spec.scope_signal,
                    strict_write_paths: false,
                    set_no_new_privs: spec.set_no_new_privs,
                };
                Some(LandlockRuleBuilder::apply_rules_with_options(
                    &rules, &opts,
                )?)
            } else {
                None
            };
            return Ok(DaemonSandboxReport {
                service_name: spec.service_name.clone(),
                memlock_bytes: rlim.rlim_max,
                no_new_privs: spec.set_no_new_privs,
                landlock,
                mac_posture,
            });
        }
    }
    let _ = weights_locked;
    apply_daemon_self_sandbox(spec)
}

#[allow(clippy::too_many_lines)]
#[tokio::main]
async fn main() -> ExitCode {
    let args = env::args();
    let config = match WorkerConfig::parse_args_and_env(args, |k| env::var(k).ok()) {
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
            "[jero-engine] starting worker: model={}, model_id={:?}, cluster={}, threads={:?}, affinity={:?}, memory_mode={}",
            config.model_path.display(),
            config.model_id,
            config.cluster,
            config.threads,
            config.affinity,
            config.effective_memory_mode().as_str()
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

    // 1b. Non-UDS modes (--standalone, --rpc-listen, --distributed): bind TCP listeners BEFORE
    // apply_engine_self_sandbox so ephemeral `:0` ports enter Landlock V4+ `bind_tcp_ports`.
    if config.standalone || config.rpc_listen.is_some() || config.distributed {
        return run_non_uds_mode(config).await;
    }

    // 2. Open and lock (or zero-copy demand-page in auto/mmap modes) model weights read-only
    let weights = match LockedWeights::open_with_residency(
        &config.model_path,
        config.effective_memory_mode(),
        config.memlock_limit,
    ) {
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
    let sandbox_spec = build_daemon_sandbox_spec(&config, Vec::new(), Vec::new());
    match apply_engine_self_sandbox(&sandbox_spec, weights.is_locked()) {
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

async fn run_non_uds_mode(config: WorkerConfig) -> ExitCode {
    use jero_engine::apple_silicon::AppleSiliconProfile;
    use jero_engine::distributed::tls::{
        TlsClientSettings, TlsServerSettings, split_host_port, validate_loopback_insecure,
    };
    use jero_engine::distributed::{
        DistributedConfig, RpcServerConfig, run_distributed, run_rpc_server,
    };
    use jero_engine::memory::{MemoryResidencyMode, SystemMemoryInspector};
    use jero_engine::standalone::{StandaloneConfig, run_standalone};
    use jero_engine::{LockedModelWeights, WorkerPool, resolve_affinity};
    use std::net::TcpListener;
    use std::sync::Arc;

    let mut bind_ports = Vec::new();
    let mut connect_ports = Vec::new();

    let rpc_listener = if let Some(ref bind_addr) = config.rpc_listen {
        if config.insecure_loopback
            && let Err(e) = validate_loopback_insecure(bind_addr, "bind")
        {
            eprintln!("[jero-engine error] {e}");
            return ExitCode::from(EXIT_INVALID_ARGS as u8);
        }
        let listener = match TcpListener::bind(bind_addr) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[jero-engine error] failed to bind --rpc-listen '{bind_addr}': {e}");
                return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
            }
        };
        if let Ok(addr) = listener.local_addr() {
            bind_ports.push(addr.port());
        }
        Some(listener)
    } else {
        None
    };

    let openai_listener = if let Some(ref bind_addr) = config.serve_openai {
        let listener = match TcpListener::bind(bind_addr) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[jero-engine error] failed to bind --serve-openai '{bind_addr}': {e}");
                return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
            }
        };
        if let Ok(addr) = listener.local_addr() {
            bind_ports.push(addr.port());
        }
        Some(listener)
    } else {
        None
    };

    for peer in &config.peers {
        if config.insecure_loopback
            && let Err(e) = validate_loopback_insecure(peer, "peer")
        {
            eprintln!("[jero-engine error] {e}");
            return ExitCode::from(EXIT_INVALID_ARGS as u8);
        }
        if let Ok((_, port)) = split_host_port(peer) {
            connect_ports.push(port);
        }
    }

    let n_ctx = config.n_ctx.unwrap_or(512);
    let max_tokens = config.max_tokens.unwrap_or(64);
    let no_mlock = config.effective_memory_mode() != MemoryResidencyMode::StrictMlock;
    let inspector = SystemMemoryInspector::new();
    let (weights, mut recipe, _fp) = match LockedModelWeights::open_with_options(
        &config.model_path,
        n_ctx,
        &inspector,
        no_mlock,
    ) {
        Ok(tuple) => tuple,
        Err(e) => {
            eprintln!("[jero-engine error] failed to load model: {e}");
            return ExitCode::from(12);
        }
    };
    if (config.recurrent_loops.is_some() || config.recurrent_kv_mode.is_some())
        && jero_engine::is_dory_family(weights.metadata().architecture())
    {
        match jero_core::GgufFile::parse(weights.as_bytes()).and_then(|gguf| {
            jero_engine::apply_dory_runtime_overrides_gguf(
                &gguf,
                config.recurrent_loops,
                config.recurrent_kv_mode.as_deref(),
            )
        }) {
            Ok(Some(overridden)) => recipe = overridden,
            Ok(None) => {}
            Err(e) => {
                eprintln!("[jero-engine error] invalid recurrent override: {e}");
                return ExitCode::from(EXIT_INVALID_ARGS as u8);
            }
        }
    }

    let affinity = match resolve_affinity(Some(&config.cluster), None, config.threads) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[jero-engine error] cluster resolution failed: {e}");
            return ExitCode::from(10);
        }
    };
    let pool = match WorkerPool::with_coordination(affinity, config.coord) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[jero-engine error] failed to start worker pool: {e}");
            return ExitCode::from(10);
        }
    };
    if !matches!(
        weights.metadata().architecture(),
        "dory" | "dory2" | "gemma" | "gemma2" | "gemma3" | "gemma3n" | "gemma4"
    ) {
        let _ = weights.prepare_repacked_weights(Some(&pool));
    }

    let sandbox_spec = build_daemon_sandbox_spec(&config, bind_ports, connect_ports);
    if let Err(e) = apply_engine_self_sandbox(&sandbox_spec, false) {
        eprintln!("[jero-engine error] failed to apply startup self-sandbox: {e}");
        return ExitCode::from(EXIT_PROTOCOL_ERROR as u8);
    }

    let hardware_summary = AppleSiliconProfile::detect_host().map_or_else(
        || format!("{} ({})", env::consts::ARCH, env::consts::OS),
        |p| p.summary(),
    );
    let weights_arc = Arc::new(weights);
    let recipe_arc: Arc<dyn jero_core::ArchRecipe> = Arc::from(recipe);
    let stdout = std::io::stdout();

    let res = if let Some(listener) = rpc_listener {
        let tls = match (&config.tls_ca, &config.tls_cert, &config.tls_key) {
            (Some(ca), Some(cert), Some(key)) => Some(TlsServerSettings {
                ca_path: ca.clone(),
                cert_path: cert.clone(),
                key_path: key.clone(),
            }),
            _ => None,
        };
        let srv_cfg = RpcServerConfig {
            bind_addr: config.rpc_listen.clone().unwrap_or_default(),
            layer_range: config.layer_range,
            n_ctx,
            node_id: format!("jero-engine-{}", env::consts::ARCH),
            hardware_summary,
            tls,
            insecure_loopback: config.insecure_loopback,
            max_connections: config.max_requests,
        };
        run_rpc_server(srv_cfg, listener, weights_arc, recipe_arc, pool, stdout).await
    } else if config.distributed {
        let tls = match (&config.tls_ca, &config.tls_cert, &config.tls_key) {
            (Some(ca), Some(cert), Some(key)) => Some(TlsClientSettings {
                ca_path: ca.clone(),
                cert_path: cert.clone(),
                key_path: key.clone(),
                server_name: config.tls_server_name.clone(),
            }),
            _ => None,
        };
        let dist_cfg = DistributedConfig {
            peers: config.peers,
            local_layers: config.local_layers,
            layer_split: config.layer_split,
            remote_full: config.remote_full,
            prompt: config.prompt,
            max_tokens,
            n_ctx,
            raw_prompt: config.raw_prompt,
            ignore_eos: config.ignore_eos,
            repeat_penalty_millis: config.repeat_penalty_millis,
            json: config.json,
            max_requests: config.max_requests,
            tls,
            insecure_loopback: config.insecure_loopback,
            hardware_summary,
            cluster_label: config.cluster,
        };
        run_distributed(
            &dist_cfg,
            weights_arc,
            recipe_arc,
            &pool,
            openai_listener,
            stdout,
        )
        .await
    } else {
        let sa_cfg = StandaloneConfig {
            model_path: config.model_path.display().to_string(),
            prompt: config.prompt,
            max_tokens,
            n_ctx,
            raw_prompt: config.raw_prompt,
            ignore_eos: config.ignore_eos,
            repeat_penalty_millis: config.repeat_penalty_millis,
            json: config.json,
            max_requests: config.max_requests,
            hardware_summary,
            cluster_label: config.cluster,
            recurrent_loops: config.recurrent_loops,
            recurrent_kv_mode: config.recurrent_kv_mode,
        };
        run_standalone(
            &sa_cfg,
            weights_arc.as_ref(),
            recipe_arc.as_ref(),
            &pool,
            openai_listener,
            stdout,
        )
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[jero-engine error] {e}");
            ExitCode::from(10)
        }
    }
}

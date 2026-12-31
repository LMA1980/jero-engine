//! CLI parsing and configuration for `jero-engine`.

use std::os::fd::RawFd;
use std::path::PathBuf;

use jero_core::CoordinationProfile;

use crate::distributed::pipeline::LayerRange;
use crate::memory::MemoryResidencyMode;

use super::error::WorkerError;

fn parse_coord_profile(raw: &str) -> Result<CoordinationProfile, WorkerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "rayon" => Ok(CoordinationProfile::Rayon),
        "spin" => Ok(CoordinationProfile::Spin),
        "futex" => Ok(CoordinationProfile::Futex),
        other => Err(WorkerError::InvalidArguments(format!(
            "invalid coordination profile '{other}'; expected 'rayon', 'spin', or 'futex'"
        ))),
    }
}

fn is_supported_cluster(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "auto" | "x100" | "a100" | "m5" | "m5-all" | "m5-super" | "m5-perf" | "m5-eff"
    )
}

/// Configuration parsed from command-line arguments and daemon environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct WorkerConfig {
    /// Path to Unix Domain Socket for manager communication.
    pub socket_path: Option<PathBuf>,
    /// Pre-connected socket file descriptor (e.g. from supervisor `socketpair`).
    pub socket_fd: Option<RawFd>,
    /// Path to local GGUF or `SafeTensors` model weights file.
    pub model_path: PathBuf,
    /// Optional logical model identifier supplied by supervisor (`--model-id`).
    pub model_id: Option<String>,
    /// Compute cluster target (`auto`, `x100`, `a100`, `m5`, `m5-all`, `m5-super`, `m5-perf`, `m5-eff`).
    pub cluster: String,
    /// Number of worker threads for parallel compute execution.
    pub threads: Option<usize>,
    /// Explicit core pinning or affinity mask (e.g. `8` or `0x00FF`).
    pub affinity: Option<String>,
    /// Multi-core worker pool coordination profile (`rayon`, `spin`, or `futex`).
    pub coord: CoordinationProfile,
    /// Optional operator memlock ceiling override in bytes (`--memlock-limit`).
    pub memlock_limit: Option<u64>,
    /// Enable verbose diagnostic logging.
    pub verbose: bool,
    /// Whether worker acts as socket listener rather than client.
    pub listen: bool,
    /// Memory residency policy (`mlock`, `auto`, or `mmap`).
    pub memory_mode: MemoryResidencyMode,
    /// Skip 28 GiB file-size cap, pre-flight memlock refusal, and `mlock()` calls (`--no-mlock` / `--mmap`).
    pub no_mlock: bool,
    /// Run in standalone in-process mode without control-plane daemon IPC (`--standalone`).
    pub standalone: bool,
    /// Single-prompt text input (`--prompt`).
    pub prompt: Option<String>,
    /// Maximum tokens to generate (`--max-tokens`).
    pub max_tokens: Option<usize>,
    /// Context window capacity in tokens (`--n-ctx`).
    pub n_ctx: Option<usize>,
    /// Bypass chat template formatting (`--raw-prompt`).
    pub raw_prompt: bool,
    /// Suppress early EOS stopping (`--ignore-eos`).
    pub ignore_eos: bool,
    /// Deterministic greedy repetition penalty in milli-units (`1000` = disabled, `--repeat-penalty`).
    pub repeat_penalty_millis: u32,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
    /// Optional OpenAI-compatible HTTP bind address (`--serve-openai <ip:port>`).
    pub serve_openai: Option<String>,
    /// Optional request cap for `--serve-openai` (`--max-requests`).
    pub max_requests: Option<usize>,
    /// Optional RPC stage server bind address (`--rpc-listen <ip:port>`).
    pub rpc_listen: Option<String>,
    /// Optional layer range hosted by `--rpc-listen` (`--layer-range <s..e>`).
    pub layer_range: Option<LayerRange>,
    /// Run in distributed coordinator mode (`--distributed`).
    pub distributed: bool,
    /// Remote peer `host:port` endpoints (`--peer`, repeatable).
    pub peers: Vec<String>,
    /// Optional split index `K` (`0..K` local + `K..N` remote, `--layer-split`).
    pub layer_split: Option<usize>,
    /// Explicit local layer shard range (`--local-layers <s..e>`).
    pub local_layers: Option<LayerRange>,
    /// Dispatch full `0..N` forward pass to `--peer` (`--remote-full`).
    pub remote_full: bool,
    /// CA certificate PEM path (`--tls-ca`).
    pub tls_ca: Option<PathBuf>,
    /// Leaf certificate PEM path (`--tls-cert`).
    pub tls_cert: Option<PathBuf>,
    /// Leaf private key PEM path (`--tls-key`).
    pub tls_key: Option<PathBuf>,
    /// Explicit TLS SNI / SAN override (`--tls-server-name`).
    pub tls_server_name: Option<String>,
    /// Permit plaintext RPC strictly on loopback addresses (`--insecure-loopback`).
    pub insecure_loopback: bool,
    /// Optional recurrent loop override (`1..=4`, `--recurrent-loops`).
    pub recurrent_loops: Option<u32>,
    /// Optional recurrent KV cache mode (`per_loop` or `last_loop`, `--recurrent-kv-mode`).
    pub recurrent_kv_mode: Option<String>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            socket_path: None,
            socket_fd: None,
            model_path: PathBuf::new(),
            model_id: None,
            cluster: "x100".to_owned(),
            threads: None,
            affinity: None,
            coord: CoordinationProfile::Rayon,
            memlock_limit: None,
            verbose: false,
            listen: false,
            memory_mode: MemoryResidencyMode::StrictMlock,
            no_mlock: false,
            standalone: false,
            prompt: None,
            max_tokens: None,
            n_ctx: None,
            raw_prompt: false,
            ignore_eos: false,
            repeat_penalty_millis: 1000,
            json: false,
            serve_openai: None,
            max_requests: None,
            rpc_listen: None,
            layer_range: None,
            distributed: false,
            peers: Vec::new(),
            layer_split: None,
            local_layers: None,
            remote_full: false,
            tls_ca: None,
            tls_cert: None,
            tls_key: None,
            tls_server_name: None,
            insecure_loopback: false,
            recurrent_loops: None,
            recurrent_kv_mode: None,
        }
    }
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, WorkerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(WorkerError::InvalidArguments(format!(
            "invalid boolean value '{other}' for {name}"
        ))),
    }
}

fn non_empty_env<F>(env_lookup: &F, key: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    env_lookup(key)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

impl WorkerConfig {
    /// Returns the effective [`MemoryResidencyMode`], honoring direct `no_mlock: true` construction.
    #[must_use]
    pub const fn effective_memory_mode(&self) -> MemoryResidencyMode {
        if self.no_mlock {
            MemoryResidencyMode::ForceMmap
        } else {
            self.memory_mode
        }
    }

    /// Parses command-line arguments without reading process environment variables.
    ///
    /// Returns `Ok(Some(config))` on successful parse.
    /// Returns `Ok(None)` if `--help` or `--version` was handled (clean exit 0).
    /// Returns `Err(WorkerError::InvalidArguments)` on invalid or missing options.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if required arguments are missing or malformed.
    pub fn parse_args<I>(args: I) -> Result<Option<Self>, WorkerError>
    where
        I: Iterator<Item = String>,
    {
        Self::parse_args_and_env(args, |_| None)
    }

    /// Parses `JERO_ENGINE_*` daemon environment defaults followed by command-line arguments.
    ///
    /// CLI flags always take precedence over environment defaults. When `--model-id` (or
    /// `JERO_ENGINE_MODEL_ID`) is provided without an explicit residency mode or `--memlock-limit`,
    /// defaults to [`MemoryResidencyMode::AutoMmap`] for supervised daemon execution.
    ///
    /// # Errors
    /// Returns [`WorkerError::InvalidArguments`] if any environment value or CLI flag is invalid
    /// or required parameters are missing.
    pub fn parse_args_and_env<I, F>(args: I, env_lookup: F) -> Result<Option<Self>, WorkerError>
    where
        I: Iterator<Item = String>,
        F: Fn(&str) -> Option<String>,
    {
        let raw_args: Vec<String> = args.collect();
        // Handle -h/--help/-V/--version before validating environment variables.
        let mut scan = raw_args.iter().skip(1);
        while let Some(arg) = scan.next() {
            match arg.as_str() {
                "--" => break,
                "-h" | "--help" => {
                    print_usage();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    println!("jero-engine {}", env!("CARGO_PKG_VERSION"));
                    return Ok(None);
                }
                "--socket"
                | "--socket-path"
                | "--socket-fd"
                | "--model"
                | "--weights-path"
                | "--model-id"
                | "--threads"
                | "--memlock-limit"
                | "--cluster"
                | "--affinity"
                | "--coord"
                | "--memory-mode"
                | "--prompt"
                | "--max-tokens"
                | "--n-ctx"
                | "--repeat-penalty"
                | "--serve-openai"
                | "--max-requests"
                | "--rpc-listen"
                | "--layer-range"
                | "--peer"
                | "--layer-split"
                | "--local-layers"
                | "--tls-ca"
                | "--tls-cert"
                | "--tls-key"
                | "--tls-server-name"
                | "--recurrent-loops"
                | "--recurrent-kv-mode" => {
                    let _ = scan.next();
                }
                _ => {}
            }
        }
        let mut args = raw_args.into_iter();
        let mut config = Self::default();
        let mut explicit_memory_mode = false;
        let mut explicit_cluster = false;
        let mut env_memory_mode_set = false;

        // 1. Apply daemon environment defaults before CLI args so flags always override env.
        if let Some(model) = non_empty_env(&env_lookup, "JERO_ENGINE_MODEL") {
            config.model_path = PathBuf::from(model);
        }
        if let Some(sock) = non_empty_env(&env_lookup, "JERO_ENGINE_SOCKET") {
            config.socket_path = Some(PathBuf::from(sock));
        }
        if let Some(fd_str) = non_empty_env(&env_lookup, "JERO_ENGINE_SOCKET_FD") {
            let fd = fd_str.parse::<RawFd>().map_err(|e| {
                WorkerError::InvalidArguments(format!(
                    "invalid JERO_ENGINE_SOCKET_FD '{fd_str}': {e}"
                ))
            })?;
            if fd < 0 {
                return Err(WorkerError::InvalidArguments(
                    "JERO_ENGINE_SOCKET_FD must be non-negative".to_owned(),
                ));
            }
            config.socket_fd = Some(fd);
        }
        if let Some(cluster) = non_empty_env(&env_lookup, "JERO_ENGINE_CLUSTER") {
            let cluster_lower = cluster.to_ascii_lowercase();
            if !is_supported_cluster(&cluster_lower) {
                return Err(WorkerError::InvalidArguments(format!(
                    "unsupported JERO_ENGINE_CLUSTER '{cluster}'; must be 'auto', 'x100', 'a100', 'm5', 'm5-all', 'm5-super', 'm5-perf', or 'm5-eff'"
                )));
            }
            config.cluster = cluster_lower;
            explicit_cluster = true;
        }
        if let Some(threads_str) = non_empty_env(&env_lookup, "JERO_ENGINE_THREADS") {
            let threads = threads_str.parse::<usize>().map_err(|e| {
                WorkerError::InvalidArguments(format!(
                    "invalid JERO_ENGINE_THREADS '{threads_str}': {e}"
                ))
            })?;
            if threads == 0 {
                return Err(WorkerError::InvalidArguments(
                    "JERO_ENGINE_THREADS must be greater than 0".to_owned(),
                ));
            }
            config.threads = Some(threads);
        }
        if let Some(aff) = non_empty_env(&env_lookup, "JERO_ENGINE_AFFINITY") {
            config.affinity = Some(aff);
        }
        if let Some(coord_raw) = non_empty_env(&env_lookup, "JERO_ENGINE_COORD") {
            config.coord = parse_coord_profile(&coord_raw)?;
        }
        if let Some(listen_raw) = non_empty_env(&env_lookup, "JERO_ENGINE_LISTEN") {
            config.listen = parse_env_bool("JERO_ENGINE_LISTEN", &listen_raw)?;
        }
        if let Some(verbose_raw) = non_empty_env(&env_lookup, "JERO_ENGINE_VERBOSE") {
            config.verbose = parse_env_bool("JERO_ENGINE_VERBOSE", &verbose_raw)?;
        }
        if let Some(model_id) = non_empty_env(&env_lookup, "JERO_ENGINE_MODEL_ID") {
            config.model_id = Some(model_id);
        }
        if let Some(limit_str) = non_empty_env(&env_lookup, "JERO_ENGINE_MEMLOCK_LIMIT") {
            let limit = limit_str.parse::<u64>().map_err(|e| {
                WorkerError::InvalidArguments(format!(
                    "invalid JERO_ENGINE_MEMLOCK_LIMIT '{limit_str}': {e}"
                ))
            })?;
            config.memlock_limit = Some(limit);
        }
        if let Some(mode_raw) = non_empty_env(&env_lookup, "JERO_ENGINE_MEMORY_MODE") {
            let mode = MemoryResidencyMode::parse(&mode_raw).ok_or_else(|| {
                WorkerError::InvalidArguments(format!(
                    "invalid JERO_ENGINE_MEMORY_MODE '{mode_raw}'; expected 'mlock', 'auto', or 'mmap'"
                ))
            })?;
            config.memory_mode = mode;
            config.no_mlock = mode == MemoryResidencyMode::ForceMmap;
            explicit_memory_mode = true;
            env_memory_mode_set = true;
        }
        if !env_memory_mode_set {
            for key in ["JERO_ENGINE_NO_MLOCK", "JERO_ENGINE_MMAP"] {
                if let Some(raw) = non_empty_env(&env_lookup, key) {
                    let enabled = parse_env_bool(key, &raw)?;
                    if enabled {
                        config.memory_mode = MemoryResidencyMode::ForceMmap;
                        config.no_mlock = true;
                    }
                    explicit_memory_mode = true;
                }
            }
        }

        // Skip binary name if present
        let _ = args.next();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    print_usage();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    println!("jero-engine {}", env!("CARGO_PKG_VERSION"));
                    return Ok(None);
                }
                "--socket" | "--socket-path" => {
                    let path = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(format!("{arg} requires a path"))
                    })?;
                    if path.trim().is_empty() {
                        return Err(WorkerError::InvalidArguments(format!(
                            "{arg} path cannot be empty"
                        )));
                    }
                    config.socket_path = Some(PathBuf::from(path));
                }
                "--socket-fd" => {
                    let fd_str = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--socket-fd requires an integer fd".to_owned(),
                        )
                    })?;
                    let fd = fd_str.parse::<RawFd>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --socket-fd '{fd_str}': {e}"
                        ))
                    })?;
                    if fd < 0 {
                        return Err(WorkerError::InvalidArguments(
                            "--socket-fd must be non-negative".to_owned(),
                        ));
                    }
                    config.socket_fd = Some(fd);
                }
                "--model" | "--weights-path" => {
                    let path = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(format!("{arg} requires a path"))
                    })?;
                    if path.trim().is_empty() {
                        return Err(WorkerError::InvalidArguments(format!(
                            "{arg} path cannot be empty"
                        )));
                    }
                    config.model_path = PathBuf::from(path);
                }
                "--model-id" => {
                    let id = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--model-id requires an identifier".to_owned(),
                        )
                    })?;
                    if id.trim().is_empty() {
                        return Err(WorkerError::InvalidArguments(
                            "--model-id cannot be empty".to_owned(),
                        ));
                    }
                    config.model_id = Some(id);
                }
                "--threads" => {
                    let threads_str = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--threads requires an integer count".to_owned(),
                        )
                    })?;
                    let threads = threads_str.parse::<usize>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --threads count '{threads_str}': {e}"
                        ))
                    })?;
                    if threads == 0 {
                        return Err(WorkerError::InvalidArguments(
                            "--threads must be greater than 0".to_owned(),
                        ));
                    }
                    config.threads = Some(threads);
                }
                "--memlock-limit" => {
                    let limit_str = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--memlock-limit requires a byte ceiling".to_owned(),
                        )
                    })?;
                    let limit = limit_str.parse::<u64>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --memlock-limit '{limit_str}': {e}"
                        ))
                    })?;
                    config.memlock_limit = Some(limit);
                }
                "--cluster" => {
                    let cluster = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--cluster requires a target (auto, x100, a100, m5, m5-all, m5-super, m5-perf, m5-eff)".to_owned(),
                        )
                    })?;
                    let cluster_lower = cluster.to_ascii_lowercase();
                    if !is_supported_cluster(&cluster_lower) {
                        return Err(WorkerError::InvalidArguments(format!(
                            "unsupported cluster '{cluster}'; must be 'auto', 'x100', 'a100', 'm5', 'm5-all', 'm5-super', 'm5-perf', or 'm5-eff'"
                        )));
                    }
                    config.cluster = cluster_lower;
                    explicit_cluster = true;
                }
                "--affinity" => {
                    let aff = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--affinity requires a core or mask".to_owned(),
                        )
                    })?;
                    if aff.trim().is_empty() {
                        return Err(WorkerError::InvalidArguments(
                            "--affinity cannot be empty".to_owned(),
                        ));
                    }
                    config.affinity = Some(aff);
                }
                "--coord" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--coord requires a profile (rayon, spin, or futex)".to_owned(),
                        )
                    })?;
                    config.coord = parse_coord_profile(&raw)?;
                }
                "--verbose" => {
                    config.verbose = true;
                }
                "--listen" => {
                    config.listen = true;
                }
                "--memory-mode" => {
                    let mode_raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--memory-mode requires a value (mlock, auto, or mmap)".to_owned(),
                        )
                    })?;
                    let mode = MemoryResidencyMode::parse(&mode_raw).ok_or_else(|| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --memory-mode '{mode_raw}'; expected 'mlock', 'auto', or 'mmap'"
                        ))
                    })?;
                    config.memory_mode = mode;
                    config.no_mlock = mode == MemoryResidencyMode::ForceMmap;
                    explicit_memory_mode = true;
                }
                "--daemon" | "--auto-mmap" => {
                    config.memory_mode = MemoryResidencyMode::AutoMmap;
                    config.no_mlock = false;
                    explicit_memory_mode = true;
                }
                "--no-mlock" | "--mmap" => {
                    config.memory_mode = MemoryResidencyMode::ForceMmap;
                    config.no_mlock = true;
                    explicit_memory_mode = true;
                }
                "--mlock" => {
                    config.memory_mode = MemoryResidencyMode::StrictMlock;
                    config.no_mlock = false;
                    explicit_memory_mode = true;
                }
                "--standalone" => {
                    config.standalone = true;
                }
                "--prompt" | "-p" => {
                    config.prompt = Some(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(format!("{arg} requires text"))
                    })?);
                }
                "--max-tokens" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--max-tokens requires a count".to_owned())
                    })?;
                    let val = raw.parse::<usize>().map_err(|e| {
                        WorkerError::InvalidArguments(format!("invalid --max-tokens '{raw}': {e}"))
                    })?;
                    config.max_tokens = Some(val);
                }
                "--n-ctx" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--n-ctx requires a token count".to_owned())
                    })?;
                    let val = raw.parse::<usize>().map_err(|e| {
                        WorkerError::InvalidArguments(format!("invalid --n-ctx '{raw}': {e}"))
                    })?;
                    if val == 0 {
                        return Err(WorkerError::InvalidArguments(
                            "--n-ctx must be greater than 0".to_owned(),
                        ));
                    }
                    config.n_ctx = Some(val);
                }
                "--raw-prompt" => {
                    config.raw_prompt = true;
                }
                "--ignore-eos" => {
                    config.ignore_eos = true;
                }
                "--repeat-penalty" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--repeat-penalty requires a float >= 1.0".to_owned(),
                        )
                    })?;
                    let val = raw.parse::<f32>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --repeat-penalty '{raw}': {e}"
                        ))
                    })?;
                    if !val.is_finite() || val < 1.0 || val > 4.0 {
                        return Err(WorkerError::InvalidArguments(format!(
                            "invalid --repeat-penalty '{raw}'; expected finite value in 1.0..=4.0"
                        )));
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "val is clamped to 1.0..=4.0 so millis fits cleanly in 1000..=4000"
                    )]
                    {
                        config.repeat_penalty_millis = (val * 1000.0).round() as u32;
                    }
                }
                "--json" => {
                    config.json = true;
                }
                "--serve-openai" => {
                    config.serve_openai = Some(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--serve-openai requires <ip:port>".to_owned(),
                        )
                    })?);
                }
                "--max-requests" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--max-requests requires a count".to_owned())
                    })?;
                    let val = raw.parse::<usize>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --max-requests '{raw}': {e}"
                        ))
                    })?;
                    config.max_requests = Some(val);
                }
                "--rpc-listen" => {
                    config.rpc_listen = Some(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--rpc-listen requires <ip:port>".to_owned())
                    })?);
                }
                "--layer-range" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--layer-range requires <start..end>".to_owned(),
                        )
                    })?;
                    let range = raw
                        .parse::<LayerRange>()
                        .map_err(|e| WorkerError::InvalidArguments(e.to_string()))?;
                    config.layer_range = Some(range);
                }
                "--distributed" => {
                    config.distributed = true;
                }
                "--peer" => {
                    let addr = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--peer requires <host:port>".to_owned())
                    })?;
                    config.peers.push(addr);
                }
                "--layer-split" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--layer-split requires K".to_owned())
                    })?;
                    let val = raw.parse::<usize>().map_err(|e| {
                        WorkerError::InvalidArguments(format!("invalid --layer-split '{raw}': {e}"))
                    })?;
                    config.layer_split = Some(val);
                }
                "--local-layers" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--local-layers requires <start..end>".to_owned(),
                        )
                    })?;
                    let range = raw
                        .parse::<LayerRange>()
                        .map_err(|e| WorkerError::InvalidArguments(e.to_string()))?;
                    config.local_layers = Some(range);
                }
                "--remote-full" => {
                    config.remote_full = true;
                }
                "--tls-ca" => {
                    config.tls_ca = Some(PathBuf::from(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--tls-ca requires a PEM path".to_owned())
                    })?));
                }
                "--tls-cert" => {
                    config.tls_cert = Some(PathBuf::from(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--tls-cert requires a PEM path".to_owned())
                    })?));
                }
                "--tls-key" => {
                    config.tls_key = Some(PathBuf::from(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments("--tls-key requires a PEM path".to_owned())
                    })?));
                }
                "--tls-server-name" => {
                    config.tls_server_name = Some(args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--tls-server-name requires a hostname or IP".to_owned(),
                        )
                    })?);
                }
                "--insecure-loopback" => {
                    config.insecure_loopback = true;
                }
                "--recurrent-loops" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--recurrent-loops requires an integer in 1..=4".to_owned(),
                        )
                    })?;
                    let val = raw.parse::<u32>().map_err(|e| {
                        WorkerError::InvalidArguments(format!(
                            "invalid --recurrent-loops '{raw}': {e}"
                        ))
                    })?;
                    if !(1..=4).contains(&val) {
                        return Err(WorkerError::InvalidArguments(format!(
                            "invalid --recurrent-loops '{val}'; expected 1..=4"
                        )));
                    }
                    config.recurrent_loops = Some(val);
                }
                "--recurrent-kv-mode" => {
                    let raw = args.next().ok_or_else(|| {
                        WorkerError::InvalidArguments(
                            "--recurrent-kv-mode requires 'per_loop' or 'last_loop'".to_owned(),
                        )
                    })?;
                    let mode = raw.trim().to_ascii_lowercase();
                    if !matches!(mode.as_str(), "per_loop" | "last_loop") {
                        return Err(WorkerError::InvalidArguments(format!(
                            "invalid --recurrent-kv-mode '{raw}'; expected 'per_loop' or 'last_loop'"
                        )));
                    }
                    config.recurrent_kv_mode = Some(mode);
                }
                unknown => {
                    return Err(WorkerError::InvalidArguments(format!(
                        "unknown option '{unknown}'"
                    )));
                }
            }
        }

        let non_uds_mode = config.standalone || config.rpc_listen.is_some() || config.distributed;
        if non_uds_mode && !explicit_cluster {
            config.cluster = "auto".to_owned();
        }
        if non_uds_mode && !explicit_memory_mode && config.memlock_limit.is_none() {
            config.memory_mode = MemoryResidencyMode::AutoMmap;
            config.no_mlock = false;
        }

        // Supervised daemon workers spawned with --model-id (and no explicit memlock cap)
        // default to adaptive zero-copy mmap overflow while preserving strict exit 11 for bare CLI.
        if !explicit_memory_mode && config.model_id.is_some() && config.memlock_limit.is_none() {
            config.memory_mode = MemoryResidencyMode::AutoMmap;
            config.no_mlock = false;
        }

        // Validate required parameters
        if config.model_path.as_os_str().is_empty() {
            return Err(WorkerError::InvalidArguments(
                "missing required argument --model <path>".to_owned(),
            ));
        }

        if !non_uds_mode && config.socket_path.is_none() && config.socket_fd.is_none() {
            return Err(WorkerError::InvalidArguments(
                "either --socket <path>, --socket-fd <fd>, --standalone, --rpc-listen, or --distributed is required".to_owned(),
            ));
        }

        Ok(Some(config))
    }
}

/// Prints CLI usage help.
pub fn print_usage() {
    println!(
        r"jero-engine: Isolated compute worker binary for the SpacemiT K3 platform.

USAGE:
    jero-engine --model <path> (--socket <path> | --socket-fd <fd> | --standalone | --rpc-listen <ip:port> | --distributed) [OPTIONS]

REQUIRED (or via JERO_ENGINE_MODEL and JERO_ENGINE_SOCKET / JERO_ENGINE_SOCKET_FD):
    --model <path>                  Path to local GGUF or SafeTensors model weights file
    --socket <path>                 Unix domain socket control endpoint
    --socket-fd <fd>                Pre-connected socket file descriptor (alternative to --socket)

OPTIONS:
    --model-id <id>                 Logical model identifier (enables auto-mmap unless overridden)
    --cluster <auto|x100|a100|m5*>  Target compute cluster [default: x100 / auto in standalone]
    --threads <count>               Number of compute threads
    --affinity <core|mask>          Explicit core pinning (e.g. 8, 0x003F, 0-5, 0xFF00)
    --coord <rayon|spin|futex>      Worker pool coordination profile [default: rayon]
    --recurrent-loops <1..=4>       Recurrent loop count override for dory/dory2 models
    --recurrent-kv-mode <mode>      Recurrent KV mode: per_loop or last_loop
    --standalone                    Run in-process without control-plane daemon IPC
    --prompt <text>                 Single-prompt text input
    --max-tokens <count>            Maximum generated tokens
    --n-ctx <tokens>                Context window capacity
    --raw-prompt                    Bypass chat template formatting
    --ignore-eos                    Suppress early EOS stopping
    --repeat-penalty <float>        Deterministic greedy repetition penalty (1.0..=4.0) [default: 1.0]
    --json                          Emit structured JSON output
    --serve-openai <ip:port>        Serve OpenAI-compatible HTTP endpoint
    --max-requests <count>          Optional request cap for --serve-openai
    --rpc-listen <ip:port>          Start distributed RPC stage server
    --layer-range <start..end>      Layer shard range for --rpc-listen
    --distributed                   Run in distributed coordinator mode
    --peer <host:port>              Remote peer RPC endpoint (repeatable)
    --layer-split <K>               Split index K (0..K local, K..N remote)
    --local-layers <start..end>     Explicit local layer shard range
    --remote-full                   Dispatch full forward pass to --peer
    --tls-ca <path>                 CA certificate PEM path for mTLS RPC
    --tls-cert <path>               Leaf certificate PEM path for mTLS RPC
    --tls-key <path>                Leaf private key PEM path for mTLS RPC
    --tls-server-name <name>        Explicit TLS SNI / SAN override
    --insecure-loopback             Permit plaintext RPC strictly on loopback addresses
    --memlock-limit <bytes>         Operator memlock ceiling override (bounded by 28 GiB)
    --listen                        Listen on socket rather than connecting to supervisor
    --daemon, --auto-mmap           Adaptive residency: mlock when fitting, else zero-copy mmap
    --memory-mode <mlock|auto|mmap> Explicit residency mode [default: mlock]
    --mlock                         Force strict fail-closed mlock mode (ADR-037)
    --no-mlock, --mmap              Force zero-copy shared mmap demand-paged mode
    --verbose                       Enable verbose diagnostic output
    -h, --help                      Print help information
    -V, --version                   Print version information

ENVIRONMENT:
    JERO_ENGINE_MODEL               Default value for --model
    JERO_ENGINE_SOCKET              Default value for --socket
    JERO_ENGINE_SOCKET_FD           Default value for --socket-fd
    JERO_ENGINE_MODEL_ID            Default value for --model-id
    JERO_ENGINE_CLUSTER             Default value for --cluster
    JERO_ENGINE_THREADS             Default value for --threads
    JERO_ENGINE_AFFINITY            Default value for --affinity
    JERO_ENGINE_COORD               Default value for --coord (rayon|spin|futex)
    JERO_ENGINE_MEMLOCK_LIMIT       Default value for --memlock-limit
    JERO_ENGINE_LISTEN              Default value for --listen (1/true/yes/on)
    JERO_ENGINE_VERBOSE             Default value for --verbose (1/true/yes/on)
    JERO_ENGINE_MEMORY_MODE         Default value for --memory-mode (mlock|auto|mmap)
    JERO_ENGINE_NO_MLOCK            Default value for --no-mlock (1/true/yes/on)
    JERO_ENGINE_MMAP                Default value for --mmap (1/true/yes/on)

EXIT CODES:
    0    Success (graceful shutdown, SIGINT/SIGTERM, EOF, --help, --version)
    2    Invalid CLI arguments
    10   CapabilityMismatch (unsupported cluster, A100 requested on non-A100 host, exclusive file lock)
    11   InsufficientLockableMemory (memory footprint exceeds 28 GiB or mlock failure)
    12   ResourceExhausted (model file not found, empty file, or context exceeded)
    13   ProtocolError (framing or protocol violation, UDS communication error)
"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_help_and_version() {
        let help_args = vec!["jero-engine".to_owned(), "--help".to_owned()];
        assert_eq!(
            WorkerConfig::parse_args(help_args.into_iter()).unwrap(),
            None
        );

        let ver_args = vec!["jero-engine".to_owned(), "-V".to_owned()];
        assert_eq!(
            WorkerConfig::parse_args(ver_args.into_iter()).unwrap(),
            None
        );
    }

    #[test]
    fn test_coord_and_repeat_penalty_defaults_and_overrides() {
        let base_args = vec![
            "jero-engine".to_owned(),
            "--model".to_owned(),
            "/tmp/m.gguf".to_owned(),
            "--standalone".to_owned(),
        ];
        let cfg = WorkerConfig::parse_args(base_args.into_iter())
            .unwrap()
            .unwrap();
        assert_eq!(cfg.coord, CoordinationProfile::Rayon);
        assert_eq!(cfg.repeat_penalty_millis, 1000);

        let override_args = vec![
            "jero-engine".to_owned(),
            "--model".to_owned(),
            "/tmp/m.gguf".to_owned(),
            "--standalone".to_owned(),
            "--coord".to_owned(),
            "spin".to_owned(),
            "--repeat-penalty".to_owned(),
            "1.15".to_owned(),
        ];
        let cfg2 = WorkerConfig::parse_args(override_args.into_iter())
            .unwrap()
            .unwrap();
        assert_eq!(cfg2.coord, CoordinationProfile::Spin);
        assert_eq!(cfg2.repeat_penalty_millis, 1150);

        let env_cfg = WorkerConfig::parse_args_and_env(
            vec![
                "jero-engine".to_owned(),
                "--model".to_owned(),
                "/tmp/m.gguf".to_owned(),
                "--standalone".to_owned(),
            ]
            .into_iter(),
            |k| (k == "JERO_ENGINE_COORD").then(|| "futex".to_owned()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(env_cfg.coord, CoordinationProfile::Futex);

        let bad_penalty = WorkerConfig::parse_args(
            vec![
                "jero-engine".to_owned(),
                "--model".to_owned(),
                "/tmp/m.gguf".to_owned(),
                "--standalone".to_owned(),
                "--repeat-penalty".to_owned(),
                "0.5".to_owned(),
            ]
            .into_iter(),
        );
        assert!(bad_penalty.is_err());
    }

    #[test]
    fn test_missing_required_args() {
        // Missing --model
        let args = vec![
            "jero-engine".to_owned(),
            "--socket".to_owned(),
            "/tmp/test.sock".to_owned(),
        ];
        assert!(WorkerConfig::parse_args(args.into_iter()).is_err());

        // Missing --socket and --socket-fd
        let args = vec![
            "jero-engine".to_owned(),
            "--model".to_owned(),
            "/tmp/model.gguf".to_owned(),
        ];
        assert!(WorkerConfig::parse_args(args.into_iter()).is_err());
    }

    #[test]
    fn test_valid_args() {
        let args = vec![
            "jero-engine".to_owned(),
            "--socket".to_owned(),
            "/tmp/test.sock".to_owned(),
            "--model".to_owned(),
            "/models/test.gguf".to_owned(),
            "--cluster".to_owned(),
            "x100".to_owned(),
            "--affinity".to_owned(),
            "2".to_owned(),
            "--verbose".to_owned(),
        ];
        let cfg = WorkerConfig::parse_args(args.into_iter()).unwrap().unwrap();
        assert_eq!(cfg.socket_path.unwrap(), PathBuf::from("/tmp/test.sock"));
        assert_eq!(cfg.model_path, PathBuf::from("/models/test.gguf"));
        assert_eq!(cfg.cluster, "x100");
        assert_eq!(cfg.affinity.as_deref(), Some("2"));
        assert!(cfg.verbose);
    }

    #[test]
    fn test_invalid_cluster() {
        let args = vec![
            "jero-engine".to_owned(),
            "--socket".to_owned(),
            "/tmp/test.sock".to_owned(),
            "--model".to_owned(),
            "/models/test.gguf".to_owned(),
            "--cluster".to_owned(),
            "gpu99".to_owned(),
        ];
        assert!(WorkerConfig::parse_args(args.into_iter()).is_err());
    }

    #[test]
    fn test_no_mlock_and_mmap_flags() {
        for flag in ["--no-mlock", "--mmap"] {
            let args = vec![
                "jero-engine".to_owned(),
                "--socket".to_owned(),
                "/tmp/test.sock".to_owned(),
                "--model".to_owned(),
                "/models/test.gguf".to_owned(),
                flag.to_owned(),
            ];
            let cfg = WorkerConfig::parse_args(args.into_iter()).unwrap().unwrap();
            assert!(cfg.no_mlock, "flag {flag} must enable no_mlock");
            assert_eq!(cfg.effective_memory_mode(), MemoryResidencyMode::ForceMmap);
        }
    }

    #[test]
    fn test_parse_args_and_env_daemon_defaults_and_overrides() {
        use std::collections::HashMap;

        let mut env_map = HashMap::new();
        env_map.insert("JERO_ENGINE_MODEL", "/var/lib/jero-runner/model.gguf");
        env_map.insert("JERO_ENGINE_SOCKET", "/run/jero-runner/engine.sock");
        env_map.insert("JERO_ENGINE_CLUSTER", "x100");
        env_map.insert("JERO_ENGINE_THREADS", "4");
        env_map.insert("JERO_ENGINE_LISTEN", "1");
        env_map.insert("JERO_ENGINE_MEMORY_MODE", "auto");
        env_map.insert("JERO_ENGINE_VERBOSE", "true");

        // Zero CLI args driven solely by environment variables (systemd engine.env pattern).
        let args = vec!["jero-engine".to_owned()];
        let cfg = WorkerConfig::parse_args_and_env(args.into_iter(), |k| {
            env_map.get(k).map(|v| (*v).to_owned())
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            cfg.model_path,
            PathBuf::from("/var/lib/jero-runner/model.gguf")
        );
        assert_eq!(
            cfg.socket_path,
            Some(PathBuf::from("/run/jero-runner/engine.sock"))
        );
        assert_eq!(cfg.threads, Some(4));
        assert!(cfg.listen);
        assert!(cfg.verbose);
        assert!(!cfg.no_mlock);
        assert_eq!(cfg.effective_memory_mode(), MemoryResidencyMode::AutoMmap);

        // CLI flag overrides env default.
        let override_args = vec![
            "jero-engine".to_owned(),
            "--mlock".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
        ];
        let cfg_override = WorkerConfig::parse_args_and_env(override_args.into_iter(), |k| {
            env_map.get(k).map(|v| (*v).to_owned())
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            cfg_override.effective_memory_mode(),
            MemoryResidencyMode::StrictMlock
        );
        assert_eq!(cfg_override.threads, Some(2));

        // --daemon and --auto-mmap select AutoMmap explicitly.
        for flag in ["--daemon", "--auto-mmap"] {
            let daemon_args = vec![
                "jero-engine".to_owned(),
                "--model".to_owned(),
                "/tmp/m.gguf".to_owned(),
                "--socket".to_owned(),
                "/tmp/s.sock".to_owned(),
                flag.to_owned(),
            ];
            let cfg_d = WorkerConfig::parse_args(daemon_args.into_iter())
                .unwrap()
                .unwrap();
            assert_eq!(cfg_d.effective_memory_mode(), MemoryResidencyMode::AutoMmap);
        }

        // Invalid JERO_ENGINE_MEMORY_MODE fails with InvalidArguments.
        let mut bad_env = env_map;
        bad_env.insert("JERO_ENGINE_MEMORY_MODE", "turbo");
        let err =
            WorkerConfig::parse_args_and_env(vec!["jero-engine".to_owned()].into_iter(), |k| {
                bad_env.get(k).map(|v| (*v).to_owned())
            })
            .unwrap_err();
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn test_supervised_model_id_defaults_to_auto_mmap() {
        let supervised_args = vec![
            "jero-engine".to_owned(),
            "--model".to_owned(),
            "/tmp/m.gguf".to_owned(),
            "--socket".to_owned(),
            "/tmp/s.sock".to_owned(),
            "--model-id".to_owned(),
            "oversized-model".to_owned(),
        ];
        let cfg = WorkerConfig::parse_args(supervised_args.into_iter())
            .unwrap()
            .unwrap();
        assert_eq!(cfg.model_id.as_deref(), Some("oversized-model"));
        assert_eq!(cfg.effective_memory_mode(), MemoryResidencyMode::AutoMmap);

        // Explicit --memlock-limit keeps StrictMlock unless overridden.
        let capped_args = vec![
            "jero-engine".to_owned(),
            "--model".to_owned(),
            "/tmp/m.gguf".to_owned(),
            "--socket".to_owned(),
            "/tmp/s.sock".to_owned(),
            "--model-id".to_owned(),
            "capped-model".to_owned(),
            "--memlock-limit".to_owned(),
            "1048576".to_owned(),
        ];
        let cfg_capped = WorkerConfig::parse_args(capped_args.into_iter())
            .unwrap()
            .unwrap();
        assert_eq!(cfg_capped.memlock_limit, Some(1_048_576));
        assert_eq!(
            cfg_capped.effective_memory_mode(),
            MemoryResidencyMode::StrictMlock
        );
    }
}

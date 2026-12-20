//! CLI parsing and configuration for `jero-engine`.

use std::os::fd::RawFd;
use std::path::PathBuf;

use crate::memory::MemoryResidencyMode;

use super::error::WorkerError;

/// Configuration parsed from command-line arguments and daemon environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerConfig {
    /// Path to Unix Domain Socket for manager communication.
    pub socket_path: Option<PathBuf>,
    /// Pre-connected socket file descriptor (e.g. from supervisor `socketpair`).
    pub socket_fd: Option<RawFd>,
    /// Path to local GGUF or `SafeTensors` model weights file.
    pub model_path: PathBuf,
    /// Optional logical model identifier supplied by supervisor (`--model-id`).
    pub model_id: Option<String>,
    /// Compute cluster target (`x100` or `a100`).
    pub cluster: String,
    /// Number of worker threads for parallel compute execution.
    pub threads: Option<usize>,
    /// Explicit core pinning or affinity mask (e.g. `8` or `0x00FF`).
    pub affinity: Option<String>,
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
            memlock_limit: None,
            verbose: false,
            listen: false,
            memory_mode: MemoryResidencyMode::StrictMlock,
            no_mlock: false,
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
    pub fn parse_args_and_env<I, F>(mut args: I, env_lookup: F) -> Result<Option<Self>, WorkerError>
    where
        I: Iterator<Item = String>,
        F: Fn(&str) -> Option<String>,
    {
        let mut config = Self::default();
        let mut explicit_memory_mode = false;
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
            if cluster_lower != "x100" && cluster_lower != "a100" {
                return Err(WorkerError::InvalidArguments(format!(
                    "unsupported JERO_ENGINE_CLUSTER '{cluster}'; must be 'x100' or 'a100'"
                )));
            }
            config.cluster = cluster_lower;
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
                            "--cluster requires a target (x100 or a100)".to_owned(),
                        )
                    })?;
                    let cluster_lower = cluster.to_ascii_lowercase();
                    if cluster_lower != "x100" && cluster_lower != "a100" {
                        return Err(WorkerError::InvalidArguments(format!(
                            "unsupported cluster '{cluster}'; must be 'x100' or 'a100'"
                        )));
                    }
                    config.cluster = cluster_lower;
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
                unknown => {
                    return Err(WorkerError::InvalidArguments(format!(
                        "unknown option '{unknown}'"
                    )));
                }
            }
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

        if config.socket_path.is_none() && config.socket_fd.is_none() {
            return Err(WorkerError::InvalidArguments(
                "either --socket <path> or --socket-fd <fd> is required".to_owned(),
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
    jero-engine --model <path> (--socket <path> | --socket-fd <fd>) [OPTIONS]

REQUIRED (or via JERO_ENGINE_MODEL and JERO_ENGINE_SOCKET / JERO_ENGINE_SOCKET_FD):
    --model <path>                  Path to local GGUF or SafeTensors model weights file
    --socket <path>                 Unix domain socket control endpoint
    --socket-fd <fd>                Pre-connected socket file descriptor (alternative to --socket)

OPTIONS:
    --model-id <id>                 Logical model identifier (enables auto-mmap unless overridden)
    --cluster <x100|a100>           Target compute cluster [default: x100]
    --threads <count>               Number of compute threads (max 6 on x100, max 8 on a100)
    --affinity <core|mask>          Explicit core pinning (e.g. 8, 0x003F, 0-5, 0xFF00)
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

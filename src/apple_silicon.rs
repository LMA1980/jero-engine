//! Apple M5 / M5 Pro / M5 Max / M5 Ultra silicon discovery, core-tier scheduling, and Darwin thread policy.
//!
//! Self-contained topology and ISA discovery using macOS `sysctlbyname` and `rdsvl` so
//! `jero-engine` builds independently against `jero-kernels-rvv` `main` while exposing
//! `Super`, `Performance`, and `Efficiency` core tiers (`CPUFAMILY_ARM_HIDRA` and
//! `CPUFAMILY_ARM_SOTRA`) plus `pthread_set_qos_class_self_np` and Mach `THREAD_AFFINITY_POLICY`
//! L2 cluster tagging.

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
use std::sync::OnceLock;

use jero_core::K3Error;
use serde::{Deserialize, Serialize};

/// Apple M5 (`Hidra`) `hw.cpufamily` value (unsigned 32-bit).
pub const CPUFAMILY_ARM_HIDRA: u32 = 0x1d5a_87e8;

/// Apple M5 Pro / M5 Max / M5 Ultra (`Sotra`) `hw.cpufamily` value (unsigned 32-bit; negative as `i32`).
pub const CPUFAMILY_ARM_SOTRA: u32 = 0xf76c_5b1a;

/// Darwin `hw.cpusubfamily` for high-speed tier configurations (`M5 Pro`).
pub const CPUSUBFAMILY_ARM_HS: u32 = 4;

/// Darwin `hw.cpusubfamily` for high-core/high-density configurations (`M5 Max`).
pub const CPUSUBFAMILY_ARM_HC_HD: u32 = 5;

/// Darwin `hw.cpusubfamily` for `UltraFusion` multi-die configurations (`M5 Ultra`).
pub const CPUSUBFAMILY_ARM_HA: u32 = 6;

/// Darwin `QoS` class constant: `QOS_CLASS_USER_INTERACTIVE`.
pub const QOS_CLASS_USER_INTERACTIVE_RAW: u32 = 0x21;

/// Darwin `QoS` class constant: `QOS_CLASS_USER_INITIATED`.
pub const QOS_CLASS_USER_INITIATED_RAW: u32 = 0x19;

/// Darwin `QoS` class constant: `QOS_CLASS_UTILITY`.
pub const QOS_CLASS_UTILITY_RAW: u32 = 0x11;

/// Mach `THREAD_AFFINITY_POLICY` flavor constant.
pub const MACH_THREAD_AFFINITY_POLICY: u32 = 4;

/// Supported Apple M5 family silicon variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppleSiliconVariant {
    /// Base Apple M5 (`CPUFAMILY_ARM_HIDRA`, `Super` + `Efficiency` tiers).
    M5,
    /// Apple M5 Pro (`CPUFAMILY_ARM_SOTRA`, `Super` + `Performance` tiers).
    M5Pro,
    /// Apple M5 Max (`CPUFAMILY_ARM_SOTRA`, `Super` + `Performance` tiers, higher core count).
    M5Max,
    /// Apple M5 Ultra (`CPUFAMILY_ARM_SOTRA` `UltraFusion`, `Super` + `Performance` tiers, up to 36 cores).
    M5Ultra,
}

impl AppleSiliconVariant {
    /// Canonical lowercase identifier (`"m5"`, `"m5-pro"`, `"m5-max"`, `"m5-ultra"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M5 => "m5",
            Self::M5Pro => "m5-pro",
            Self::M5Max => "m5-max",
            Self::M5Ultra => "m5-ultra",
        }
    }

    /// Parses a variant name from simulation overrides (`"m5"`, `"m5-pro"`, `"m5-max"`, `"m5-ultra"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "m5" => Some(Self::M5),
            "m5-pro" | "m5pro" | "m5_pro" => Some(Self::M5Pro),
            "m5-max" | "m5max" | "m5_max" => Some(Self::M5Max),
            "m5-ultra" | "m5ultra" | "m5_ultra" => Some(Self::M5Ultra),
            _ => None,
        }
    }
}

/// Core performance tier exposed by macOS `hw.perflevelN.name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppleCoreTierKind {
    /// Highest single-thread IPC and matrix cluster (`perflevel0` `"Super"` on M5 family).
    Super,
    /// Secondary high-throughput tier (`"Performance"` on M5 Pro / M5 Max).
    Performance,
    /// High-efficiency background tier (`"Efficiency"` on base M5).
    Efficiency,
}

impl AppleCoreTierKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Super => "super",
            Self::Performance => "performance",
            Self::Efficiency => "efficiency",
        }
    }

    /// Classifies a `hw.perflevelN.name` string into a tier kind.
    #[must_use]
    pub fn from_perflevel_name(name: &str, level_index: u32, variant: AppleSiliconVariant) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        if lower.contains("super") {
            Self::Super
        } else if lower.contains("effic") {
            Self::Efficiency
        } else if lower.contains("perf") {
            Self::Performance
        } else if level_index == 0 {
            Self::Super
        } else {
            match variant {
                AppleSiliconVariant::M5 => Self::Efficiency,
                AppleSiliconVariant::M5Pro
                | AppleSiliconVariant::M5Max
                | AppleSiliconVariant::M5Ultra => Self::Performance,
            }
        }
    }
}

/// Per-tier hardware topology discovered from `hw.perflevelN.*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplePerfLevel {
    /// Zero-based Darwin perf-level index (`0` = highest performance).
    pub index: u32,
    /// Human-readable tier name reported by macOS (`"Super"`, `"Performance"`, `"Efficiency"`).
    pub name: String,
    /// Normalized core tier kind.
    pub tier: AppleCoreTierKind,
    /// Physical CPU count in this tier.
    pub physical_cpus: usize,
    /// Cores sharing one L2 cache slice.
    pub cpus_per_l2: usize,
    /// Per-core L1 data cache size in bytes.
    pub l1d_bytes: usize,
    /// Shared L2 cache size per slice in bytes.
    pub l2_bytes: usize,
}

/// Apple M5 family cluster presets selectable via `--cluster`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppleClusterPreset {
    /// Span all physical cores across available tiers (`m5` / `m5-all`).
    M5All,
    /// Restrict execution to `Super` cores (`m5-super`).
    M5Super,
    /// Restrict execution to `Performance` cores (`m5-perf`; M5 Pro / M5 Max only).
    M5Perf,
    /// Restrict execution to `Efficiency` cores (`m5-eff`; base M5 only).
    M5Eff,
}

impl AppleClusterPreset {
    /// Parses a cluster flag into an [`AppleClusterPreset`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "m5" | "m5-all" => Some(Self::M5All),
            "m5-super" => Some(Self::M5Super),
            "m5-perf" => Some(Self::M5Perf),
            "m5-eff" => Some(Self::M5Eff),
            _ => None,
        }
    }

    /// Returns the canonical lowercase cluster preset label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M5All => "m5-all",
            Self::M5Super => "m5-super",
            Self::M5Perf => "m5-perf",
            Self::M5Eff => "m5-eff",
        }
    }
}

/// Darwin thread `QoS` hint applied to worker pool threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppleQosClass {
    /// Highest interactive scheduling priority (targets `Super` / `Performance` cores).
    UserInteractive,
    /// Standard foreground compute priority.
    UserInitiated,
    /// Background efficiency priority (targets `Efficiency` cores on base M5).
    Utility,
}

impl AppleQosClass {
    /// Returns the raw Darwin `qos_class_t` integer constant.
    #[must_use]
    pub const fn raw_darwin(self) -> u32 {
        match self {
            Self::UserInteractive => QOS_CLASS_USER_INTERACTIVE_RAW,
            Self::UserInitiated => QOS_CLASS_USER_INITIATED_RAW,
            Self::Utility => QOS_CLASS_UTILITY_RAW,
        }
    }
}

/// Complete Apple Silicon topology and ISA capability snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct AppleSiliconProfile {
    /// Recognized M5-family variant, or `None` on non-M5 / non-macOS hosts.
    pub variant: Option<AppleSiliconVariant>,
    /// Raw `machdep.cpu.brand_string`.
    pub brand_string: String,
    /// Unsigned `hw.cpufamily` value decoded via native-endian `u32::from_ne_bytes`.
    pub cpufamily: u32,
    /// Unsigned `hw.cpusubfamily` value.
    pub cpusubfamily: u32,
    /// Total logical/physical CPU count reported by `hw.ncpu`.
    pub total_cpus: usize,
    /// L1/coherency cache line size in bytes (`128` on Apple Silicon).
    pub cacheline_bytes: usize,
    /// Enumerated performance levels (`perflevel0`, `perflevel1`, ...).
    pub perf_levels: Vec<ApplePerfLevel>,
    /// `FEAT_DotProd` (`SDOT`) availability.
    pub has_dotprod: bool,
    /// `FEAT_I8MM` (`SMMLA`) availability.
    pub has_i8mm: bool,
    /// `FEAT_FP16` availability.
    pub has_fp16: bool,
    /// `FEAT_BF16` availability.
    pub has_bf16: bool,
    /// `FEAT_SME2` availability.
    pub has_sme2: bool,
    /// Streaming vector length (`SVL`) in bytes (`64` on M5/Pro/Max).
    pub sme_svl_bytes: usize,
}

/// Resolved Apple Silicon worker thread scheduling plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAppleCluster {
    /// Selected preset.
    pub preset: AppleClusterPreset,
    /// Number of worker threads.
    pub threads: usize,
    /// Assigned logical indices (`0..threads`).
    pub assigned_cores: Vec<usize>,
    /// Darwin `QoS` class applied per worker thread.
    pub qos: AppleQosClass,
    /// Mach `THREAD_AFFINITY_POLICY` L2 cache-sharing group tags (`len == threads`).
    pub l2_affinity_tags: Vec<u32>,
    /// Total physical cores available inside the selected tier(s).
    pub tier_capacity: usize,
}

impl AppleSiliconProfile {
    /// Builds a deterministic simulated profile for testing across platforms.
    #[must_use]
    pub fn simulated(variant: AppleSiliconVariant) -> Self {
        let (
            brand,
            cpufamily,
            cpusubfamily,
            total_cpus,
            super_cpus,
            other_tier,
            other_name,
            other_cpus,
            other_per_l2,
            other_l2,
        ) = match variant {
            AppleSiliconVariant::M5 => (
                "Apple M5 (simulated)",
                CPUFAMILY_ARM_HIDRA,
                CPUSUBFAMILY_ARM_HS,
                10,
                4,
                AppleCoreTierKind::Efficiency,
                "Efficiency",
                6,
                6,
                4_194_304,
            ),
            AppleSiliconVariant::M5Pro => (
                "Apple M5 Pro (simulated)",
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HS,
                15,
                5,
                AppleCoreTierKind::Performance,
                "Performance",
                10,
                5,
                8_388_608,
            ),
            AppleSiliconVariant::M5Max => (
                "Apple M5 Max (simulated)",
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HC_HD,
                18,
                6,
                AppleCoreTierKind::Performance,
                "Performance",
                12,
                6,
                8_388_608,
            ),
            AppleSiliconVariant::M5Ultra => (
                "Apple M5 Ultra (simulated)",
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HA,
                36,
                12,
                AppleCoreTierKind::Performance,
                "Performance",
                24,
                6,
                8_388_608,
            ),
        };
        Self {
            variant: Some(variant),
            brand_string: brand.to_owned(),
            cpufamily,
            cpusubfamily,
            total_cpus,
            cacheline_bytes: 128,
            perf_levels: vec![
                ApplePerfLevel {
                    index: 0,
                    name: "Super".to_owned(),
                    tier: AppleCoreTierKind::Super,
                    physical_cpus: super_cpus,
                    cpus_per_l2: super_cpus.min(6),
                    l1d_bytes: 131_072,
                    l2_bytes: 16_777_216,
                },
                ApplePerfLevel {
                    index: 1,
                    name: other_name.to_owned(),
                    tier: other_tier,
                    physical_cpus: other_cpus,
                    cpus_per_l2: other_per_l2,
                    l1d_bytes: 65_536,
                    l2_bytes: other_l2,
                },
            ],
            has_dotprod: true,
            has_i8mm: true,
            has_fp16: true,
            has_bf16: true,
            has_sme2: true,
            sme_svl_bytes: 64,
        }
    }

    /// Decodes a simulated profile from `JERO_SIMULATE_APPLE_SILICON` if set and valid.
    #[must_use]
    pub fn from_simulation_env() -> Option<Self> {
        let raw = std::env::var("JERO_SIMULATE_APPLE_SILICON").ok()?;
        let variant = AppleSiliconVariant::parse(&raw)?;
        Some(Self::simulated(variant))
    }

    /// Detects the active Apple Silicon profile (honoring `JERO_SIMULATE_APPLE_SILICON` first).
    #[must_use]
    pub fn detect_host() -> Option<Self> {
        if let Some(sim) = Self::from_simulation_env() {
            return Some(sim);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
        {
            static HOST: OnceLock<Option<AppleSiliconProfile>> = OnceLock::new();
            HOST.get_or_init(detect_macos_host_profile).clone()
        }
        #[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
        {
            None
        }
    }

    /// Classifies raw Darwin `hw.cpufamily` (unsigned `u32`), `hw.cpusubfamily`, brand string,
    /// and CPU count into an [`AppleSiliconVariant`].
    #[must_use]
    pub fn classify_variant(
        cpufamily: u32,
        cpusubfamily: u32,
        brand_string: &str,
        total_cpus: usize,
    ) -> Option<AppleSiliconVariant> {
        let lower = brand_string.to_ascii_lowercase();
        let is_m5_brand = lower.contains("apple m5");
        if cpufamily == CPUFAMILY_ARM_SOTRA || is_m5_brand {
            if lower.contains("ultra") {
                return Some(AppleSiliconVariant::M5Ultra);
            }
            if lower.contains("max") {
                return Some(AppleSiliconVariant::M5Max);
            }
            if lower.contains("pro") {
                return Some(AppleSiliconVariant::M5Pro);
            }
        }
        if cpufamily == CPUFAMILY_ARM_HIDRA {
            return Some(AppleSiliconVariant::M5);
        }
        if cpufamily == CPUFAMILY_ARM_SOTRA {
            if cpusubfamily == CPUSUBFAMILY_ARM_HA || total_cpus > 18 {
                return Some(AppleSiliconVariant::M5Ultra);
            }
            if cpusubfamily == CPUSUBFAMILY_ARM_HC_HD {
                return Some(AppleSiliconVariant::M5Max);
            }
            return Some(AppleSiliconVariant::M5Pro);
        }
        if is_m5_brand {
            return Some(AppleSiliconVariant::M5);
        }
        None
    }

    /// Short human-readable hardware summary for JSON diagnostics and RPC handshakes.
    #[must_use]
    pub fn summary(&self) -> String {
        let var = self.variant.map_or("unknown", AppleSiliconVariant::as_str);
        format!(
            "{} ({var}, {} cores, sme2={}, svl={}B)",
            self.brand_string, self.total_cpus, self.has_sme2, self.sme_svl_bytes
        )
    }

    /// Returns the total physical CPU count in the specified tier, if present on this silicon.
    #[must_use]
    pub fn tier_cpu_count(&self, tier: AppleCoreTierKind) -> usize {
        self.perf_levels
            .iter()
            .filter(|lvl| lvl.tier == tier)
            .map(|lvl| lvl.physical_cpus)
            .sum()
    }
}

/// Resolves thread count, Darwin `QoS` class, and Mach L2 cache-group affinity tags for an
/// [`AppleClusterPreset`].
///
/// Fails closed with [`K3Error::CapabilityMismatch`] when requesting `m5-perf` on base `M5`
/// (which has only `Super` and `Efficiency`) or `m5-eff` on `M5 Pro` / `M5 Max` (which have
/// only `Super` and `Performance`).
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if the requested tier is absent on `profile` or
/// `explicit_threads == 0`.
pub fn resolve_apple_cluster_threads(
    profile: &AppleSiliconProfile,
    preset: AppleClusterPreset,
    explicit_threads: Option<usize>,
) -> Result<ResolvedAppleCluster, K3Error> {
    let variant_name = match profile.variant {
        Some(v) => v.as_str(),
        None => profile.brand_string.as_str(),
    };

    let (selected_levels, qos): (Vec<&ApplePerfLevel>, AppleQosClass) = match preset {
        AppleClusterPreset::M5All => (
            profile.perf_levels.iter().collect(),
            AppleQosClass::UserInteractive,
        ),
        AppleClusterPreset::M5Super => (
            profile
                .perf_levels
                .iter()
                .filter(|l| l.tier == AppleCoreTierKind::Super)
                .collect(),
            AppleQosClass::UserInteractive,
        ),
        AppleClusterPreset::M5Perf => (
            profile
                .perf_levels
                .iter()
                .filter(|l| l.tier == AppleCoreTierKind::Performance)
                .collect(),
            AppleQosClass::UserInitiated,
        ),
        AppleClusterPreset::M5Eff => (
            profile
                .perf_levels
                .iter()
                .filter(|l| l.tier == AppleCoreTierKind::Efficiency)
                .collect(),
            AppleQosClass::Utility,
        ),
    };

    let capacity: usize = selected_levels.iter().map(|l| l.physical_cpus).sum();
    if capacity == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: variant_name.to_owned(),
            reason: format!(
                "cluster preset '{}' is unavailable on '{variant_name}' (present tiers: {})",
                preset.as_str(),
                profile
                    .perf_levels
                    .iter()
                    .map(|l| l.tier.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
    }

    let threads = explicit_threads.unwrap_or(capacity);
    if threads == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: variant_name.to_owned(),
            reason: "requested thread count must be greater than zero".to_owned(),
        });
    }

    let mut l2_tags = Vec::with_capacity(threads);
    let mut base_tag = 1_u32;
    let mut tier_tags = Vec::with_capacity(capacity);
    for lvl in &selected_levels {
        let group_size = lvl.cpus_per_l2.max(1);
        for local in 0..lvl.physical_cpus {
            let group_offset = u32::try_from(local / group_size).unwrap_or(0);
            tier_tags.push(base_tag.saturating_add(group_offset));
        }
        let groups = u32::try_from(lvl.physical_cpus.div_ceil(group_size)).unwrap_or(1);
        base_tag = base_tag.saturating_add(groups);
    }
    for idx in 0..threads {
        l2_tags.push(tier_tags[idx % tier_tags.len()]);
    }

    Ok(ResolvedAppleCluster {
        preset,
        threads,
        assigned_cores: (0..threads).collect(),
        qos,
        l2_affinity_tags: l2_tags,
        tier_capacity: capacity,
    })
}

/// Applies Darwin thread `QoS` priority and Mach `THREAD_AFFINITY_POLICY` L2 cache cluster tag
/// to the calling OS thread.
///
/// Non-macOS targets and Miri treat this as a safe no-op; `KERN_NOT_SUPPORTED` from Mach
/// affinity tagging is ignored as advisory because Apple Silicon schedulers honor `QoS` classes.
pub fn apply_apple_worker_thread_policy(qos: AppleQosClass, l2_group_tag: u32) {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        #[repr(C)]
        struct ThreadAffinityPolicyData {
            affinity_tag: core::ffi::c_int,
        }

        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: u32,
                relative_priority: core::ffi::c_int,
            ) -> core::ffi::c_int;
            fn mach_thread_self() -> u32;
            fn thread_policy_set(
                thread: u32,
                flavor: u32,
                policy_info: *const ThreadAffinityPolicyData,
                count: u32,
            ) -> core::ffi::c_int;
        }

        // SAFETY: `pthread_set_qos_class_self_np` operates on the calling thread with valid QoS enum.
        unsafe {
            let _ = pthread_set_qos_class_self_np(qos.raw_darwin(), 0);
        }
        let tag = i32::try_from(l2_group_tag.max(1)).unwrap_or(1);
        let policy = ThreadAffinityPolicyData { affinity_tag: tag };
        // SAFETY: `mach_thread_self()` returns the calling thread port; `policy` is stack-valid for 1 `c_int`.
        unsafe {
            let thread_port = mach_thread_self();
            let _ = thread_policy_set(
                thread_port,
                MACH_THREAD_AFFINITY_POLICY,
                &raw const policy,
                1,
            );
        }
    }
    #[cfg(any(not(target_os = "macos"), miri))]
    {
        let _ = (qos, l2_group_tag);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const core::ffi::c_void,
        newlen: usize,
    ) -> core::ffi::c_int;
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn sysctl_u32(name: &core::ffi::CStr) -> Option<u32> {
    let mut bytes = [0_u8; 4];
    let mut len = bytes.len();
    // SAFETY: `name` is a valid CStr; `bytes` and `len` are writable stack storage.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            bytes.as_mut_ptr().cast::<core::ffi::c_void>(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    (rc == 0 && len == 4).then(|| u32::from_ne_bytes(bytes))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn sysctl_usize(name: &core::ffi::CStr) -> Option<usize> {
    let mut val = 0_u64;
    let mut len = size_of::<u64>();
    // SAFETY: `name` is a valid CStr; `val` and `len` are writable stack storage.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<core::ffi::c_void>(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    if rc == 0 && len == size_of::<u64>() {
        usize::try_from(val).ok()
    } else {
        sysctl_u32(name).map(|v| v as usize)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn sysctl_string(name: &core::ffi::CStr) -> Option<String> {
    let mut len = 0_usize;
    // SAFETY: First call queries required buffer size with null output pointer.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            core::ptr::null_mut(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    if rc != 0 || len == 0 || len > 4096 {
        return None;
    }
    let mut buf = vec![0_u8; len];
    // SAFETY: `buf` holds `len` writable bytes matching the queried length.
    let rc2 = unsafe {
        sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast::<core::ffi::c_void>(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    if rc2 != 0 {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn read_sme2_svl_bytes() -> usize {
    let svl: usize;
    // SAFETY: Invoked strictly after `hw.optional.arm.FEAT_SME2` reports non-zero.
    unsafe {
        core::arch::asm!(
            ".arch armv9.2-a+sme2",
            "rdsvl {svl}, #1",
            svl = out(reg) svl,
            options(nomem, nostack, preserves_flags),
        );
    }
    svl
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn detect_macos_host_profile() -> Option<AppleSiliconProfile> {
    let cpufamily = sysctl_u32(c"hw.cpufamily").unwrap_or(0);
    let cpusubfamily = sysctl_u32(c"hw.cpusubfamily").unwrap_or(0);
    let brand_string = sysctl_string(c"machdep.cpu.brand_string").unwrap_or_default();
    let total_cpus = sysctl_usize(c"hw.ncpu").unwrap_or(1);
    let variant =
        AppleSiliconProfile::classify_variant(cpufamily, cpusubfamily, &brand_string, total_cpus)?;
    let cacheline_bytes = sysctl_usize(c"hw.cachelinesize").unwrap_or(128);
    let nperf = sysctl_u32(c"hw.nperflevels").unwrap_or(0);
    let mut perf_levels = Vec::new();
    for idx in 0..nperf {
        let cname =
            |suffix: &str| std::ffi::CString::new(format!("hw.perflevel{idx}.{suffix}")).ok();
        let physical_cpus = cname("physicalcpu")
            .and_then(|s| sysctl_usize(&s))
            .unwrap_or(0);
        if physical_cpus == 0 {
            continue;
        }
        let name = cname("name")
            .and_then(|s| sysctl_string(&s))
            .unwrap_or_else(|| format!("Level {idx}"));
        let tier = AppleCoreTierKind::from_perflevel_name(&name, idx, variant);
        let cpus_per_l2 = cname("cpusperl2")
            .and_then(|s| sysctl_usize(&s))
            .unwrap_or(physical_cpus)
            .max(1);
        let l1d_bytes = cname("l1dcachesize")
            .and_then(|s| sysctl_usize(&s))
            .unwrap_or(65_536);
        let l2_bytes = cname("l2cachesize")
            .and_then(|s| sysctl_usize(&s))
            .unwrap_or(8_388_608);
        perf_levels.push(ApplePerfLevel {
            index: idx,
            name,
            tier,
            physical_cpus,
            cpus_per_l2,
            l1d_bytes,
            l2_bytes,
        });
    }
    let has_sme2 = sysctl_u32(c"hw.optional.arm.FEAT_SME2").is_some_and(|v| v != 0);
    let sysctl_svl = sysctl_usize(c"hw.optional.arm.sme_max_svl_b").unwrap_or(0);
    let sme_svl_bytes = if has_sme2 {
        let live = read_sme2_svl_bytes();
        if live > 0 { live } else { sysctl_svl }
    } else {
        sysctl_svl
    };

    Some(AppleSiliconProfile {
        variant: Some(variant),
        brand_string,
        cpufamily,
        cpusubfamily,
        total_cpus,
        cacheline_bytes,
        perf_levels,
        has_dotprod: sysctl_u32(c"hw.optional.arm.FEAT_DotProd").is_some_and(|v| v != 0),
        has_i8mm: sysctl_u32(c"hw.optional.arm.FEAT_I8MM").is_some_and(|v| v != 0),
        has_fp16: sysctl_u32(c"hw.optional.arm.FEAT_FP16").is_some_and(|v| v != 0),
        has_bf16: sysctl_u32(c"hw.optional.arm.FEAT_BF16").is_some_and(|v| v != 0),
        has_sme2,
        sme_svl_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unsigned_sotra_and_hidra_classification() {
        // 0xf76c_5b1a has bit 31 set (-143893734 as i32); verify unsigned u32 decoding.
        for cores in [9_usize, 10] {
            assert_eq!(
                AppleSiliconProfile::classify_variant(
                    CPUFAMILY_ARM_HIDRA,
                    CPUSUBFAMILY_ARM_HS,
                    "Apple M5",
                    cores
                ),
                Some(AppleSiliconVariant::M5)
            );
        }
        assert_eq!(
            AppleSiliconProfile::classify_variant(
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HS,
                "Apple M5 Pro",
                15
            ),
            Some(AppleSiliconVariant::M5Pro)
        );
        // 18-core M5 Pro (6S + 12P) must stay M5Pro under either subfamily tag.
        for sub in [CPUSUBFAMILY_ARM_HS, CPUSUBFAMILY_ARM_HC_HD] {
            assert_eq!(
                AppleSiliconProfile::classify_variant(CPUFAMILY_ARM_SOTRA, sub, "Apple M5 Pro", 18),
                Some(AppleSiliconVariant::M5Pro)
            );
        }
        assert_eq!(
            AppleSiliconProfile::classify_variant(CPUFAMILY_ARM_SOTRA, CPUSUBFAMILY_ARM_HS, "", 18),
            Some(AppleSiliconVariant::M5Pro)
        );
        assert_eq!(
            AppleSiliconProfile::classify_variant(
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HC_HD,
                "Apple M5 Max",
                18
            ),
            Some(AppleSiliconVariant::M5Max)
        );
        assert_eq!(
            AppleSiliconProfile::classify_variant(
                CPUFAMILY_ARM_SOTRA,
                CPUSUBFAMILY_ARM_HC_HD,
                "",
                18
            ),
            Some(AppleSiliconVariant::M5Max)
        );
        for sub in [CPUSUBFAMILY_ARM_HC_HD, CPUSUBFAMILY_ARM_HA] {
            assert_eq!(
                AppleSiliconProfile::classify_variant(
                    CPUFAMILY_ARM_SOTRA,
                    sub,
                    "Apple M5 Ultra",
                    36
                ),
                Some(AppleSiliconVariant::M5Ultra)
            );
        }
        assert_eq!(
            AppleSiliconProfile::classify_variant(CPUFAMILY_ARM_SOTRA, CPUSUBFAMILY_ARM_HA, "", 32),
            Some(AppleSiliconVariant::M5Ultra)
        );
        assert_eq!(
            AppleSiliconProfile::classify_variant(CPUFAMILY_ARM_SOTRA, CPUSUBFAMILY_ARM_HS, "", 36),
            Some(AppleSiliconVariant::M5Ultra)
        );
        assert_eq!(
            AppleSiliconProfile::classify_variant(
                0x17d5_b93a,
                CPUSUBFAMILY_ARM_HS,
                "Apple M4 Pro",
                14
            ),
            None
        );
        assert_eq!(
            AppleSiliconProfile::classify_variant(
                0x5f4d_ea93,
                CPUSUBFAMILY_ARM_HC_HD,
                "Apple M3 Ultra",
                28
            ),
            None
        );
    }

    #[test]
    fn test_simulated_tier_validation_fails_closed() {
        let m5 = AppleSiliconProfile::simulated(AppleSiliconVariant::M5);
        assert_eq!(
            resolve_apple_cluster_threads(&m5, AppleClusterPreset::M5All, None)
                .expect("m5-all")
                .threads,
            10
        );
        assert_eq!(
            resolve_apple_cluster_threads(&m5, AppleClusterPreset::M5Eff, None)
                .expect("m5-eff")
                .qos,
            AppleQosClass::Utility
        );
        assert!(resolve_apple_cluster_threads(&m5, AppleClusterPreset::M5Perf, None).is_err());

        let m5_pro = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Pro);
        assert_eq!(
            resolve_apple_cluster_threads(&m5_pro, AppleClusterPreset::M5All, None)
                .expect("m5-pro all")
                .threads,
            15
        );
        let perf = resolve_apple_cluster_threads(&m5_pro, AppleClusterPreset::M5Perf, None)
            .expect("m5-pro perf");
        assert_eq!(perf.threads, 10);
        // Two 5-core L2 slices get affinity tags 1 and 2.
        assert_eq!(perf.l2_affinity_tags[0], 1);
        assert_eq!(perf.l2_affinity_tags[5], 2);
        assert!(resolve_apple_cluster_threads(&m5_pro, AppleClusterPreset::M5Eff, None).is_err());

        let m5_max = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Max);
        assert_eq!(
            resolve_apple_cluster_threads(&m5_max, AppleClusterPreset::M5All, None)
                .expect("m5-max all")
                .threads,
            18
        );
        assert!(resolve_apple_cluster_threads(&m5_max, AppleClusterPreset::M5Eff, None).is_err());

        let m5_ultra = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Ultra);
        assert_eq!(
            resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5All, None)
                .expect("m5-ultra all")
                .threads,
            36
        );
        let ultra_super =
            resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Super, None)
                .expect("m5-ultra super");
        assert_eq!(ultra_super.threads, 12);
        assert!(ultra_super.l2_affinity_tags[..6].iter().all(|&t| t == 1));
        assert!(ultra_super.l2_affinity_tags[6..12].iter().all(|&t| t == 2));
        let ultra_perf = resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Perf, None)
            .expect("m5-ultra perf");
        assert_eq!(ultra_perf.threads, 24);
        assert_eq!(ultra_perf.l2_affinity_tags[0], 1);
        assert_eq!(ultra_perf.l2_affinity_tags[6], 2);
        assert_eq!(ultra_perf.l2_affinity_tags[12], 3);
        assert_eq!(ultra_perf.l2_affinity_tags[18], 4);
        assert!(resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Eff, None).is_err());
    }
}

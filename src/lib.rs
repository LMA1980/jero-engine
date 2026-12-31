//! `jero-engine`: Low-level compute runtime for the `SpacemiT` K3 AI platform.
//!
//! Architecture recipes (`jero-arch-*`) and compute kernels (`jero-kernels-*`) are compiled
//! in-process via Cargo feature gates per ADR-024, targeting `riscv64gc-unknown-linux-gnu`
//! with RVV 1.0 (`+v`) per ADR-029.

pub mod affinity;
pub mod apple_silicon;
#[cfg(feature = "jero-arch-audio")]
pub mod audio_gen;
pub mod avatar;
pub mod cad;
pub mod capability;
pub mod certification;
pub mod chat_template;
pub mod distributed;
pub mod draft_heads;
pub mod engine;
#[cfg(feature = "jero-kernels-rvv")]
pub mod forward;
#[cfg(feature = "jero-arch-gemma")]
pub mod gemma;
#[cfg(feature = "jero-arch-3d")]
pub mod geom3d;
#[cfg(feature = "jero-arch-graphic")]
pub mod graphic;
pub mod kv;
pub mod literary_qoe;
#[cfg(feature = "jero-arch-machine")]
pub mod machine_models;
pub mod media_parity;
pub mod memory;
#[cfg(feature = "jero-arch-encoder")]
pub mod modernbert;
#[cfg(feature = "jero-arch-qwen")]
pub mod qwen_deepseek;
pub mod robotics;
pub mod speculative;
#[cfg(feature = "jero-arch-speech")]
pub mod speech;
#[cfg(feature = "jero-arch-ssm")]
pub mod ssm;
pub mod standalone;
pub mod tutor;
#[cfg(feature = "jero-arch-video")]
pub mod video;
pub mod weights;
pub mod worker;
pub use worker as jero_worker;
pub use worker as k3_worker;

pub use affinity::{
    A100_CLUSTER_MASK, A100_DEFAULT_MAX_COMPUTE_THREADS, ClusterPhasePolicy, ClusterPreset,
    CpuTopologyInspector, FutexBarrier, IntoClusterPreset, MockCpuTopology,
    PHASE_SPLIT_MIN_PROMPT_TOKENS, ResolvedAffinity, SpinBarrier, SystemCpuTopology, VlenDomain,
    WorkerAffinityStatus, WorkerPool, WorkerWaitSlot, X100_CLUSTER_MASK,
    X100_DEFAULT_MAX_COMPUTE_THREADS, has_a100_ime_for_mask, parse_cpu_list_mask, resolve_affinity,
    resolve_affinity_with, resolve_phase_policy, resolve_phase_policy_with_ime,
    select_phase_policy, select_phase_policy_for_arch, select_phase_policy_for_arch_with_ime,
    select_phase_policy_with_ime,
};
pub use apple_silicon::{
    AppleClusterPreset, AppleCoreTierKind, ApplePerfLevel, AppleQosClass, AppleSiliconProfile,
    AppleSiliconVariant, ResolvedAppleCluster, apply_apple_worker_thread_policy,
    resolve_apple_cluster_threads,
};
pub use capability::{
    GgufHyperparams, RecipeRegistry, apply_dory_runtime_overrides_gguf,
    instantiate_recipe_from_gguf_with_tuning, is_dory_family, verify_container_capabilities,
    verify_metadata_capabilities, verify_model_capabilities, verify_safetensors_capabilities,
};
pub use certification::{
    DEFAULT_PARITY_TOP_K, ParityDumpReport, TopKLogitEntry, cosine_similarity_f64,
    encode_text_utf8_safe, evaluate_parity_snapshot, extract_top_k_logits, logit_sample_stddev,
    tokenize_prompt_utf8_safe, verify_intrinsic_parity, verify_parity_against_golden,
    verify_parity_against_golden_with_options, verify_prompt_sensitivity,
};
pub use chat_template::{
    ChatMessage, ChatTemplate, ChatTemplateFamily, ChatTemplateKind, ChatTemplateOptions,
    STOP_TOKEN_MARKERS, deduplicate_leading_bos, detect_chat_template_family,
    detokenize_excluding_stop_tokens, discover_stop_token_ids, encode_formatted_prompt_utf8_safe,
    format_chat_messages_with_options, format_single_turn_prompt,
    format_single_turn_prompt_with_options,
};
pub use distributed::{
    DistributedConfig, DistributedCoordinator, LayerRange, PipelineStageExecutor, RpcServerConfig,
    StageOutput, run_distributed, run_rpc_server,
};
pub use draft_heads::{
    DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES, DraftHeadAdmissionReport, DraftHeadConfig, DraftProposal,
    DraftVerificationOutcome, MAX_DRAFT_LOOKAHEAD, MIN_DRAFT_LOOKAHEAD, RamLockedDraftHead,
    StandaloneDraftHeadKind, evaluate_draft_head_memlock_admission,
};
pub use engine::{
    CalibratedGuardrailScore, EnginePhase, EvaluationSummary, FsmDecisionConstraint,
    GenerationConfig, PassTiming, SinglePromptEngine, StopReason, StreamAction,
    apply_fsm_logit_mask, compute_calibrated_binary_risk, execute_jump_forward_prefill,
    harvest_decision_logprobs, infer_logits_buffer_len, parse_llamaguard_hazard,
    sample_greedy_argmax, sample_greedy_with_config,
};
pub use jero_core as k3_core;
pub use jero_core::{
    self, ArchRecipe, CONSERVATIVE_DEFAULT_A100_CORES, CONSERVATIVE_DEFAULT_N_CTX,
    CONSERVATIVE_DEFAULT_X100_CORES, CONSERVATIVE_TUNING_ADVISORY, CONSTRAINED_TEST_N_CTX,
    ComputePool, CoordinationProfile, ExecutionContext, GgufFile, K3Error, ModelEntry,
    ModelListResponse, ModelLoadAuditEvent, ModelMetadata, ModelProfile, ModelWeights,
    PriorityClass, ProfileStatus, QuantType, SafeTensorsFile, TensorDescriptor, TensorView,
    TuningProfile,
};
pub use kv::{SingleSlotKvArena, SlidingWindowKvView, write_and_slice_sliding_kv};
pub use memory::{
    DEFAULT_PAGE_SIZE, DORY_DEFAULT_SLIDING_WINDOW, HybridLayerKind, KV_BLOCK_SIZE, LayerKvPolicy,
    MemoryFootprint, MemoryInspector, MemoryResidencyMode, MockMemoryInspector,
    SystemMemoryInspector, architecture_requires_kv_cache, calculate_footprint,
    calculate_footprint_with_slots, check_demand_paged_admission,
    check_demand_paged_admission_for_weight_bytes, check_demand_paged_admission_with,
    check_demand_paged_admission_with_slots, check_memory_admission,
    check_memory_admission_for_weight_bytes, check_memory_admission_with,
    check_memory_admission_with_slots, effective_cgroup_v2_available_bytes_with,
    estimate_dory_kv_cache_bytes, estimate_dory2_kv_cache_bytes, estimate_footprint,
    estimate_hybrid_kv_cache_bytes, estimate_hybrid_ssm_arena_bytes, estimate_kv_cache_bytes,
    estimate_mla_kv_cache_bytes, gemma_layer_kv_policies, parse_cgroup_memory_max,
    parse_cgroup_reclaimable_file_bytes, parse_cgroup_v2_rel_path, system_page_size,
};
#[cfg(feature = "jero-arch-ssm")]
pub use ssm as arch_ssm;
#[cfg(feature = "jero-arch-ssm")]
pub use ssm::{
    GraniteRecipe, HybridSsmTransformerRecipe, Lfm2MoeRecipe, Mamba2Recipe, Rwkv7Recipe,
    lfm2_shortconv_step, resolve_hybrid_layer_schedule,
    resolve_hybrid_layer_schedule_with_metadata,
};
pub use standalone::{StandaloneConfig, StandaloneTokenizer, run_standalone};
#[cfg(feature = "jero-kernels-rvv")]
pub use weights::repack_tensor_parallel;
pub use weights::{
    LockedModelWeights, ModelContainerFormat, ModelView, MoeExpertPrefetchSpan,
    ParsedModelContainer, RepackSummary, RepackedTensorEntry, RepackedTensorStore,
    ShardedContainerWeights, ShardedLockedModelWeights, SplitGgufLockedModelWeights,
};

#[cfg(feature = "jero-arch-audio")]
pub use audio_gen::{
    MAX_AUDIO_DURATION_SECONDS, MusicGenDelayPatternRecipe, STABLE_AUDIO_SAMPLE_RATE_HZ,
    StableAudioConfig, StableAudioFlowRecipe, apply_delay_pattern, remove_delay_pattern,
};
pub use avatar::{Audio2BlendshapeRecipe, MdmMotionRecipe, NpcState, NpcStateController};
pub use cad::{
    CadAssemblyKind, CadRevisionBundle, CadRevisionDiffEngine, DeepCadStepRecipe,
    MIN_OPENSCAD_MAJOR, OpenScadCliGate, OpenScadManifoldRecipe, OpenScadRenderArtifacts,
    OpenScadSandboxPolicy, OpenScadSpecConfig, ParsedCadPrompt, PrintabilityDfmVerifier,
    build_box_triangles, encode_binary_stl, index_triangle_soup, parse_stl_triangles,
};
#[cfg(feature = "jero-arch-3d")]
pub use geom3d::{
    GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GaussianSplat3d, LgmGaussianSplatRecipe,
    TripoSr3dRecipe, encode_glb_v2, encode_ply_splats, parse_ply_splats, validate_glb_v2,
};
#[cfg(feature = "jero-arch-graphic")]
pub use graphic::{
    ControlNetConditioning, FluxSchnellRecipe, GraphicBackbone, GraphicSynthesisConfig,
    Img2ImgConfig, InpaintMask, Latent2dDiffusionEngine, LoraAdapter, MAX_SVG_DEPTH, MAX_SVG_NODES,
    MAX_SVG_PATH_COMMANDS, SanaDiTRecipe, SdxlTurboRecipe, UpscaleFactor, VectorSvgRecipe,
    quantize_svg_coord, sanitize_svg_strict, upscale_tiled_rgb,
};
pub use literary_qoe::{
    AudiobookNarrationRecipe, AudiobookSegmentMeta, CastVoiceTable, FimCursorWindow, JudgeModality,
    LiteratureChunk, NextEditCancellationToken, NextEditLatencyHistogram, NextEditRecipe,
    PerceptualJudgeRunner, PerceptualJudgeSpec, ReadabilityPreset, SpoilerBoundaryGuard,
    adapt_reading_style, encode_wav_pcm16,
};
pub use media_parity::{
    DeterministicRng, MediaParityReport, compute_psnr_db, compute_snr_db,
    evaluate_media_parity_bytes, evaluate_media_parity_pcm, evaluate_media_parity_rgb,
    sha256_bytes, sha256_hex,
};
pub use robotics::{
    ActActionChunkingRecipe, ControlJitterStats, KinematicEnvelope, SmolVlaRecipe,
    VisuomotorDiffusionPolicyRecipe, temporal_ensemble_chunks,
};
pub use speculative::{
    MtpTreeBranch, SpeculativeConfig, SpeculativeMetrics, SpeculativeResult, rollback_kv_cache,
    verify_mtp_tree_greedy, verify_speculative_greedy, verify_speculative_lossless_rejection,
};
#[cfg(feature = "jero-arch-speech")]
pub use speech::{
    KokoroStyleTtsRecipe, MAX_PHONEME_TOKENS, MAX_UTTERANCE_SECONDS, RvqAudioTtsRecipe,
    SPEECH_SAMPLE_RATE_HZ, TtsSynthesisConfig, VitsPiperRecipe,
};
pub use tutor::{HintLevel, LearnerState, SocraticTutorRecipe, TutorTurnResult};
#[cfg(feature = "jero-arch-video")]
pub use video::{LtxVideoRecipe, VideoClip, VideoSynthesisConfig, Wan21VideoRecipe};

#[cfg(feature = "jero-arch-llama")]
pub use jero_arch_llama as arch_llama;
#[cfg(feature = "jero-arch-llama")]
pub use jero_arch_llama::{LlamaRecipe, project_lm_head_row_split};

#[cfg(feature = "jero-arch-mistral")]
pub use jero_arch_mistral as arch_mistral;
#[cfg(feature = "jero-arch-mistral")]
pub use jero_arch_mistral::{COMPACT_MOE_ADVISORY, MistralRecipe, evaluate_moe_memlock_admission};

#[cfg(feature = "jero-arch-phi3")]
pub use jero_arch_phi3 as arch_phi3;
#[cfg(feature = "jero-arch-phi3")]
pub use jero_arch_phi3::Phi3Recipe;

#[cfg(feature = "jero-arch-bitnet")]
pub use jero_arch_bitnet as arch_bitnet;
#[cfg(feature = "jero-arch-bitnet")]
pub use jero_arch_bitnet::BitNetRecipe;

#[cfg(feature = "jero-arch-dory")]
pub use jero_arch_dory as arch_dory;
#[cfg(feature = "jero-arch-dory")]
pub use jero_arch_dory::DoryRecipe;

#[cfg(feature = "jero-arch-gemma")]
pub use gemma as arch_gemma;
#[cfg(all(feature = "jero-arch-gemma", feature = "jero-kernels-rvv"))]
pub use gemma::gemma_norm_lane;
#[cfg(feature = "jero-arch-gemma")]
pub use gemma::{
    ExpertWeights, Gemma4Recipe, GemmaRecipe, apply_gemma4_ple_residual, dispatch_sparse_moe_layer,
    select_top_k_experts,
};

#[cfg(all(feature = "jero-arch-encoder", feature = "jero-kernels-rvv"))]
pub use forward::DebertaV3PlacementExt;
#[cfg(feature = "jero-arch-machine")]
pub use machine_models as arch_machine;
#[cfg(feature = "jero-arch-machine")]
pub use machine_models::{
    DecisionTransformerRecipe, FtTransformerRecipe, MmprojLatentBridge, TabPfnV2Recipe, TtmRecipe,
    forward_with_soft_prompt, project_machine_latent_to_soft_prompt,
};
#[cfg(feature = "jero-arch-encoder")]
pub use modernbert as arch_encoder;
#[cfg(feature = "jero-arch-encoder")]
pub use modernbert as arch_modernbert;
#[cfg(feature = "jero-arch-encoder")]
pub use modernbert::{
    CrossEncoderRerankRecipe, DebertaV3Recipe, EncoderFfnActivation, ModernBertRecipe,
    RerankScoringMode, resolve_encoder_recipe,
};
#[cfg(feature = "jero-arch-qwen")]
pub use qwen_deepseek as arch_qwen;
#[cfg(all(feature = "jero-arch-qwen", feature = "jero-kernels-rvv"))]
pub use qwen_deepseek::Qwen3MoePlacementExt;
#[cfg(feature = "jero-arch-qwen")]
pub use qwen_deepseek::{
    DeepSeek2MlaConfig, DeepSeek2Recipe, Qwen2Recipe, Qwen3MoeRecipe, Qwen3Recipe, Qwen35MoeRecipe,
    Qwen35Recipe, QwenEmbeddingRecipe,
};

#[cfg(feature = "jero-arch-vision")]
pub use jero_arch_vision as arch_vision;
#[cfg(feature = "jero-arch-vision")]
pub use jero_arch_vision::{
    ClipVisionRecipe, SiglipVisionRecipe, VisionEncoderConfig, VisionTokens, VlmMmprojBridge,
};

#[cfg(feature = "jero-arch-whisper")]
pub use jero_arch_whisper as arch_whisper;
#[cfg(feature = "jero-arch-whisper")]
pub use jero_arch_whisper::{
    WhisperRecipe, WhisperVariant, build_slaney_mel_filters, pcm_to_log_mel,
    pcm_to_log_mel_with_filters,
};

#[cfg(feature = "jero-arch-synthetic")]
pub use jero_arch_synthetic;
#[cfg(feature = "jero-arch-synthetic")]
pub use jero_arch_synthetic as arch_synthetic;

#[cfg(feature = "jero-kernels-rvv")]
pub use jero_kernels_rvv;
#[cfg(feature = "jero-kernels-rvv")]
pub use jero_kernels_rvv as kernels_rvv;

/// Indicates whether the `jero-arch-bitnet` architecture recipe feature gate is enabled.
pub const HAS_ARCH_BITNET: bool = cfg!(feature = "jero-arch-bitnet");

/// Indicates whether the `jero-arch-dory` architecture recipe feature gate is enabled.
pub const HAS_ARCH_DORY: bool = cfg!(feature = "jero-arch-dory");

/// Indicates whether the `jero-arch-gemma` architecture recipe feature gate is enabled.
pub const HAS_ARCH_GEMMA: bool = cfg!(feature = "jero-arch-gemma");

/// Indicates whether the `jero-arch-llama` architecture recipe feature gate is enabled.
pub const HAS_ARCH_LLAMA: bool = cfg!(feature = "jero-arch-llama");

/// Indicates whether the `jero-arch-mistral` architecture recipe feature gate is enabled.
pub const HAS_ARCH_MISTRAL: bool = cfg!(feature = "jero-arch-mistral");

/// Indicates whether the `jero-arch-encoder` architecture recipe feature gate is enabled.
pub const HAS_ARCH_ENCODER: bool = cfg!(feature = "jero-arch-encoder");

/// Indicates whether the `jero-arch-machine` architecture recipe feature gate is enabled.
pub const HAS_ARCH_MACHINE: bool = cfg!(feature = "jero-arch-machine");

/// Indicates whether the `jero-arch-modernbert` architecture recipe feature gate is enabled.
pub const HAS_ARCH_MODERNBERT: bool = cfg!(feature = "jero-arch-modernbert");

/// Indicates whether the `jero-arch-phi3` architecture recipe feature gate is enabled.
pub const HAS_ARCH_PHI3: bool = cfg!(feature = "jero-arch-phi3");

/// Indicates whether the `jero-arch-qwen` architecture recipe feature gate is enabled.
pub const HAS_ARCH_QWEN: bool = cfg!(feature = "jero-arch-qwen");

/// Indicates whether the `jero-arch-ssm` architecture recipe feature gate is enabled.
pub const HAS_ARCH_SSM: bool = cfg!(feature = "jero-arch-ssm");

/// Indicates whether the `jero-arch-synthetic` architecture recipe feature gate is enabled.
pub const HAS_ARCH_SYNTHETIC: bool = cfg!(feature = "jero-arch-synthetic");

/// Indicates whether the `jero-arch-vision` architecture recipe feature gate is enabled.
pub const HAS_ARCH_VISION: bool = cfg!(feature = "jero-arch-vision");

/// Indicates whether the `jero-arch-whisper` architecture recipe feature gate is enabled.
pub const HAS_ARCH_WHISPER: bool = cfg!(feature = "jero-arch-whisper");

/// Indicates whether the `jero-arch-speech` modular feature gate is enabled.
pub const HAS_ARCH_SPEECH: bool = cfg!(feature = "jero-arch-speech");

/// Indicates whether the `jero-arch-audio` modular feature gate is enabled.
pub const HAS_ARCH_AUDIO: bool = cfg!(feature = "jero-arch-audio");

/// Indicates whether the `jero-arch-graphic` modular feature gate is enabled.
pub const HAS_ARCH_GRAPHIC: bool = cfg!(feature = "jero-arch-graphic");

/// Indicates whether the `jero-arch-video` modular feature gate is enabled.
pub const HAS_ARCH_VIDEO: bool = cfg!(feature = "jero-arch-video");

/// Indicates whether the `jero-arch-3d` modular feature gate is enabled.
pub const HAS_ARCH_3D: bool = cfg!(feature = "jero-arch-3d");

/// Indicates whether the `jero-arch-ttm` architecture recipe feature gate is enabled.
pub const HAS_ARCH_TTM: bool = cfg!(feature = "jero-arch-ttm");

/// Indicates whether the `jero-arch-ft-transformer` architecture recipe feature gate is enabled.
pub const HAS_ARCH_FT_TRANSFORMER: bool = cfg!(feature = "jero-arch-ft-transformer");

/// Indicates whether the `jero-arch-tabpfn-v2` architecture recipe feature gate is enabled.
pub const HAS_ARCH_TABPFN_V2: bool = cfg!(feature = "jero-arch-tabpfn-v2");

/// Indicates whether the `jero-arch-decision-transformer` architecture recipe feature gate is enabled.
pub const HAS_ARCH_DECISION_TRANSFORMER: bool = cfg!(feature = "jero-arch-decision-transformer");

/// Indicates whether the `jero-kernels-rvv` RVV 1.0 kernel feature gate is enabled.
pub const HAS_KERNELS_RVV: bool = cfg!(feature = "jero-kernels-rvv");

#[cfg(test)]
mod tests {
    use super::{
        HAS_ARCH_BITNET, HAS_ARCH_DECISION_TRANSFORMER, HAS_ARCH_DORY, HAS_ARCH_FT_TRANSFORMER,
        HAS_ARCH_GEMMA, HAS_ARCH_LLAMA, HAS_ARCH_MISTRAL, HAS_ARCH_MODERNBERT, HAS_ARCH_PHI3,
        HAS_ARCH_SYNTHETIC, HAS_ARCH_TABPFN_V2, HAS_ARCH_TTM, HAS_KERNELS_RVV, QuantType,
    };

    #[test]
    fn feature_gates_match_cfg() {
        assert_eq!(HAS_ARCH_BITNET, cfg!(feature = "jero-arch-bitnet"));
        assert_eq!(
            HAS_ARCH_DECISION_TRANSFORMER,
            cfg!(feature = "jero-arch-decision-transformer")
        );
        assert_eq!(HAS_ARCH_DORY, cfg!(feature = "jero-arch-dory"));
        assert_eq!(
            HAS_ARCH_FT_TRANSFORMER,
            cfg!(feature = "jero-arch-ft-transformer")
        );
        assert_eq!(HAS_ARCH_GEMMA, cfg!(feature = "jero-arch-gemma"));
        assert_eq!(HAS_ARCH_LLAMA, cfg!(feature = "jero-arch-llama"));
        assert_eq!(HAS_ARCH_MISTRAL, cfg!(feature = "jero-arch-mistral"));
        assert_eq!(HAS_ARCH_MODERNBERT, cfg!(feature = "jero-arch-modernbert"));
        assert_eq!(HAS_ARCH_PHI3, cfg!(feature = "jero-arch-phi3"));
        assert_eq!(HAS_ARCH_SYNTHETIC, cfg!(feature = "jero-arch-synthetic"));
        assert_eq!(HAS_ARCH_TABPFN_V2, cfg!(feature = "jero-arch-tabpfn-v2"));
        assert_eq!(HAS_ARCH_TTM, cfg!(feature = "jero-arch-ttm"));
        assert_eq!(HAS_KERNELS_RVV, cfg!(feature = "jero-kernels-rvv"));
        assert_eq!(QuantType::Q4_K_M.as_str(), "Q4_K_M");
    }

    #[cfg(feature = "jero-arch-dory")]
    #[test]
    fn arch_dory_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_dory::DoryRecipe;

        let recipe = DoryRecipe::new();
        assert_eq!(recipe.architecture_id(), "dory");
    }

    #[cfg(feature = "jero-arch-gemma")]
    #[test]
    fn arch_gemma_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_gemma::{Gemma4Recipe, GemmaRecipe};

        assert_eq!(GemmaRecipe::new_gemma2().architecture_id(), "gemma2");
        assert_eq!(GemmaRecipe::new_gemma3().architecture_id(), "gemma3");
        assert_eq!(
            GemmaRecipe::new_functiongemma().architecture_id(),
            "functiongemma"
        );
        assert_eq!(Gemma4Recipe::new().architecture_id(), "gemma4");
    }

    #[cfg(feature = "jero-arch-machine")]
    #[test]
    fn arch_machine_models_recipes_wired() {
        use super::{
            ArchRecipe, DecisionTransformerRecipe, FtTransformerRecipe, MmprojLatentBridge,
            TabPfnV2Recipe, TtmRecipe,
        };

        let ttm = TtmRecipe::new();
        assert_eq!(ttm.architecture_id(), "ttm");
        assert!(!ttm.requires_kv_cache());

        let ft = FtTransformerRecipe::new();
        assert_eq!(ft.architecture_id(), "ft-transformer");
        assert!(!ft.requires_kv_cache());

        let tabpfn = TabPfnV2Recipe::new();
        assert_eq!(tabpfn.architecture_id(), "tabpfn-v2");
        assert!(!tabpfn.requires_kv_cache());

        let dt = DecisionTransformerRecipe::new();
        assert_eq!(dt.architecture_id(), "decision-transformer");
        assert!(dt.requires_kv_cache());

        let bridge = MmprojLatentBridge::new("qwen2", "1.0.0", 8, 16, 2);
        assert!(
            bridge
                .verify_target_compatibility("qwen2", "1.0.0", 16)
                .is_ok()
        );
    }

    #[cfg(feature = "jero-arch-encoder")]
    #[test]
    fn arch_modernbert_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_modernbert::ModernBertRecipe;

        let modernbert = ModernBertRecipe::new_modernbert();
        assert_eq!(modernbert.architecture_id(), "modernbert");
        assert!(!modernbert.requires_kv_cache());
        let bert = ModernBertRecipe::new_bert();
        assert_eq!(bert.architecture_id(), "bert");
        assert!(!bert.requires_kv_cache());
        let deberta = ModernBertRecipe::new_deberta_v3();
        assert_eq!(deberta.architecture_id(), "deberta-v3");
        assert!(!deberta.requires_kv_cache());
    }

    #[cfg(feature = "jero-arch-bitnet")]
    #[test]
    fn arch_bitnet_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_bitnet::BitNetRecipe;

        let recipe = BitNetRecipe::new();
        assert_eq!(recipe.architecture_id(), "bitnet");
        let recipe_b158 = BitNetRecipe::new_b158();
        assert_eq!(recipe_b158.architecture_id(), "bitnet-b1.58");
        let recipe_25 = BitNetRecipe::new_25();
        assert_eq!(recipe_25.architecture_id(), "bitnet-25");
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn arch_synthetic_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_synthetic::SyntheticRecipe;

        let recipe = SyntheticRecipe::new();
        assert_eq!(recipe.architecture_id(), "synthetic");
    }

    #[cfg(feature = "jero-arch-llama")]
    #[test]
    fn arch_llama_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_llama::LlamaRecipe;

        let recipe = LlamaRecipe::new();
        assert_eq!(recipe.architecture_id(), "llama");
        let recipe4 = LlamaRecipe::new_llama4();
        assert_eq!(recipe4.architecture_id(), "llama4");
    }

    #[cfg(feature = "jero-arch-mistral")]
    #[test]
    fn arch_mistral_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_mistral::MistralRecipe;

        let recipe = MistralRecipe::new();
        assert_eq!(recipe.architecture_id(), "mistral");
        let mixtral = MistralRecipe::new_mixtral();
        assert_eq!(mixtral.architecture_id(), "mixtral");
    }

    #[cfg(feature = "jero-arch-phi3")]
    #[test]
    fn arch_phi3_recipe_wired() {
        use super::ArchRecipe;
        use super::arch_phi3::Phi3Recipe;

        let recipe = Phi3Recipe::new();
        assert_eq!(recipe.architecture_id(), "phi3");
        let recipe4 = Phi3Recipe::new_phi4();
        assert_eq!(recipe4.architecture_id(), "phi4");
    }

    #[cfg(feature = "jero-kernels-rvv")]
    #[test]
    fn kernels_rvv_wired() {
        use super::kernels_rvv::{BaselineKernel, VectorKernel};

        let kernel = BaselineKernel::new();
        assert!((kernel.dot_product_f32(&[2.0], &[3.0]) - 6.0).abs() < f32::EPSILON);
    }
}

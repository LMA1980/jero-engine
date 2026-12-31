//! Integration tests for Apple M5 / M5 Pro / M5 Max topology, standalone CLI/HTTP execution,
//! and mutual-TLS (`rustls`) distributed pipeline / remote-full inference.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use jero_core::{ArchRecipe, GgufValue, QuantType};
use jero_engine::apple_silicon::{
    AppleClusterPreset, AppleQosClass, AppleSiliconProfile, AppleSiliconVariant,
    CPUFAMILY_ARM_HIDRA, CPUFAMILY_ARM_SOTRA, CPUSUBFAMILY_ARM_HA, CPUSUBFAMILY_ARM_HC_HD,
    CPUSUBFAMILY_ARM_HS, resolve_apple_cluster_threads,
};
use jero_engine::distributed::pipeline::{LayerRange, validate_contiguous_stages};
use jero_engine::distributed::tls::{
    TlsClientSettings, TlsServerSettings, validate_loopback_insecure,
};
use jero_engine::distributed::{
    DistributedConfig, DistributedCoordinator, RpcServerConfig, run_rpc_server,
};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use jero_engine::memory::{MemoryInspector, SystemMemoryInspector};
use jero_engine::standalone::{StandaloneConfig, StandaloneTokenizer, run_standalone};
use jero_engine::{LockedModelWeights, MockMemoryInspector, WorkerPool, resolve_affinity};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, IsCa, Issuer, KeyPair, SanType,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jero_m13_{label}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct EphemeralMtlsCerts {
    dir: PathBuf,
    ca_path: PathBuf,
    server_cert: PathBuf,
    server_key: PathBuf,
    client_cert: PathBuf,
    client_key: PathBuf,
    untrusted_cert: PathBuf,
    untrusted_key: PathBuf,
}

impl Drop for EphemeralMtlsCerts {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn generate_mtls_certs(label: &str) -> EphemeralMtlsCerts {
    let dir = unique_temp_dir(label);

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let mut ca_dn = DistinguishedName::new();
    ca_dn.push(DnType::CommonName, "Jero Test Root CA");
    ca_params.distinguished_name = ca_dn;
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.clone().self_signed(&ca_key).expect("ca cert");
    let ca_issuer = Issuer::new(ca_params, ca_key);

    let mut srv_params = CertificateParams::new(vec!["localhost".to_owned()]).expect("srv params");
    srv_params
        .subject_alt_names
        .push(SanType::IpAddress("127.0.0.1".parse().expect("ip")));
    let srv_key = KeyPair::generate().expect("srv key");
    let srv_cert = srv_params
        .signed_by(&srv_key, &ca_issuer)
        .expect("srv signed");

    let cli_params = CertificateParams::new(vec!["client.local".to_owned()]).expect("cli params");
    let cli_key = KeyPair::generate().expect("cli key");
    let cli_cert = cli_params
        .signed_by(&cli_key, &ca_issuer)
        .expect("cli signed");

    let mut rogue_ca_params = CertificateParams::default();
    rogue_ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let rogue_ca_key = KeyPair::generate().expect("rogue key");
    let rogue_ca_issuer = Issuer::new(rogue_ca_params, rogue_ca_key);
    let rogue_cli_params =
        CertificateParams::new(vec!["rogue.local".to_owned()]).expect("rogue cli params");
    let rogue_cli_key = KeyPair::generate().expect("rogue cli key");
    let rogue_cli_cert = rogue_cli_params
        .signed_by(&rogue_cli_key, &rogue_ca_issuer)
        .expect("rogue cli signed");

    let ca_path = dir.join("ca.pem");
    let server_cert = dir.join("server.pem");
    let server_key = dir.join("server.key");
    let client_cert = dir.join("client.pem");
    let client_key = dir.join("client.key");
    let untrusted_cert = dir.join("rogue_client.pem");
    let untrusted_key = dir.join("rogue_client.key");

    std::fs::write(&ca_path, ca_cert.pem()).expect("write ca");
    std::fs::write(&server_cert, srv_cert.pem()).expect("write srv cert");
    std::fs::write(&server_key, srv_key.serialize_pem()).expect("write srv key");
    std::fs::write(&client_cert, cli_cert.pem()).expect("write cli cert");
    std::fs::write(&client_key, cli_key.serialize_pem()).expect("write cli key");
    std::fs::write(&untrusted_cert, rogue_cli_cert.pem()).expect("write rogue cert");
    std::fs::write(&untrusted_key, rogue_cli_key.serialize_pem()).expect("write rogue key");

    EphemeralMtlsCerts {
        dir,
        ca_path,
        server_cert,
        server_key,
        client_cert,
        client_key,
        untrusted_cert,
        untrusted_key,
    }
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_test_gguf_v3(
    arch: &str,
    extra_kvs: &[(&str, GgufValue<'_>)],
    tensors: &[(&str, QuantType, &[usize], &[u8])],
) -> Vec<u8> {
    const ALIGN: usize = 32;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&((2 + extra_kvs.len()) as u64).to_le_bytes());

    let write_kv = |out: &mut Vec<u8>, k: &str, v: &GgufValue<'_>| {
        write_gguf_string(out, k);
        match v {
            GgufValue::Uint32(n) => {
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            GgufValue::Float32(f) => {
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&f.to_le_bytes());
            }
            GgufValue::String(s) => {
                out.extend_from_slice(&8_u32.to_le_bytes());
                write_gguf_string(out, s);
            }
            other => panic!("unsupported test kv value: {other:?}"),
        }
    };
    write_kv(&mut buf, "general.architecture", &GgufValue::String(arch));
    write_kv(
        &mut buf,
        "general.alignment",
        &GgufValue::Uint32(u32::try_from(ALIGN).expect("align u32")),
    );
    for (k, v) in extra_kvs {
        write_kv(&mut buf, k, v);
    }

    let mut offset = 0_usize;
    for (name, qtype, shape, bytes) in tensors {
        assert_eq!(*qtype, QuantType::F32, "test encoder supports F32 tensors");
        write_gguf_string(&mut buf, name);
        buf.extend_from_slice(&u32::try_from(shape.len()).expect("rank u32").to_le_bytes());
        for &d in *shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0_u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += bytes.len();
        let rem = offset % ALIGN;
        if rem != 0 {
            offset += ALIGN - rem;
        }
    }

    let rem = buf.len() % ALIGN;
    if rem != 0 {
        buf.resize(buf.len() + (ALIGN - rem), 0);
    }
    for (_, _, _, bytes) in tensors {
        buf.extend_from_slice(bytes);
        let pad = bytes.len() % ALIGN;
        if pad != 0 {
            buf.resize(buf.len() + (ALIGN - pad), 0);
        }
    }
    buf
}

fn build_synthetic_4layer_gguf() -> (PathBuf, PathBuf) {
    let dir = unique_temp_dir("synth4");
    let path = dir.join("synth4.gguf");
    let norm_bytes: Vec<u8> = (0..16_usize).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    let gguf = encode_test_gguf_v3(
        "synthetic",
        &[
            ("synthetic.block_count", GgufValue::Uint32(4)),
            ("synthetic.context_length", GgufValue::Uint32(64)),
            ("synthetic.vocab_size", GgufValue::Uint32(32)),
        ],
        &[("output_norm.weight", QuantType::F32, &[16], &norm_bytes)],
    );
    std::fs::write(&path, gguf).expect("write synthetic gguf");
    (dir, path)
}

fn make_f32_bytes(count: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    let mut state = seed.wrapping_add(17);
    for _ in 0..count {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        #[expect(clippy::cast_precision_loss, reason = "deterministic test weights")]
        let val = ((state >> 20) as f32 / 2048.0 - 1.0) * 0.15;
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

#[allow(clippy::too_many_lines)]
fn build_llama_4layer_gguf() -> (PathBuf, PathBuf) {
    let dir = unique_temp_dir("llama4");
    let path = dir.join("llama4.gguf");
    let h = 16_usize;
    let ffn = 32_usize;
    let vocab = 24_usize;
    let ones: Vec<u8> = (0..h).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    let emb = make_f32_bytes(vocab * h, 1);
    let out_w = make_f32_bytes(vocab * h, 2);

    let mut owned: Vec<(String, QuantType, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push((
        "token_embd.weight".to_owned(),
        QuantType::F32,
        vec![h, vocab],
        emb,
    ));
    owned.push((
        "output_norm.weight".to_owned(),
        QuantType::F32,
        vec![h],
        ones.clone(),
    ));
    owned.push((
        "output.weight".to_owned(),
        QuantType::F32,
        vec![h, vocab],
        out_w,
    ));

    for l in 0..4_u32 {
        let base = 100 + l * 20;
        owned.push((
            format!("blk.{l}.attn_norm.weight"),
            QuantType::F32,
            vec![h],
            ones.clone(),
        ));
        owned.push((
            format!("blk.{l}.attn_q.weight"),
            QuantType::F32,
            vec![h, h],
            make_f32_bytes(h * h, base + 1),
        ));
        owned.push((
            format!("blk.{l}.attn_k.weight"),
            QuantType::F32,
            vec![h, h],
            make_f32_bytes(h * h, base + 2),
        ));
        owned.push((
            format!("blk.{l}.attn_v.weight"),
            QuantType::F32,
            vec![h, h],
            make_f32_bytes(h * h, base + 3),
        ));
        owned.push((
            format!("blk.{l}.attn_output.weight"),
            QuantType::F32,
            vec![h, h],
            make_f32_bytes(h * h, base + 4),
        ));
        owned.push((
            format!("blk.{l}.ffn_norm.weight"),
            QuantType::F32,
            vec![h],
            ones.clone(),
        ));
        owned.push((
            format!("blk.{l}.ffn_gate.weight"),
            QuantType::F32,
            vec![h, ffn],
            make_f32_bytes(h * ffn, base + 5),
        ));
        owned.push((
            format!("blk.{l}.ffn_up.weight"),
            QuantType::F32,
            vec![h, ffn],
            make_f32_bytes(h * ffn, base + 6),
        ));
        owned.push((
            format!("blk.{l}.ffn_down.weight"),
            QuantType::F32,
            vec![ffn, h],
            make_f32_bytes(ffn * h, base + 7),
        ));
    }

    let tensor_refs: Vec<(&str, QuantType, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, q, s, b)| (n.as_str(), *q, s.as_slice(), b.as_slice()))
        .collect();

    let gguf = encode_test_gguf_v3(
        "llama",
        &[
            ("llama.block_count", GgufValue::Uint32(4)),
            ("llama.embedding_length", GgufValue::Uint32(16)),
            ("llama.feed_forward_length", GgufValue::Uint32(32)),
            ("llama.attention.head_count", GgufValue::Uint32(2)),
            ("llama.attention.head_count_kv", GgufValue::Uint32(2)),
            ("llama.context_length", GgufValue::Uint32(64)),
            ("llama.vocab_size", GgufValue::Uint32(24)),
            ("llama.rope.freq_base", GgufValue::Float32(10_000.0)),
            (
                "llama.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1e-5),
            ),
        ],
        &tensor_refs,
    );
    std::fs::write(&path, gguf).expect("write llama gguf");
    (dir, path)
}

#[test]
fn test_apple_m5_family_profiles_and_tier_rejection() {
    assert_eq!(
        AppleSiliconProfile::classify_variant(
            CPUFAMILY_ARM_HIDRA,
            CPUSUBFAMILY_ARM_HS,
            "Apple M5",
            10
        ),
        Some(AppleSiliconVariant::M5)
    );
    assert_eq!(
        AppleSiliconProfile::classify_variant(
            CPUFAMILY_ARM_SOTRA,
            CPUSUBFAMILY_ARM_HS,
            "Apple M5 Pro",
            15
        ),
        Some(AppleSiliconVariant::M5Pro)
    );
    assert_eq!(
        AppleSiliconProfile::classify_variant(
            CPUFAMILY_ARM_SOTRA,
            CPUSUBFAMILY_ARM_HS,
            "Apple M5 Pro",
            18
        ),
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
            CPUSUBFAMILY_ARM_HA,
            "Apple M5 Ultra",
            36
        ),
        Some(AppleSiliconVariant::M5Ultra)
    );

    let m5 = AppleSiliconProfile::simulated(AppleSiliconVariant::M5);
    assert!(resolve_apple_cluster_threads(&m5, AppleClusterPreset::M5Perf, None).is_err());
    assert_eq!(
        resolve_apple_cluster_threads(&m5, AppleClusterPreset::M5Eff, None)
            .expect("m5-eff")
            .qos,
        AppleQosClass::Utility
    );

    let m5_pro = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Pro);
    assert!(resolve_apple_cluster_threads(&m5_pro, AppleClusterPreset::M5Eff, None).is_err());
    assert_eq!(
        resolve_apple_cluster_threads(&m5_pro, AppleClusterPreset::M5Super, None)
            .expect("m5-super")
            .threads,
        5
    );

    let m5_max = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Max);
    assert!(resolve_apple_cluster_threads(&m5_max, AppleClusterPreset::M5Eff, None).is_err());
    assert_eq!(
        resolve_apple_cluster_threads(&m5_max, AppleClusterPreset::M5All, None)
            .expect("m5-max all")
            .threads,
        18
    );

    let m5_ultra = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Ultra);
    assert!(resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Eff, None).is_err());
    assert_eq!(
        resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5All, None)
            .expect("m5-ultra all")
            .threads,
        36
    );
    assert_eq!(
        resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Super, None)
            .expect("m5-ultra super")
            .threads,
        12
    );
    assert_eq!(
        resolve_apple_cluster_threads(&m5_ultra, AppleClusterPreset::M5Perf, None)
            .expect("m5-ultra perf")
            .threads,
        24
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_live_macos_m5_pro_detection_and_bounded_memory() {
    let profile = AppleSiliconProfile::detect_host().expect("Apple M5 host detected");
    assert!(profile.total_cpus >= 10);
    assert!(profile.has_dotprod && profile.has_i8mm && profile.has_fp16 && profile.has_bf16);
    if profile.has_sme2 {
        assert_eq!(profile.sme_svl_bytes, 64);
    }

    let inspector = SystemMemoryInspector::new();
    let avail = inspector.available_memory_bytes().expect("avail ram");
    let memlock = inspector.rlimit_memlock_bytes().expect("bounded memlock");
    assert!(avail > 1024 * 1024);
    assert!(memlock < u64::MAX, "macOS RLIM_INFINITY must be bounded");
    assert!(memlock <= jero_core::ipc::shm::DEFAULT_LIMIT_MEMLOCK_BYTES);

    let aff = resolve_affinity(Some("auto"), None, Some(2)).expect("auto affinity");
    let pool = WorkerPool::new(aff).expect("worker pool");
    assert_eq!(pool.thread_count(), 2);
}

#[test]
fn test_security_negative_loopback_and_non_contiguous_stages() {
    assert!(validate_loopback_insecure("192.0.2.10:9000", "peer").is_err());
    assert!(validate_loopback_insecure("0.0.0.0:9000", "bind").is_err());
    assert!(validate_loopback_insecure("127.0.0.1:9000", "peer").is_ok());

    let r0 = LayerRange::new(0, 2).expect("0..2");
    let r1 = LayerRange::new(3, 4).expect("3..4");
    assert!(validate_contiguous_stages(&[r0, r1], 4).is_err());
    assert!(validate_contiguous_stages(&[r0, LayerRange::new(2, 4).expect("2..4")], 4).is_ok());
}

#[test]
fn test_standalone_cli_json_and_openai_http() {
    let (temp_dir1, model_path) = build_synthetic_4layer_gguf();
    let inspector = MockMemoryInspector::new(1 << 32, 1 << 32);
    let (weights, recipe, _) =
        LockedModelWeights::open_with_options(&model_path, 64, &inspector, true)
            .expect("open model");
    let aff = resolve_affinity(Some("auto"), None, Some(1)).expect("affinity");
    let pool = WorkerPool::new(aff).expect("pool");

    let cfg = StandaloneConfig {
        model_path: model_path.display().to_string(),
        prompt: Some("hello".to_owned()),
        max_tokens: 4,
        n_ctx: 64,
        raw_prompt: true,
        ignore_eos: true,
        repeat_penalty_millis: 1000,
        json: true,
        max_requests: None,
        hardware_summary: "test".to_owned(),
        cluster_label: "auto".to_owned(),
        recurrent_loops: None,
        recurrent_kv_mode: None,
    };
    let mut out = Vec::new();
    run_standalone(&cfg, &weights, recipe.as_ref(), &pool, None, &mut out).expect("standalone ok");
    let parsed: serde_json::Value = serde_json::from_slice(&out).expect("valid json");
    assert_eq!(parsed["mode"], "standalone");
    assert_eq!(parsed["generated_tokens"], 4);

    // Ephemeral OpenAI HTTP server test (/health + /v1/chat/completions)
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind http");
    let addr = listener.local_addr().expect("local addr");
    let http_cfg = StandaloneConfig {
        prompt: None,
        max_requests: Some(2),
        ..cfg
    };
    let server_handle = std::thread::spawn(move || {
        let mut sink = Vec::new();
        run_standalone(
            &http_cfg,
            &weights,
            recipe.as_ref(),
            &pool,
            Some(listener),
            &mut sink,
        )
        .expect("openai serve");
    });

    let mut s1 = TcpStream::connect(addr).expect("connect health");
    s1.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("send health");
    let mut resp1 = String::new();
    s1.read_to_string(&mut resp1).expect("read health");
    assert!(resp1.contains("200 OK") && resp1.contains("\"ok\""));

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#;
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut s2 = TcpStream::connect(addr).expect("connect chat");
    s2.write_all(req2.as_bytes()).expect("send chat");
    let mut resp2 = String::new();
    s2.read_to_string(&mut resp2).expect("read chat");
    assert!(resp2.contains("200 OK") && resp2.contains("\"chat.completion\""));
    server_handle.join().expect("join server");
    let _ = std::fs::remove_dir_all(temp_dir1);
}

#[test]
fn test_standalone_openai_400_on_ctx_overflow_and_stop_trimming() {
    use jero_engine::standalone::trim_matched_stop_sequence;
    let mut txt = "Answer: ok\nTask: next".to_owned();
    assert!(trim_matched_stop_sequence(
        &mut txt,
        &["\nTask:".to_owned(), "<|im_end|>".to_owned()]
    ));
    assert_eq!(txt, "Answer: ok");

    let (temp_dir, model_path) = build_synthetic_4layer_gguf();
    let inspector = MockMemoryInspector::new(1 << 32, 1 << 32);
    let (weights, recipe, _) =
        LockedModelWeights::open_with_options(&model_path, 32, &inspector, true)
            .expect("open model");
    let aff = resolve_affinity(Some("auto"), None, Some(1)).expect("affinity");
    let pool = WorkerPool::with_coordination(aff, jero_core::CoordinationProfile::Rayon)
        .expect("rayon pool");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind http");
    let addr = listener.local_addr().expect("addr");
    let cfg = StandaloneConfig {
        model_path: model_path.display().to_string(),
        prompt: None,
        max_tokens: 4,
        n_ctx: 16,
        raw_prompt: false,
        ignore_eos: false,
        repeat_penalty_millis: 1100,
        json: true,
        max_requests: Some(2),
        hardware_summary: "test".to_owned(),
        cluster_label: "auto".to_owned(),
        recurrent_loops: None,
        recurrent_kv_mode: None,
    };
    let server_handle = std::thread::spawn(move || {
        let mut sink = Vec::new();
        run_standalone(
            &cfg,
            &weights,
            recipe.as_ref(),
            &pool,
            Some(listener),
            &mut sink,
        )
        .expect("openai serve");
    });

    // Prompt exceeds n_ctx=16 -> HTTP 400 cleanly without crashing the server loop.
    let too_long = "a".repeat(32);
    let body1 = format!(r#"{{"prompt":"{too_long}","max_tokens":4}}"#);
    let req1 = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body1}",
        body1.len()
    );
    let mut s1 = TcpStream::connect(addr).expect("connect 1");
    s1.write_all(req1.as_bytes()).expect("write 1");
    let mut resp1 = String::new();
    s1.read_to_string(&mut resp1).expect("read 1");
    assert!(resp1.contains("400 Bad Request"), "got: {resp1}");

    // Second request reuses persistent KV/engine cleanly.
    let body2 = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"repeat_penalty":1.1,"chat_template_kwargs":{"enable_thinking":false}}"#;
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body2}",
        body2.len()
    );
    let mut s2 = TcpStream::connect(addr).expect("connect 2");
    s2.write_all(req2.as_bytes()).expect("write 2");
    let mut resp2 = String::new();
    s2.read_to_string(&mut resp2).expect("read 2");
    assert!(
        resp2.contains("200 OK") && resp2.contains("\"chat.completion\""),
        "got: {resp2}"
    );
    server_handle.join().expect("join");
    let _ = std::fs::remove_dir_all(temp_dir);
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn test_mtls_pipeline_parity_synthetic_and_llama_and_untrusted_rejection() {
    let certs = generate_mtls_certs("mtls_parity");

    for (label, (temp_dir2, model_path), prompt_tokens) in [
        (
            "synthetic",
            build_synthetic_4layer_gguf(),
            vec![1_u32, 3, 5],
        ),
        ("llama", build_llama_4layer_gguf(), vec![1_u32, 4, 7]),
    ] {
        let inspector = MockMemoryInspector::new(1 << 32, 1 << 32);
        let (weights, recipe, _) =
            LockedModelWeights::open_with_options(&model_path, 64, &inspector, true)
                .expect("open model");
        let weights_arc = Arc::new(weights);
        let recipe_arc: Arc<dyn ArchRecipe> = Arc::from(recipe);
        let pool_aff = resolve_affinity(Some("auto"), None, Some(1)).expect("aff");
        let pool = WorkerPool::new(pool_aff).expect("pool");

        // 1. Standalone baseline token IDs
        let mut baseline_out = Vec::new();
        let sa_cfg = StandaloneConfig {
            model_path: model_path.display().to_string(),
            prompt: Some("abc".to_owned()),
            max_tokens: 5,
            n_ctx: 64,
            raw_prompt: true,
            ignore_eos: true,
            repeat_penalty_millis: 1000,
            json: true,
            max_requests: None,
            hardware_summary: "baseline".to_owned(),
            cluster_label: "auto".to_owned(),
            recurrent_loops: None,
            recurrent_kv_mode: None,
        };
        run_standalone(
            &sa_cfg,
            weights_arc.as_ref(),
            recipe_arc.as_ref(),
            &pool,
            None,
            &mut baseline_out,
        )
        .expect("baseline run");
        let base_json: serde_json::Value =
            serde_json::from_slice(&baseline_out).expect("baseline json");
        let _ = base_json;

        // Directly run full 0..4 executor for exact token sequence comparison on `prompt_tokens`.
        let mut full_exec = jero_engine::distributed::PipelineStageExecutor::try_new(
            Arc::clone(&weights_arc),
            Arc::clone(&recipe_arc),
            LayerRange::new(0, 4).expect("0..4"),
            64,
        )
        .expect("full exec");
        let full_res = full_exec
            .generate_full(&prompt_tokens, 5, &[], true, &pool)
            .expect("full generate");

        // 2. Start mTLS RPC server hosting shard 2..4
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind shard server");
        let addr = listener.local_addr().expect("shard addr").to_string();
        let srv_cfg = RpcServerConfig {
            bind_addr: addr.clone(),
            layer_range: Some(LayerRange::new(2, 4).expect("2..4")),
            n_ctx: 64,
            node_id: format!("shard-{label}"),
            hardware_summary: "test-peer".to_owned(),
            tls: Some(TlsServerSettings {
                ca_path: certs.ca_path.clone(),
                cert_path: certs.server_cert.clone(),
                key_path: certs.server_key.clone(),
            }),
            insecure_loopback: false,
            max_connections: Some(2),
        };
        let srv_pool = WorkerPool::new(resolve_affinity(Some("auto"), None, Some(1)).expect("aff"))
            .expect("srv pool");
        let srv_w = Arc::clone(&weights_arc);
        let srv_r = Arc::clone(&recipe_arc);
        let srv_task = tokio::spawn(async move {
            let mut sink = Vec::new();
            run_rpc_server(srv_cfg, listener, srv_w, srv_r, srv_pool, &mut sink).await
        });

        let tok = StandaloneTokenizer::byte_fallback(
            jero_engine::distributed::pipeline::model_vocab_size(weights_arc.as_ref()),
        );
        let coord_cfg = DistributedConfig {
            peers: vec![addr.clone()],
            local_layers: Some(LayerRange::new(0, 2).expect("0..2")),
            layer_split: None,
            remote_full: false,
            prompt: None,
            max_tokens: 5,
            n_ctx: 64,
            raw_prompt: true,
            ignore_eos: true,
            repeat_penalty_millis: 1000,
            json: true,
            max_requests: None,
            tls: Some(TlsClientSettings {
                ca_path: certs.ca_path.clone(),
                cert_path: certs.client_cert.clone(),
                key_path: certs.client_key.clone(),
                server_name: Some("localhost".to_owned()),
            }),
            insecure_loopback: false,
            hardware_summary: "local".to_owned(),
            cluster_label: "auto".to_owned(),
        };
        let mut coord = DistributedCoordinator::connect(
            &coord_cfg,
            Arc::clone(&weights_arc),
            Arc::clone(&recipe_arc),
            tok.clone(),
        )
        .await
        .expect("mtls pipeline connect");
        let pipe_res = coord
            .generate_tokens(&prompt_tokens, 5)
            .await
            .expect("mtls pipeline generate");
        assert_eq!(
            pipe_res.token_ids, full_res.tokens,
            "{label} 2-stage mTLS pipeline tokens must match full 0..4 execution"
        );

        // 3. Untrusted client certificate must fail closed during mTLS handshake.
        let rogue_cfg = DistributedConfig {
            tls: Some(TlsClientSettings {
                ca_path: certs.ca_path.clone(),
                cert_path: certs.untrusted_cert.clone(),
                key_path: certs.untrusted_key.clone(),
                server_name: Some("localhost".to_owned()),
            }),
            ..coord_cfg
        };
        assert!(
            DistributedCoordinator::connect(&rogue_cfg, weights_arc, recipe_arc, tok)
                .await
                .is_err(),
            "{label} server must reject untrusted client certificate"
        );
        drop(coord);
        let _ = srv_task.await;
        let _ = std::fs::remove_dir_all(temp_dir2);
    }

    // 4. Real mTLS --remote-full parity test on 4-layer llama
    let (temp_dir3, model_path) = build_llama_4layer_gguf();
    let inspector = MockMemoryInspector::new(1 << 32, 1 << 32);
    let (weights, recipe, _) =
        LockedModelWeights::open_with_options(&model_path, 64, &inspector, true)
            .expect("open llama");
    let weights_arc = Arc::new(weights);
    let recipe_arc: Arc<dyn ArchRecipe> = Arc::from(recipe);
    let pool =
        WorkerPool::new(resolve_affinity(Some("auto"), None, Some(1)).expect("aff")).expect("pool");
    let mut full_exec = jero_engine::distributed::PipelineStageExecutor::try_new(
        Arc::clone(&weights_arc),
        Arc::clone(&recipe_arc),
        LayerRange::new(0, 4).expect("0..4"),
        64,
    )
    .expect("full exec");
    let expected = full_exec
        .generate_full(&[2, 5, 8], 5, &[], true, &pool)
        .expect("expected full");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind remote-full");
    let addr = listener.local_addr().expect("addr").to_string();
    let srv_cfg = RpcServerConfig {
        bind_addr: addr.clone(),
        layer_range: None,
        n_ctx: 64,
        node_id: "remote-full".to_owned(),
        hardware_summary: "test-remote".to_owned(),
        tls: Some(TlsServerSettings {
            ca_path: certs.ca_path.clone(),
            cert_path: certs.server_cert.clone(),
            key_path: certs.server_key.clone(),
        }),
        insecure_loopback: false,
        max_connections: Some(2),
    };
    let srv_pool = WorkerPool::new(resolve_affinity(Some("auto"), None, Some(1)).expect("aff"))
        .expect("srv pool");
    let srv_w = Arc::clone(&weights_arc);
    let srv_r = Arc::clone(&recipe_arc);
    let srv_task = tokio::spawn(async move {
        let mut sink = Vec::new();
        run_rpc_server(srv_cfg, listener, srv_w, srv_r, srv_pool, &mut sink).await
    });

    let tok = StandaloneTokenizer::byte_fallback(24);
    let remote_cfg = DistributedConfig {
        peers: vec![addr],
        local_layers: None,
        layer_split: None,
        remote_full: true,
        prompt: None,
        max_tokens: 5,
        n_ctx: 64,
        raw_prompt: true,
        ignore_eos: true,
        repeat_penalty_millis: 1000,
        json: true,
        max_requests: None,
        tls: Some(TlsClientSettings {
            ca_path: certs.ca_path.clone(),
            cert_path: certs.client_cert.clone(),
            key_path: certs.client_key.clone(),
            server_name: Some("localhost".to_owned()),
        }),
        insecure_loopback: false,
        hardware_summary: "local".to_owned(),
        cluster_label: "auto".to_owned(),
    };
    let mut coord = DistributedCoordinator::connect(
        &remote_cfg,
        Arc::clone(&weights_arc),
        Arc::clone(&recipe_arc),
        tok.clone(),
    )
    .await
    .expect("remote-full connect");
    let remote_res = coord
        .generate_tokens(&[2, 5, 8], 5)
        .await
        .expect("remote-full generate");
    assert_eq!(remote_res.token_ids, expected.tokens);
    assert_eq!(remote_res.mode, "remote-full");
    drop(coord);

    // 5. Same full-model 0..4 RPC server must also dynamically serve --layer-split 2 (2..4 shard).
    let split_cfg = DistributedConfig {
        local_layers: None,
        layer_split: Some(2),
        remote_full: false,
        ..remote_cfg
    };
    let mut split_coord = DistributedCoordinator::connect(&split_cfg, weights_arc, recipe_arc, tok)
        .await
        .expect("dynamic sub-range split connect");
    let split_res = split_coord
        .generate_tokens(&[2, 5, 8], 5)
        .await
        .expect("dynamic sub-range split generate");
    assert_eq!(split_res.token_ids, expected.tokens);
    assert_eq!(split_res.mode, "pipeline");
    drop(split_coord);
    let _ = srv_task.await;
    let _ = std::fs::remove_dir_all(temp_dir3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[allow(clippy::too_many_lines)]
async fn test_distributed_serve_openai_bridge_chat_completions() {
    use jero_engine::distributed::run_distributed;

    let certs = generate_mtls_certs("dist_openai_bridge");
    let (temp_dir, model_path) = build_llama_4layer_gguf();
    let inspector = MockMemoryInspector::new(1 << 32, 1 << 32);
    let (weights, recipe, _) =
        LockedModelWeights::open_with_options(&model_path, 64, &inspector, true)
            .expect("open llama");
    let weights_arc = Arc::new(weights);
    let recipe_arc: Arc<dyn ArchRecipe> = Arc::from(recipe);

    let rpc_listener = TcpListener::bind("127.0.0.1:0").expect("bind rpc");
    let rpc_addr = rpc_listener.local_addr().expect("rpc addr").to_string();
    let srv_cfg = RpcServerConfig {
        bind_addr: rpc_addr.clone(),
        layer_range: None,
        n_ctx: 64,
        node_id: "bridge-test-rpc".to_owned(),
        hardware_summary: "test-remote".to_owned(),
        tls: Some(TlsServerSettings {
            ca_path: certs.ca_path.clone(),
            cert_path: certs.server_cert.clone(),
            key_path: certs.server_key.clone(),
        }),
        insecure_loopback: false,
        max_connections: Some(4),
    };
    let srv_pool = WorkerPool::new(resolve_affinity(Some("auto"), None, Some(1)).expect("aff"))
        .expect("srv pool");
    let srv_w = Arc::clone(&weights_arc);
    let srv_r = Arc::clone(&recipe_arc);
    let srv_task = tokio::spawn(async move {
        let mut sink = Vec::new();
        run_rpc_server(srv_cfg, rpc_listener, srv_w, srv_r, srv_pool, &mut sink).await
    });

    for (label, layer_split, remote_full) in [
        ("remote_full", None, true),
        ("layer_split_2", Some(2), false),
    ] {
        let http_listener = TcpListener::bind("127.0.0.1:0").expect("bind http");
        let http_addr = http_listener.local_addr().expect("http addr");
        let dist_cfg = DistributedConfig {
            peers: vec![rpc_addr.clone()],
            local_layers: None,
            layer_split,
            remote_full,
            prompt: None,
            max_tokens: 4,
            n_ctx: 64,
            raw_prompt: true,
            ignore_eos: true,
            repeat_penalty_millis: 1000,
            json: false,
            max_requests: Some(1),
            tls: Some(TlsClientSettings {
                ca_path: certs.ca_path.clone(),
                cert_path: certs.client_cert.clone(),
                key_path: certs.client_key.clone(),
                server_name: Some("localhost".to_owned()),
            }),
            insecure_loopback: false,
            hardware_summary: "local".to_owned(),
            cluster_label: "auto".to_owned(),
        };
        let client = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let body = r#"{"model":"synthetic","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"repeat_penalty":1.1}"#;
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let mut stream = TcpStream::connect(http_addr).expect("connect http");
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .expect("timeout");
            stream.write_all(req.as_bytes()).expect("write req");
            stream.flush().expect("flush");
            let mut resp = String::new();
            stream.read_to_string(&mut resp).expect("read resp");
            resp
        });
        let pool = WorkerPool::new(resolve_affinity(Some("auto"), None, Some(1)).expect("aff"))
            .expect("pool");
        let mut sink = Vec::new();
        run_distributed(
            &dist_cfg,
            Arc::clone(&weights_arc),
            Arc::clone(&recipe_arc),
            &pool,
            Some(http_listener),
            &mut sink,
        )
        .await
        .expect("run_distributed serve_openai");
        let resp = client.join().expect("client thread");
        assert!(
            resp.starts_with("HTTP/1.1 200 OK"),
            "{label}: unexpected response: {resp}"
        );
        let (_, json_body) = resp.split_once("\r\n\r\n").expect("http body");
        let parsed: serde_json::Value = serde_json::from_str(json_body).expect("json body");
        assert!(
            parsed["choices"][0]["message"]["content"].is_string(),
            "{label}: missing content: {parsed}"
        );
        assert_eq!(parsed["usage"]["completion_tokens"].as_u64(), Some(3));
    }
    drop(srv_task);
    let _ = std::fs::remove_dir_all(temp_dir);
}

#[test]
fn unified_apple_m5_pools_dispatch_forward_lanes_while_k3_x100_fails_closed_on_a100() {
    use jero_engine::affinity::{MockCpuTopology, resolve_affinity_with};
    use jero_engine::forward::{
        ForwardModel, Lane, MatKernel, PlacementPlan, measure_memory_bandwidth, measure_peak_macs,
    };

    let m5_pro = AppleSiliconProfile::simulated(AppleSiliconVariant::M5Pro);
    let model = ForwardModel::new(42, 32);

    for (preset, expected_threads) in [
        (AppleClusterPreset::M5All, 15_usize),
        (AppleClusterPreset::M5Super, 5_usize),
        (AppleClusterPreset::M5Perf, 10_usize),
    ] {
        let resolved =
            resolve_apple_cluster_threads(&m5_pro, preset, None).expect("resolve m5 preset");
        assert_eq!(resolved.threads, expected_threads);
        let mask = resolved
            .assigned_cores
            .iter()
            .filter(|&&c| c < 64)
            .fold(0_u64, |acc, &c| acc | (1_u64 << c));
        let aff = jero_engine::affinity::ResolvedAffinity {
            cluster: None,
            selection: None,
            vlen_domain: jero_engine::affinity::VlenDomain::Heterogeneous,
            effective_mask: mask,
            threads: resolved.threads,
            assigned_cores: resolved.assigned_cores,
            x100_cores: Vec::new(),
            a100_cores: Vec::new(),
        };
        assert!(aff.is_unified_non_k3());

        for profile in [
            jero_core::CoordinationProfile::Spin,
            jero_core::CoordinationProfile::Rayon,
        ] {
            let pool =
                WorkerPool::with_coordination(aff.clone(), profile).expect("spawn unified pool");
            let live = pool.verify_live_affinities().expect("verify unified pool");
            assert_eq!(live.len(), expected_threads);
            let peak_x =
                measure_peak_macs(&pool, Lane::X100, MatKernel::Vector).expect("peak x100");
            let peak_a =
                measure_peak_macs(&pool, Lane::A100, MatKernel::Vector).expect("peak a100");
            let bw_x = measure_memory_bandwidth(&pool, Lane::X100).expect("bw x100");
            let bw_a = measure_memory_bandwidth(&pool, Lane::A100).expect("bw a100");
            assert!(peak_x > 0.0 && peak_a > 0.0 && bw_x > 0.0 && bw_a > 0.0);

            let summary = model
                .evaluate(
                    &pool,
                    MatKernel::Vector,
                    &PlacementPlan::single(Lane::X100),
                    &[1, 2, 3],
                    2,
                )
                .expect("evaluate forward model on unified pool");
            assert_eq!(summary.generated_tokens.len(), 2);
        }
    }

    let mock_k3 =
        resolve_affinity_with(Some("x100"), None, Some(2), &MockCpuTopology::spacemit_k3())
            .expect("resolve mock k3 x100");
    assert!(!mock_k3.is_unified_non_k3());

    if let Ok(live_x100) = resolve_affinity(Some("x100"), None, Some(1)) {
        assert!(!live_x100.is_unified_non_k3());
        let k3_pool = WorkerPool::new(live_x100).expect("spawn k3 x100 pool");
        let err = measure_peak_macs(&k3_pool, Lane::A100, MatKernel::Vector)
            .expect_err("k3 x100 pool must reject A100 lane");
        assert!(err.to_string().contains("no 'a100' workers"));
    }
}

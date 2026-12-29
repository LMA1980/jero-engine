//! Subprocess 2-process loopback parity tests for `jero-engine --distributed` (`#401`).
//!
//! Spawns real `jero-engine` CLI binaries over both `rustls` mutual TLS and `--insecure-loopback`
//! to verify bit-exact token-ID parity and telemetry reporting (`bytes_per_token`,
//! `rpc_roundtrip_ms_p50`) against `--standalone`.

#![cfg(not(miri))]

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use jero_core::{GgufValue, QuantType};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, IsCa, Issuer, KeyPair, SanType,
};
use serde_json::Value;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "jero_m14_parity_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn wait_success(&mut self) {
        if let Some(mut c) = self.0.take() {
            let status = c.wait().expect("wait rpc child");
            assert!(status.success(), "rpc child exited with {status}");
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

struct EphemeralMtls {
    ca_path: PathBuf,
    server_cert: PathBuf,
    server_key: PathBuf,
    client_cert: PathBuf,
    client_key: PathBuf,
}

fn generate_mtls(dir: &Path) -> EphemeralMtls {
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let mut ca_dn = DistinguishedName::new();
    ca_dn.push(DnType::CommonName, "Jero M14 Parity CA");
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

    let ca_path = dir.join("ca.pem");
    let server_cert = dir.join("server.pem");
    let server_key = dir.join("server.key");
    let client_cert = dir.join("client.pem");
    let client_key = dir.join("client.key");

    std::fs::write(&ca_path, ca_cert.pem()).expect("write ca");
    std::fs::write(&server_cert, srv_cert.pem()).expect("write server cert");
    std::fs::write(&server_key, srv_key.serialize_pem()).expect("write server key");
    std::fs::write(&client_cert, cli_cert.pem()).expect("write client cert");
    std::fs::write(&client_key, cli_key.serialize_pem()).expect("write client key");

    EphemeralMtls {
        ca_path,
        server_cert,
        server_key,
        client_cert,
        client_key,
    }
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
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
fn build_llama_4layer_gguf(dir: &Path) -> PathBuf {
    const ALIGN: usize = 32;
    let path = dir.join("llama4_parity.gguf");
    let h = 32_usize;
    let ffn = 64_usize;
    let vocab = 32_usize;
    let ones: Vec<u8> = (0..h).flat_map(|_| 1.0_f32.to_le_bytes()).collect();

    let mut owned: Vec<(String, QuantType, Vec<usize>, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            QuantType::F32,
            vec![h, vocab],
            make_f32_bytes(vocab * h, 11),
        ),
        (
            "output_norm.weight".to_owned(),
            QuantType::F32,
            vec![h],
            ones.clone(),
        ),
        (
            "output.weight".to_owned(),
            QuantType::F32,
            vec![h, vocab],
            make_f32_bytes(vocab * h, 23),
        ),
    ];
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

    let kvs: &[(&str, GgufValue<'_>)] = &[
        ("general.architecture", GgufValue::String("llama")),
        ("general.alignment", GgufValue::Uint32(32)),
        ("llama.block_count", GgufValue::Uint32(4)),
        ("llama.embedding_length", GgufValue::Uint32(32)),
        ("llama.feed_forward_length", GgufValue::Uint32(64)),
        ("llama.attention.head_count", GgufValue::Uint32(4)),
        ("llama.attention.head_count_kv", GgufValue::Uint32(4)),
        ("llama.context_length", GgufValue::Uint32(64)),
        ("llama.vocab_size", GgufValue::Uint32(32)),
        ("llama.rope.freq_base", GgufValue::Float32(10_000.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        ),
    ];

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(&(owned.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        write_gguf_string(&mut buf, k);
        match v {
            GgufValue::Uint32(n) => {
                buf.extend_from_slice(&4_u32.to_le_bytes());
                buf.extend_from_slice(&n.to_le_bytes());
            }
            GgufValue::Float32(f) => {
                buf.extend_from_slice(&6_u32.to_le_bytes());
                buf.extend_from_slice(&f.to_le_bytes());
            }
            GgufValue::String(s) => {
                buf.extend_from_slice(&8_u32.to_le_bytes());
                write_gguf_string(&mut buf, s);
            }
            other => panic!("unsupported test kv: {other:?}"),
        }
    }

    let mut offset = 0_usize;
    for (name, _, shape, bytes) in &owned {
        write_gguf_string(&mut buf, name);
        buf.extend_from_slice(&u32::try_from(shape.len()).expect("rank").to_le_bytes());
        for &d in shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0_u32.to_le_bytes());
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
    for (_, _, _, bytes) in &owned {
        buf.extend_from_slice(bytes);
        let pad = bytes.len() % ALIGN;
        if pad != 0 {
            buf.resize(buf.len() + (ALIGN - pad), 0);
        }
    }
    std::fs::write(&path, buf).expect("write llama4 gguf");
    path
}

fn spawn_rpc_listener(args: &[String]) -> (ChildGuard, String) {
    let bin = env!("CARGO_BIN_EXE_jero-engine");
    let mut child = Command::new(bin)
        .args(args)
        .env("JERO_ENGINE_ENFORCE_LANDLOCK", "false")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jero-engine --rpc-listen");
    let stdout = child.stdout.take().expect("rpc stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read rpc listen line");
    assert!(n > 0, "rpc listener exited before printing listen address");
    let addr = line
        .trim()
        .strip_prefix("JERO_RPC_LISTEN_ADDR=")
        .unwrap_or_else(|| panic!("unexpected rpc startup line: {line:?}"))
        .to_owned();
    (ChildGuard::new(child), addr)
}

fn run_json_cli(args: &[String]) -> Value {
    let bin = env!("CARGO_BIN_EXE_jero-engine");
    let output = Command::new(bin)
        .args(args)
        .env("JERO_ENGINE_ENFORCE_LANDLOCK", "false")
        .output()
        .expect("run jero-engine cli");
    assert!(
        output.status.success(),
        "jero-engine failed ({:?})\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("parse json output")
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end test runs standalone, mTLS layer-split, and loopback remote-full sequentially"
)]
fn test_two_process_mtls_pipeline_and_loopback_remote_full_parity() {
    let tmp = TempDirGuard::new("cli");
    let model = build_llama_4layer_gguf(tmp.path());
    let model_s = model.display().to_string();
    let certs = generate_mtls(tmp.path());

    // 1. Standalone baseline
    let baseline = run_json_cli(&[
        "--standalone".to_owned(),
        "--model".to_owned(),
        model_s.clone(),
        "--prompt".to_owned(),
        "test prompt".to_owned(),
        "--raw-prompt".to_owned(),
        "--ignore-eos".to_owned(),
        "--max-tokens".to_owned(),
        "16".to_owned(),
        "--n-ctx".to_owned(),
        "64".to_owned(),
        "--no-mlock".to_owned(),
        "--cluster".to_owned(),
        "auto".to_owned(),
        "--threads".to_owned(),
        "2".to_owned(),
        "--json".to_owned(),
    ]);
    let expected_ids = baseline["generated_token_ids"]
        .as_array()
        .expect("token array")
        .clone();
    assert_eq!(expected_ids.len(), 16);

    // 2. Two-process mTLS --layer-split 2 parity + telemetry check
    let (mut shard_srv, shard_addr) = spawn_rpc_listener(&[
        "--rpc-listen".to_owned(),
        "127.0.0.1:0".to_owned(),
        "--layer-range".to_owned(),
        "2..4".to_owned(),
        "--model".to_owned(),
        model_s.clone(),
        "--n-ctx".to_owned(),
        "64".to_owned(),
        "--no-mlock".to_owned(),
        "--cluster".to_owned(),
        "auto".to_owned(),
        "--threads".to_owned(),
        "2".to_owned(),
        "--tls-ca".to_owned(),
        certs.ca_path.display().to_string(),
        "--tls-cert".to_owned(),
        certs.server_cert.display().to_string(),
        "--tls-key".to_owned(),
        certs.server_key.display().to_string(),
        "--max-requests".to_owned(),
        "1".to_owned(),
    ]);
    let pipe_json = run_json_cli(&[
        "--distributed".to_owned(),
        "--peer".to_owned(),
        shard_addr,
        "--layer-split".to_owned(),
        "2".to_owned(),
        "--model".to_owned(),
        model_s.clone(),
        "--prompt".to_owned(),
        "test prompt".to_owned(),
        "--raw-prompt".to_owned(),
        "--ignore-eos".to_owned(),
        "--max-tokens".to_owned(),
        "16".to_owned(),
        "--n-ctx".to_owned(),
        "64".to_owned(),
        "--no-mlock".to_owned(),
        "--cluster".to_owned(),
        "auto".to_owned(),
        "--threads".to_owned(),
        "2".to_owned(),
        "--tls-ca".to_owned(),
        certs.ca_path.display().to_string(),
        "--tls-cert".to_owned(),
        certs.client_cert.display().to_string(),
        "--tls-key".to_owned(),
        certs.client_key.display().to_string(),
        "--tls-server-name".to_owned(),
        "localhost".to_owned(),
        "--json".to_owned(),
    ]);
    shard_srv.wait_success();
    assert_eq!(pipe_json["mode"], "distributed-pipeline");
    assert_eq!(
        pipe_json["generated_token_ids"]
            .as_array()
            .expect("pipe tokens"),
        &expected_ids,
        "2-process mTLS pipeline token IDs must match standalone bit-for-bit"
    );
    assert!(
        pipe_json["bytes_per_token"].as_u64().unwrap_or(0) > 0,
        "bytes_per_token must be > 0: {pipe_json}"
    );
    assert!(
        pipe_json["rpc_roundtrip_ms_p50"].as_f64().unwrap_or(0.0) > 0.0,
        "rpc_roundtrip_ms_p50 must be > 0: {pipe_json}"
    );

    // 3. Two-process --insecure-loopback --remote-full parity
    let (mut full_srv, full_addr) = spawn_rpc_listener(&[
        "--rpc-listen".to_owned(),
        "127.0.0.1:0".to_owned(),
        "--model".to_owned(),
        model_s.clone(),
        "--n-ctx".to_owned(),
        "64".to_owned(),
        "--no-mlock".to_owned(),
        "--cluster".to_owned(),
        "auto".to_owned(),
        "--threads".to_owned(),
        "2".to_owned(),
        "--insecure-loopback".to_owned(),
        "--max-requests".to_owned(),
        "1".to_owned(),
    ]);
    let remote_json = run_json_cli(&[
        "--distributed".to_owned(),
        "--remote-full".to_owned(),
        "--peer".to_owned(),
        full_addr,
        "--model".to_owned(),
        model_s,
        "--prompt".to_owned(),
        "test prompt".to_owned(),
        "--raw-prompt".to_owned(),
        "--ignore-eos".to_owned(),
        "--max-tokens".to_owned(),
        "16".to_owned(),
        "--n-ctx".to_owned(),
        "64".to_owned(),
        "--no-mlock".to_owned(),
        "--cluster".to_owned(),
        "auto".to_owned(),
        "--threads".to_owned(),
        "2".to_owned(),
        "--insecure-loopback".to_owned(),
        "--json".to_owned(),
    ]);
    full_srv.wait_success();
    assert_eq!(remote_json["mode"], "distributed-remote-full");
    assert_eq!(
        remote_json["generated_token_ids"]
            .as_array()
            .expect("remote tokens"),
        &expected_ids,
        "2-process loopback remote-full token IDs must match standalone bit-for-bit"
    );
}

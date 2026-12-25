//! Standalone in-process execution mode (`--standalone`) with CLI prompt and `OpenAI` HTTP/1.1 API.
//!
//! Eliminates control-plane daemon dependencies for direct single-node inference on Apple M5 /
//! M5 Pro / M5 Max laptops and `SpacemiT` K3 boards.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use jero_core::{ArchRecipe, GgufFile, K3Error};
use jero_tokenizer::{GgufTokenizer, Tokenizer};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::affinity::WorkerPool;
use crate::chat_template::discover_stop_token_ids;
use crate::engine::{GenerationConfig, SinglePromptEngine, StopReason};
use crate::kv::SingleSlotKvArena;
use crate::weights::LockedModelWeights;

/// Tokenizer wrapper supporting embedded GGUF tokenizers plus deterministic byte fallback for
/// minimal synthetic GGUF checkpoints that omit `tokenizer.ggml.tokens`.
#[derive(Debug, Clone)]
pub struct StandaloneTokenizer {
    inner: Option<GgufTokenizer>,
    vocab_size: usize,
    stop_ids: Vec<u32>,
}

impl StandaloneTokenizer {
    /// Creates a deterministic byte-modulo fallback tokenizer sized to `vocab_size`.
    #[must_use]
    pub fn byte_fallback(vocab_size: usize) -> Self {
        Self {
            inner: None,
            vocab_size: vocab_size.max(1),
            stop_ids: Vec::new(),
        }
    }

    /// Encodes `text` into token IDs (never panicking on empty or arbitrary UTF-8 input).
    #[must_use]
    pub fn encode(&self, text: &str, raw_prompt: bool) -> Vec<u32> {
        let _ = raw_prompt;
        if let Some(ref tok) = self.inner
            && let Ok(encoded) = tok.encode(text)
            && !encoded.is_empty()
        {
            return encoded;
        }
        if text.is_empty() {
            return vec![1 % u32::try_from(self.vocab_size).unwrap_or(1).max(1)];
        }
        let vmod = u32::try_from(self.vocab_size).unwrap_or(u32::MAX).max(1);
        text.bytes().map(|b| u32::from(b) % vmod).collect()
    }

    /// Decodes token IDs back to UTF-8 text.
    #[must_use]
    pub fn decode(&self, token_ids: &[u32]) -> String {
        if let Some(ref tok) = self.inner
            && let Ok(decoded) = tok.decode(token_ids)
        {
            return decoded;
        }
        token_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Returns discovered EOS/stop token IDs.
    #[must_use]
    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_ids
    }
}

/// Loads an embedded [`GgufTokenizer`] when present or falls back to byte-modulo tokenization.
#[must_use]
pub fn load_standalone_tokenizer(
    weights: &LockedModelWeights,
    vocab_size: usize,
) -> StandaloneTokenizer {
    if let Ok(gguf) = GgufFile::parse(weights.as_bytes())
        && let Ok(tok) = GgufTokenizer::from_gguf(&gguf)
    {
        let stop_ids = discover_stop_token_ids(&tok);
        return StandaloneTokenizer {
            inner: Some(tok),
            vocab_size: vocab_size.max(1),
            stop_ids,
        };
    }
    StandaloneTokenizer::byte_fallback(vocab_size)
}

/// Configuration for running `jero-engine --standalone`.
#[derive(Debug, Clone)]
pub struct StandaloneConfig {
    /// Model file path (used to label `OpenAI` `model` identifier).
    pub model_path: String,
    /// Optional single-prompt text input.
    pub prompt: Option<String>,
    /// Maximum tokens to generate per prompt.
    pub max_tokens: usize,
    /// Context window capacity in tokens.
    pub n_ctx: usize,
    /// Skip chat template wrapping when `true`.
    pub raw_prompt: bool,
    /// Suppress early EOS stopping when `true`.
    pub ignore_eos: bool,
    /// Emit structured JSON output for single-prompt CLI mode.
    pub json: bool,
    /// Optional request limit for `--serve-openai`.
    pub max_requests: Option<usize>,
    /// Hardware summary reported in JSON output and `/health`.
    pub hardware_summary: String,
    /// Cluster label reported in JSON output and `/health`.
    pub cluster_label: String,
}

/// Executes standalone single-prompt generation or OpenAI-compatible HTTP serving.
///
/// # Errors
/// Returns [`K3Error`] on missing mode flags, KV cache allocation failure, or forward errors.
#[allow(clippy::too_many_lines)]
pub fn run_standalone<W: Write>(
    config: &StandaloneConfig,
    weights: &LockedModelWeights,
    recipe: &dyn ArchRecipe,
    pool: &WorkerPool,
    openai_listener: Option<TcpListener>,
    mut out: W,
) -> Result<(), K3Error> {
    let vocab_size = crate::distributed::pipeline::model_vocab_size(weights);
    let tokenizer = load_standalone_tokenizer(weights, vocab_size);
    let model_id = Path::new(&config.model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("jero-local-model")
        .to_owned();

    if let Some(listener) = openai_listener {
        return serve_openai_with_callback(
            &listener,
            &model_id,
            &config.hardware_summary,
            &config.cluster_label,
            "standalone",
            config.max_requests,
            config.max_tokens,
            &mut out,
            |prompt, max_toks| {
                let ids = tokenizer.encode(prompt, config.raw_prompt);
                let (gen_ids, stop, _pf_ms, _dc_ms) = run_single_generation(
                    weights,
                    recipe,
                    pool,
                    &ids,
                    max_toks,
                    config.n_ctx,
                    vocab_size,
                    tokenizer.stop_token_ids(),
                    config.ignore_eos,
                )?;
                let text = tokenizer.decode(&gen_ids);
                Ok((ids.len(), gen_ids, text, stop))
            },
        );
    }

    let prompt = config
        .prompt
        .as_deref()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "standalone".to_owned(),
            reason: "standalone mode requires either --prompt <text> or --serve-openai <ip:port>"
                .to_owned(),
        })?;
    let prompt_ids = tokenizer.encode(prompt, config.raw_prompt);
    let (gen_ids, stop_reason, prefill_ms, decode_ms) = run_single_generation(
        weights,
        recipe,
        pool,
        &prompt_ids,
        config.max_tokens,
        config.n_ctx,
        vocab_size,
        tokenizer.stop_token_ids(),
        config.ignore_eos,
    )?;
    let text = tokenizer.decode(&gen_ids);
    let stop_str = match stop_reason {
        StopReason::EosToken { token_id } => format!("eos:{token_id}"),
        StopReason::MaxTokens => "max_tokens".to_owned(),
    };
    #[expect(clippy::cast_precision_loss, reason = "token count fits in f64")]
    let tok_per_sec = if decode_ms > 0.0 {
        (gen_ids.len() as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };

    if config.json {
        let payload = json!({
            "mode": "standalone",
            "hardware": config.hardware_summary,
            "cluster": config.cluster_label,
            "threads": pool.affinity().threads,
            "prompt_tokens": prompt_ids.len(),
            "generated_tokens": gen_ids.len(),
            "generated_token_ids": gen_ids,
            "text": text,
            "stop_reason": stop_str,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_per_sec,
        });
        let _ = writeln!(out, "{payload}");
    } else {
        let _ = writeln!(out, "{text}");
    }
    let _ = out.flush();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_single_generation(
    weights: &LockedModelWeights,
    recipe: &dyn ArchRecipe,
    pool: &WorkerPool,
    prompt_ids: &[u32],
    max_tokens: usize,
    n_ctx: usize,
    vocab_size: usize,
    stop_ids: &[u32],
    ignore_eos: bool,
) -> Result<(Vec<u32>, StopReason, f64, f64), K3Error> {
    let mut kv_arena = if weights.metadata().architecture() == "synthetic" {
        let n_layers = crate::distributed::pipeline::model_total_layers(weights);
        SingleSlotKvArena::with_dimensions_mlock(n_layers, 1, 8, n_ctx, false)?
    } else {
        SingleSlotKvArena::new_with_mlock(weights.metadata(), n_ctx, false)?
    };

    let mut gen_cfg = GenerationConfig::new();
    if !ignore_eos {
        gen_cfg = gen_cfg.with_stop_token_ids(stop_ids.iter().copied());
    }
    let mut engine = SinglePromptEngine::new().with_generation_config(gen_cfg);

    let pf_start = Instant::now();
    let (_logits, mut next_tok, mut pos) = engine.prefill_step_with_pool(
        recipe,
        weights,
        &mut kv_arena,
        Some(pool),
        prompt_ids,
        0,
        vocab_size,
    )?;
    let prefill_ms = pf_start.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::new();
    let mut stop_reason = StopReason::MaxTokens;
    let dc_start = Instant::now();
    if max_tokens > 0 {
        for _step in 0..max_tokens {
            generated.push(next_tok);
            if !ignore_eos && stop_ids.contains(&next_tok) {
                stop_reason = StopReason::EosToken { token_id: next_tok };
                break;
            }
            if generated.len() >= max_tokens || pos >= n_ctx {
                stop_reason = StopReason::MaxTokens;
                break;
            }
            let (_logits, sampled, next_pos) = engine.decode_step_with_pool(
                recipe,
                weights,
                &mut kv_arena,
                Some(pool),
                next_tok,
                pos,
                vocab_size,
            )?;
            next_tok = sampled;
            pos = next_pos;
        }
    }
    let decode_ms = dc_start.elapsed().as_secs_f64() * 1000.0;
    Ok((generated, stop_reason, prefill_ms, decode_ms))
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct ChatMsg {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: Value,
}

fn read_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();
    let mut content_length = 0_usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(0).min(8 * 1024 * 1024);
        }
    }
    let mut body = vec![0_u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some(HttpRequest { method, path, body })
}

fn write_http_json(stream: &mut TcpStream, status: &str, payload: &Value) {
    let body = payload.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_http_sse(stream: &mut TcpStream, chunks: &[Value]) {
    let mut out = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    );
    for chunk in chunks {
        out.push_str("data: ");
        out.push_str(&chunk.to_string());
        out.push_str("\n\n");
    }
    out.push_str("data: [DONE]\n\n");
    let _ = stream.write_all(out.as_bytes());
    let _ = stream.flush();
}

/// Serves a lightweight OpenAI-compatible HTTP/1.1 server on a pre-bound [`TcpListener`].
///
/// Prints `JERO_OPENAI_LISTEN_URL=http://<local_addr>/v1` immediately after entering so callers
/// can discover ephemeral `:0` ports.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if querying socket state or accepting fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn serve_openai_with_callback<W, F>(
    listener: &TcpListener,
    model_id: &str,
    hardware: &str,
    cluster: &str,
    mode: &str,
    max_requests: Option<usize>,
    default_max_tokens: usize,
    out: &mut W,
    mut generate: F,
) -> Result<(), K3Error>
where
    W: Write,
    F: FnMut(&str, usize) -> Result<(usize, Vec<u32>, String, StopReason), K3Error>,
{
    let local_addr = listener
        .local_addr()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "serve_openai".to_owned(),
            reason: format!("failed to query listener local_addr: {e}"),
        })?;
    let _ = writeln!(out, "JERO_OPENAI_LISTEN_URL=http://{local_addr}/v1");
    let _ = out.flush();

    let mut handled = 0_usize;
    loop {
        if let Some(limit) = max_requests
            && handled >= limit
        {
            break;
        }
        let (mut stream, _) = listener.accept().map_err(|e| K3Error::CapabilityMismatch {
            architecture: "serve_openai".to_owned(),
            reason: format!("HTTP accept failed: {e}"),
        })?;
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let Some(req) = read_http_request(&mut stream) else {
            continue;
        };
        handled += 1;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path_only = req.path.split('?').next().unwrap_or(&req.path);

        match (req.method.as_str(), path_only) {
            ("GET", "/health" | "/v1/health") => {
                write_http_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "status": "ok",
                        "mode": mode,
                        "hardware": hardware,
                        "cluster": cluster,
                        "model": model_id,
                    }),
                );
            }
            ("GET", "/v1/models") => {
                write_http_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "object": "list",
                        "data": [{
                            "id": model_id,
                            "object": "model",
                            "created": now,
                            "owned_by": "jero-engine",
                        }],
                    }),
                );
            }
            ("POST", "/v1/completions") => {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let prompt = body
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let max_toks = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(default_max_tokens);
                let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                match generate(prompt, max_toks) {
                    Ok((prompt_count, gen_ids, text, stop)) => {
                        let finish = match stop {
                            StopReason::EosToken { .. } => "stop",
                            StopReason::MaxTokens => "length",
                        };
                        if stream_flag {
                            write_http_sse(
                                &mut stream,
                                &[json!({
                                    "id": format!("cmpl-{handled}"),
                                    "object": "text_completion",
                                    "created": now,
                                    "model": model_id,
                                    "choices": [{ "index": 0, "text": text, "finish_reason": finish }],
                                })],
                            );
                        } else {
                            write_http_json(
                                &mut stream,
                                "200 OK",
                                &json!({
                                    "id": format!("cmpl-{handled}"),
                                    "object": "text_completion",
                                    "created": now,
                                    "model": model_id,
                                    "choices": [{ "index": 0, "text": text, "finish_reason": finish }],
                                    "usage": {
                                        "prompt_tokens": prompt_count,
                                        "completion_tokens": gen_ids.len(),
                                        "total_tokens": prompt_count + gen_ids.len(),
                                    },
                                }),
                            );
                        }
                    }
                    Err(e) => write_http_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({ "error": { "message": e.to_string() } }),
                    ),
                }
            }
            ("POST", "/v1/chat/completions") => {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let prompt = body
                    .get("messages")
                    .and_then(|v| serde_json::from_value::<Vec<ChatMsg>>(v.clone()).ok())
                    .map(|msgs| {
                        msgs.into_iter()
                            .map(|m| {
                                let content = m
                                    .content
                                    .as_str()
                                    .map_or_else(|| m.content.to_string(), ToOwned::to_owned);
                                format!("{}: {content}", m.role)
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                let max_toks = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(default_max_tokens);
                let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                match generate(&prompt, max_toks) {
                    Ok((prompt_count, gen_ids, text, stop)) => {
                        let finish = match stop {
                            StopReason::EosToken { .. } => "stop",
                            StopReason::MaxTokens => "length",
                        };
                        if stream_flag {
                            write_http_sse(
                                &mut stream,
                                &[json!({
                                    "id": format!("chatcmpl-{handled}"),
                                    "object": "chat.completion.chunk",
                                    "created": now,
                                    "model": model_id,
                                    "choices": [{ "index": 0, "delta": { "role": "assistant", "content": text }, "finish_reason": finish }],
                                })],
                            );
                        } else {
                            write_http_json(
                                &mut stream,
                                "200 OK",
                                &json!({
                                    "id": format!("chatcmpl-{handled}"),
                                    "object": "chat.completion",
                                    "created": now,
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "message": { "role": "assistant", "content": text },
                                        "finish_reason": finish,
                                    }],
                                    "usage": {
                                        "prompt_tokens": prompt_count,
                                        "completion_tokens": gen_ids.len(),
                                        "total_tokens": prompt_count + gen_ids.len(),
                                    },
                                }),
                            );
                        }
                    }
                    Err(e) => write_http_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({ "error": { "message": e.to_string() } }),
                    ),
                }
            }
            _ => {
                write_http_json(
                    &mut stream,
                    "404 Not Found",
                    &json!({ "error": { "message": format!("unknown route {path_only}") } }),
                );
            }
        }
    }
    Ok(())
}

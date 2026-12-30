//! Standalone in-process execution mode (`--standalone`) with CLI prompt and `OpenAI` HTTP/1.1 API.
//!
//! Eliminates control-plane daemon dependencies for direct single-node inference on Apple M5 /
//! M5 Pro / M5 Max laptops and `SpacemiT` K3 boards.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jero_core::{ArchRecipe, GgufFile, K3Error};
use jero_tokenizer::{DetokenizeStep, GgufTokenizer, StreamingDetokenizer, Tokenizer};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::affinity::WorkerPool;
use crate::chat_template::{
    ChatMessage, ChatTemplateOptions, detokenize_excluding_stop_tokens, discover_stop_token_ids,
    encode_formatted_prompt_utf8_safe, format_chat_messages_with_options,
};
use crate::engine::{GenerationConfig, SinglePromptEngine, StopReason, StreamAction};
use crate::kv::SingleSlotKvArena;
use crate::weights::LockedModelWeights;

const CHAT_MARKER_NEEDLES: &[&str] = &[
    "<|im_start|>",
    "[INST]",
    "<|start_header_id|>",
    "<start_of_turn>",
    "<|turn>",
    "<|user|>",
    "<\u{FF5C}User\u{FF5C}>",
    "<|start_of_role|>",
];

/// Tokenizer wrapper supporting embedded GGUF tokenizers, model-family chat template framing,
/// stop-token exclusion, and deterministic byte fallback for minimal synthetic GGUFs.
#[derive(Debug, Clone)]
pub struct StandaloneTokenizer {
    inner: Option<GgufTokenizer>,
    arch_name: String,
    vocab_size: usize,
    stop_ids: Vec<u32>,
}

impl StandaloneTokenizer {
    /// Creates a deterministic byte-modulo fallback tokenizer sized to `vocab_size`.
    #[must_use]
    pub fn byte_fallback(vocab_size: usize) -> Self {
        Self {
            inner: None,
            arch_name: "synthetic".to_owned(),
            vocab_size: vocab_size.max(1),
            stop_ids: Vec::new(),
        }
    }

    /// Returns `true` when `text` already contains recognized chat-template control markers.
    fn has_chat_markers(text: &str) -> bool {
        CHAT_MARKER_NEEDLES.iter().any(|m| text.contains(m))
    }

    /// Formats messages using the GGUF `tokenizer.chat_template` when present or falls back to
    /// architecture-matched framing for `gemma*`/`qwen2`/`qwen3`/`qwen35`/`dory`/`dory2`/`lfm2`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches embedded chat template or architecture-matched fallback framing"
    )]
    fn format_messages_internal(
        tok: &GgufTokenizer,
        arch_name: &str,
        messages: &[(String, String)],
        enable_thinking: Option<bool>,
    ) -> String {
        if messages.len() == 1 && Self::has_chat_markers(&messages[0].1) {
            return messages[0].1.clone();
        }
        if tok.chat_template().raw_template().is_some() {
            let chat_msgs: Vec<ChatMessage> = messages
                .iter()
                .map(|(role, content)| ChatMessage::new(role.as_str(), content.as_str()))
                .collect();
            return format_chat_messages_with_options(
                tok.chat_template(),
                tok.special_tokens(),
                |id| tok.id_to_token(id),
                |t| tok.token_to_id(t),
                &chat_msgs,
                ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking,
                },
            );
        }
        if matches!(arch_name, "gemma4") {
            let mut buf = String::new();
            let has_sys = messages
                .first()
                .is_some_and(|(r, _)| r == "system" || r == "developer");
            if enable_thinking == Some(true) && !has_sys {
                buf.push_str("<|turn>system\n<|think|>\n<turn|>\n");
            }
            for (idx, (role, text)) in messages.iter().enumerate() {
                let r = if role == "assistant" {
                    "model"
                } else if role == "developer" {
                    "system"
                } else {
                    role.as_str()
                };
                buf.push_str("<|turn>");
                buf.push_str(r);
                buf.push('\n');
                if idx == 0 && enable_thinking == Some(true) && r == "system" {
                    buf.push_str("<|think|>\n");
                }
                buf.push_str(text);
                buf.push_str("<turn|>\n");
            }
            buf.push_str("<|turn>model\n");
            return buf;
        }
        if matches!(arch_name, "gemma" | "gemma2" | "gemma3" | "gemma3n") {
            let mut buf = String::new();
            for (role, text) in messages {
                let r = if role == "assistant" {
                    "model"
                } else {
                    role.as_str()
                };
                buf.push_str("<start_of_turn>");
                buf.push_str(r);
                buf.push('\n');
                buf.push_str(text);
                buf.push_str("<end_of_turn>\n");
            }
            buf.push_str("<start_of_turn>model\n");
            return buf;
        }
        if matches!(
            arch_name,
            "qwen2"
                | "qwen3"
                | "qwen3moe"
                | "qwen35"
                | "qwen35moe"
                | "dory"
                | "dory2"
                | "lfm2"
                | "lfm2moe"
        ) {
            let mut buf = String::new();
            if arch_name == "dory" {
                buf.push_str("<s>");
            }
            for (role, text) in messages {
                buf.push_str("<|im_start|>");
                buf.push_str(role);
                buf.push('\n');
                buf.push_str(text);
                buf.push_str("<|im_end|>\n");
            }
            buf.push_str("<|im_start|>assistant\n");
            if matches!(arch_name, "dory" | "dory2") {
                if enable_thinking == Some(true) {
                    buf.push_str("<think>\n");
                } else {
                    buf.push_str("<think></think>");
                }
            } else if matches!(arch_name, "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe")
                && enable_thinking == Some(false)
            {
                buf.push_str("<think>\n\n</think>\n\n");
            }
            return buf;
        }
        let mut combined = String::new();
        for (role, text) in messages {
            if role.eq_ignore_ascii_case("system") {
                combined.push_str(text);
                combined.push_str("\n\n");
            } else if role.eq_ignore_ascii_case("assistant") {
                combined.push_str(text);
                combined.push('\n');
            } else {
                combined.push_str(text);
            }
        }
        combined.trim().to_owned()
    }

    fn fallback_bytes(&self, text: &str) -> Vec<u32> {
        let vmod = u32::try_from(self.vocab_size).unwrap_or(u32::MAX).max(1);
        if text.is_empty() {
            return vec![1 % vmod];
        }
        text.bytes().map(|b| u32::from(b) % vmod).collect()
    }

    /// Encodes `text` into token IDs (honoring `raw_prompt` and embedded chat templates).
    #[must_use]
    pub fn encode(&self, text: &str, raw_prompt: bool) -> Vec<u32> {
        if let Some(ref tok) = self.inner {
            let result = if raw_prompt {
                encode_formatted_prompt_utf8_safe(tok, text, false).or_else(|_| tok.encode(text))
            } else {
                let enable_thinking = if text.contains("<think>") {
                    None
                } else {
                    Some(false)
                };
                let msgs = vec![("user".to_owned(), text.to_owned())];
                let formatted =
                    Self::format_messages_internal(tok, &self.arch_name, &msgs, enable_thinking);
                encode_formatted_prompt_utf8_safe(tok, &formatted, true)
                    .or_else(|_| tok.encode(&formatted))
            };
            if let Ok(encoded) = result
                && !encoded.is_empty()
            {
                return encoded;
            }
        }
        self.fallback_bytes(text)
    }

    /// Formats and encodes multi-turn chat messages using the model's chat template and thinking toggle.
    #[must_use]
    pub fn encode_chat_messages(
        &self,
        messages: &[(String, String)],
        enable_thinking: Option<bool>,
    ) -> Vec<u32> {
        if let Some(ref tok) = self.inner {
            let formatted =
                Self::format_messages_internal(tok, &self.arch_name, messages, enable_thinking);
            if let Ok(encoded) = encode_formatted_prompt_utf8_safe(tok, &formatted, true)
                .or_else(|_| tok.encode(&formatted))
                && !encoded.is_empty()
            {
                return encoded;
            }
        }
        let joined = messages
            .iter()
            .map(|(role, content)| format!("{role}: {content}"))
            .collect::<Vec<_>>()
            .join("\n");
        self.fallback_bytes(&joined)
    }

    /// Decodes token IDs back to UTF-8 text while excluding EOS/EOT stop tokens.
    #[must_use]
    pub fn decode(&self, token_ids: &[u32]) -> String {
        if let Some(ref tok) = self.inner {
            if let Ok(decoded) = detokenize_excluding_stop_tokens(tok, token_ids, &self.stop_ids) {
                return decoded;
            }
            if let Ok(decoded) = tok.decode(token_ids) {
                return decoded;
            }
        }
        token_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Returns a streaming detokenizer when backed by an embedded [`GgufTokenizer`].
    #[must_use]
    pub fn streaming_detokenizer(&self) -> Option<StreamingDetokenizer<'_>> {
        self.inner
            .as_ref()
            .map(GgufTokenizer::streaming_detokenizer)
    }

    /// Returns `true` when backed by an embedded [`GgufTokenizer`] rather than byte fallback.
    #[must_use]
    pub const fn has_embedded_tokenizer(&self) -> bool {
        self.inner.is_some()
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
    let arch_name = weights.metadata().architecture().to_ascii_lowercase();
    if let Ok(gguf) = GgufFile::parse(weights.as_bytes())
        && let Ok(tok) = GgufTokenizer::from_gguf(&gguf)
    {
        let stop_ids = discover_stop_token_ids(&tok);
        return StandaloneTokenizer {
            inner: Some(tok),
            arch_name,
            vocab_size: vocab_size.max(1),
            stop_ids,
        };
    }
    StandaloneTokenizer {
        inner: None,
        arch_name,
        vocab_size: vocab_size.max(1),
        stop_ids: Vec::new(),
    }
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
    /// Deterministic greedy repetition penalty in milli-units (`1000` = disabled).
    pub repeat_penalty_millis: u32,
    /// Emit structured JSON output for single-prompt CLI mode.
    pub json: bool,
    /// Optional request limit for `--serve-openai`.
    pub max_requests: Option<usize>,
    /// Hardware summary reported in JSON output and `/health`.
    pub hardware_summary: String,
    /// Cluster label reported in JSON output and `/health`.
    pub cluster_label: String,
    /// Optional recurrent loop override (`1..=4`) for `dory` / `dory2`.
    pub recurrent_loops: Option<u32>,
    /// Optional recurrent KV cache mode (`per_loop` / `last_loop`) for `dory` / `dory2`.
    pub recurrent_kv_mode: Option<String>,
}

/// Parsed per-request parameters passed from the `OpenAI` HTTP layer to inference callbacks.
#[derive(Debug, Clone)]
pub struct OpenAiGenParams {
    /// Maximum completion tokens requested.
    pub max_tokens: usize,
    /// Up to 8 non-empty stop strings that terminate generation when matched.
    pub stop_sequences: Vec<String>,
    /// Optional repetition penalty override (`1.0..=4.0`).
    pub repeat_penalty: Option<f32>,
    /// Optional thinking-mode toggle for `Qwen3`/`Qwen3.5`/`Dory` chat templates.
    pub enable_thinking: Option<bool>,
    /// `true` when invoked via `/v1/chat/completions`, `false` for `/v1/completions`.
    pub is_chat: bool,
    /// Parsed `(role, content)` messages for chat requests.
    pub messages: Vec<(String, String)>,
    /// Raw prompt string for completion requests.
    pub raw_prompt: String,
}

/// Error returned by `OpenAI` HTTP callbacks, distinguishing client `400` from server `500` errors.
#[derive(Debug, Clone)]
pub struct OpenAiCallbackError {
    /// HTTP status line (e.g. `"400 Bad Request"` or `"500 Internal Server Error"`).
    pub status: &'static str,
    /// Error description returned in JSON body.
    pub message: String,
}

impl OpenAiCallbackError {
    /// Creates a `400 Bad Request` callback error.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: "400 Bad Request",
            message: message.into(),
        }
    }

    /// Creates a `500 Internal Server Error` callback error.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: "500 Internal Server Error",
            message: message.into(),
        }
    }
}

impl From<K3Error> for OpenAiCallbackError {
    fn from(err: K3Error) -> Self {
        match err {
            K3Error::ContextLengthExceeded { .. } => Self::bad_request(err.to_string()),
            other => Self::internal(other.to_string()),
        }
    }
}

/// Executes standalone single-prompt generation or OpenAI-compatible HTTP serving.
///
/// Allocates [`SingleSlotKvArena`] and [`SinglePromptEngine`] once and reuses them (along with
/// [`LockedModelWeights::model_view`]) across all HTTP requests.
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

    let mut kv_arena = if weights.metadata().architecture() == "synthetic" {
        let n_layers = crate::distributed::pipeline::model_total_layers(weights);
        SingleSlotKvArena::with_dimensions_mlock(n_layers, 1, 8, config.n_ctx, false)?
    } else {
        SingleSlotKvArena::new_with_mlock_and_tuning(
            weights.as_bytes(),
            weights.metadata(),
            config.n_ctx,
            false,
            config.recurrent_loops,
            config.recurrent_kv_mode.as_deref(),
        )?
    };
    let mut engine = SinglePromptEngine::new();
    let model_view = weights.model_view();

    if let Some(listener) = openai_listener {
        return serve_openai_with_params(
            &listener,
            &model_id,
            &config.hardware_summary,
            &config.cluster_label,
            "standalone",
            config.max_requests,
            config.max_tokens,
            &mut out,
            |params| {
                let prompt_ids = if params.is_chat {
                    tokenizer.encode_chat_messages(&params.messages, params.enable_thinking)
                } else {
                    tokenizer.encode(&params.raw_prompt, config.raw_prompt)
                };
                if prompt_ids.len() >= config.n_ctx {
                    return Err(OpenAiCallbackError::bad_request(format!(
                        "prompt token length ({}) meets or exceeds configured n_ctx ({})",
                        prompt_ids.len(),
                        config.n_ctx
                    )));
                }
                let effective_max = params
                    .max_tokens
                    .min(config.n_ctx.saturating_sub(prompt_ids.len()));
                let penalty_millis = params
                    .repeat_penalty
                    .map_or(config.repeat_penalty_millis, penalty_to_millis);
                let mut gen_cfg = GenerationConfig::new()
                    .with_ignore_eos(config.ignore_eos)
                    .with_repeat_penalty_millis(penalty_millis, 64);
                if !config.ignore_eos {
                    gen_cfg =
                        gen_cfg.with_stop_token_ids(tokenizer.stop_token_ids().iter().copied());
                }
                engine.set_generation_config(gen_cfg);

                let (gen_ids, text, stop, _pf_ms, _dc_ms) = run_single_pass_reused(
                    &mut engine,
                    recipe,
                    model_view,
                    &mut kv_arena,
                    pool,
                    &tokenizer,
                    &prompt_ids,
                    effective_max,
                    vocab_size,
                    config.ignore_eos,
                    &params.stop_sequences,
                )
                .map_err(OpenAiCallbackError::from)?;
                Ok((prompt_ids.len(), gen_ids, text, stop))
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
    if prompt_ids.len() >= config.n_ctx {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: prompt_ids.len(),
            max_context_tokens: config.n_ctx,
        });
    }
    let effective_max = config
        .max_tokens
        .min(config.n_ctx.saturating_sub(prompt_ids.len()));
    let mut gen_cfg = GenerationConfig::new()
        .with_ignore_eos(config.ignore_eos)
        .with_repeat_penalty_millis(config.repeat_penalty_millis, 64);
    if !config.ignore_eos {
        gen_cfg = gen_cfg.with_stop_token_ids(tokenizer.stop_token_ids().iter().copied());
    }
    engine.set_generation_config(gen_cfg);

    let (gen_ids, text, stop_reason, prefill_ms, decode_ms) = run_single_pass_reused(
        &mut engine,
        recipe,
        model_view,
        &mut kv_arena,
        pool,
        &tokenizer,
        &prompt_ids,
        effective_max,
        vocab_size,
        config.ignore_eos,
        &[],
    )?;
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

fn penalty_to_millis(penalty: f32) -> u32 {
    let clamped = if penalty.is_finite() {
        penalty.clamp(1.0, 4.0)
    } else {
        1.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is finite in 1.0..=4.0"
    )]
    {
        (clamped * 1000.0).round() as u32
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_pass_reused(
    engine: &mut SinglePromptEngine,
    recipe: &dyn ArchRecipe,
    model_view: crate::weights::ModelView<'_>,
    kv_arena: &mut SingleSlotKvArena,
    pool: &WorkerPool,
    tokenizer: &StandaloneTokenizer,
    prompt_ids: &[u32],
    max_tokens: usize,
    vocab_size: usize,
    ignore_eos: bool,
    stop_sequences: &[String],
) -> Result<(Vec<u32>, String, StopReason, f64, f64), K3Error> {
    let mut detok = tokenizer.streaming_detokenizer();
    let mut generated_text = String::new();
    let mut stopped_by_stop_seq = false;

    let summary = engine.evaluate_prompt_with_pool(
        recipe,
        &model_view,
        kv_arena,
        Some(pool),
        prompt_ids,
        vocab_size,
        max_tokens,
        |token_id| {
            if let Some(ref mut d) = detok {
                match d.push_token(token_id)? {
                    DetokenizeStep::Emit(piece) => {
                        generated_text.push_str(&piece);
                        if trim_matched_stop_sequence(&mut generated_text, stop_sequences) {
                            stopped_by_stop_seq = true;
                            return Ok(StreamAction::Stop);
                        }
                    }
                    DetokenizeStep::Hold => {}
                    DetokenizeStep::Stop(prefix) => {
                        generated_text.push_str(&prefix);
                        if trim_matched_stop_sequence(&mut generated_text, stop_sequences) {
                            stopped_by_stop_seq = true;
                            return Ok(StreamAction::Stop);
                        }
                        if !ignore_eos {
                            stopped_by_stop_seq = true;
                            return Ok(StreamAction::Stop);
                        }
                        *d = tokenizer
                            .streaming_detokenizer()
                            .unwrap_or_else(|| unreachable!());
                    }
                }
            }
            Ok(StreamAction::Continue)
        },
    )?;

    let text = if let Some(mut d) = detok {
        if !d.is_stopped() && !stopped_by_stop_seq {
            generated_text.push_str(&d.finish());
        }
        let _ = trim_matched_stop_sequence(&mut generated_text, stop_sequences);
        generated_text
    } else {
        let mut fallback = tokenizer.decode(&summary.generated_tokens);
        if trim_matched_stop_sequence(&mut fallback, stop_sequences) {
            stopped_by_stop_seq = true;
        }
        fallback
    };

    let stop_reason =
        if stopped_by_stop_seq && matches!(summary.timing.stop_reason, StopReason::MaxTokens) {
            StopReason::EosToken {
                token_id: summary.generated_tokens.last().copied().unwrap_or(0),
            }
        } else {
            summary.timing.stop_reason
        };

    Ok((
        summary.generated_tokens,
        text,
        stop_reason,
        summary.timing.prefill_ms,
        summary.timing.decode_ms,
    ))
}

/// Trims `text` at the earliest matched stop sequence, returning `true` if a stop matched.
#[must_use]
pub fn trim_matched_stop_sequence(text: &mut String, stop_strings: &[String]) -> bool {
    let mut earliest: Option<usize> = None;
    for stop in stop_strings {
        if !stop.is_empty()
            && let Some(pos) = text.find(stop.as_str())
        {
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    if let Some(pos) = earliest {
        text.truncate(pos);
        true
    } else {
        false
    }
}

fn extract_stop_sequences(payload: &Value) -> Vec<String> {
    let mut stops = Vec::new();
    match payload.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => stops.push(s.clone()),
        Some(Value::Array(items)) => {
            for item in items.iter().take(8) {
                if let Some(s) = item.as_str()
                    && !s.is_empty()
                {
                    stops.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    stops
}

fn extract_repeat_penalty(payload: &Value) -> Option<f32> {
    payload
        .get("repeat_penalty")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map(|v| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "penalty is bounded to 1.0..=4.0"
            )]
            {
                (v.clamp(1.0, 4.0)) as f32
            }
        })
}

fn extract_enable_thinking(payload: &Value) -> Option<bool> {
    payload
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| payload.get("enable_thinking").and_then(Value::as_bool))
}

fn extract_message_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(txt) = p.get("text").and_then(Value::as_str) {
                    out.push_str(txt);
                } else if let Some(s) = p.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        other => other.to_string(),
    }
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

/// Serves a lightweight OpenAI-compatible HTTP/1.1 server on a pre-bound [`TcpListener`],
/// forwarding parsed chat/completion parameters including `stop`, `repeat_penalty`, and
/// `enable_thinking`.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if querying socket state or accepting fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn serve_openai_with_params<W, F>(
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
    F: FnMut(
        &OpenAiGenParams,
    ) -> Result<(usize, Vec<u32>, String, StopReason), OpenAiCallbackError>,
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
        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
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
                    .unwrap_or_default()
                    .to_owned();
                let max_toks = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(default_max_tokens);
                let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                let params = OpenAiGenParams {
                    max_tokens: max_toks,
                    stop_sequences: extract_stop_sequences(&body),
                    repeat_penalty: extract_repeat_penalty(&body),
                    enable_thinking: extract_enable_thinking(&body),
                    is_chat: false,
                    messages: Vec::new(),
                    raw_prompt: prompt,
                };
                match generate(&params) {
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
                        e.status,
                        &json!({ "error": { "message": e.message } }),
                    ),
                }
            }
            ("POST", "/v1/chat/completions") => {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let messages: Vec<(String, String)> = body
                    .get("messages")
                    .and_then(|v| serde_json::from_value::<Vec<ChatMsg>>(v.clone()).ok())
                    .map(|msgs| {
                        msgs.into_iter()
                            .map(|m| (m.role, extract_message_content(&m.content)))
                            .collect()
                    })
                    .unwrap_or_default();
                let max_toks = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(default_max_tokens);
                let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                let params = OpenAiGenParams {
                    max_tokens: max_toks,
                    stop_sequences: extract_stop_sequences(&body),
                    repeat_penalty: extract_repeat_penalty(&body),
                    enable_thinking: extract_enable_thinking(&body),
                    is_chat: true,
                    messages,
                    raw_prompt: String::new(),
                };
                match generate(&params) {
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
                        e.status,
                        &json!({ "error": { "message": e.message } }),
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

/// Backward-compatible wrapper around [`serve_openai_with_params`] for simple prompt callbacks.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if querying socket state or accepting fails.
#[allow(clippy::too_many_arguments)]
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
    serve_openai_with_params(
        listener,
        model_id,
        hardware,
        cluster,
        mode,
        max_requests,
        default_max_tokens,
        out,
        |params| {
            let prompt = if params.is_chat {
                params
                    .messages
                    .iter()
                    .map(|(role, content)| format!("{role}: {content}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                params.raw_prompt.clone()
            };
            generate(&prompt, params.max_tokens).map_err(OpenAiCallbackError::from)
        },
    )
}

//! Container-agnostic tokenizer hydration for `GGUF` and `SafeTensors` checkpoints in `jero-diag`.
//!
//! Backed directly by [`jero_tokenizer::GgufTokenizer`] and [`jero_tokenizer::HfTokenizer`],
//! supporting single-sequence encoding, `(query, document)` pair encoding (`encode_pair_ids` with
//! `token_type_ids`), unified [`jero_tokenizer::ChatTemplate`] formatting, and streaming decoding.

use std::path::Path;

use jero_core::{GgufFile, K3Error};
use jero_engine::{
    ChatMessage, ChatTemplateOptions, GenerationConfig, LockedModelWeights, ParsedModelContainer,
    STOP_TOKEN_MARKERS, deduplicate_leading_bos, detokenize_excluding_stop_tokens,
    discover_stop_token_ids, encode_text_utf8_safe, format_chat_messages_with_options,
    format_single_turn_prompt, tokenize_prompt_utf8_safe,
};
use jero_tokenizer::{
    DetokenizeStep, GgufTokenizer, HfTokenizer, SpecialTokens, StreamingDetokenizer, Tokenizer,
};
use serde_json::{Map, Value, json};

/// Unified tokenizer wrapper supporting both embedded `GGUF` tokenizers and Hugging Face
/// `tokenizer.json` / `SafeTensors` metadata vocabularies.
#[derive(Debug, Clone)]
pub enum DiagTokenizer {
    /// Embedded GGUF BPE/SentencePiece/WordPiece tokenizer.
    Gguf(Box<GgufTokenizer>),
    /// Full Hugging Face `tokenizer.json` tokenizer (`WordPiece`, `BPE`, `Unigram`).
    Hf(Box<HfTokenizer>),
}

fn discover_hf_stop_token_ids(tok: &HfTokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut push_unique = |id: u32| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    let special = tok.special_tokens();
    if let Some(eos) = special.eos_token_id {
        push_unique(eos);
    }
    if let Some(eot) = special.eot_token_id {
        push_unique(eot);
    }
    for &id in &special.stop_tokens {
        push_unique(id);
    }
    for marker in STOP_TOKEN_MARKERS {
        if let Some(id) = tok.token_to_id(marker) {
            push_unique(id);
        }
    }
    ids
}

fn convert_vocab_object_to_unigram(vocab_obj: &Map<String, Value>) -> Option<Value> {
    let mut pairs: Vec<(usize, String)> = Vec::with_capacity(vocab_obj.len());
    let mut max_id = 0_usize;
    for (tok, id_val) in vocab_obj {
        let id = usize::try_from(id_val.as_u64()?).ok()?;
        max_id = max_id.max(id);
        pairs.push((id, tok.clone()));
    }
    if pairs.is_empty() || max_id > pairs.len().saturating_mul(4).saturating_add(1024) {
        return None;
    }
    let mut entries = vec![json!(["<unk>", -100.0]); max_id + 1];
    for (id, tok) in pairs {
        entries[id] = json!([tok, -1.0]);
    }
    Some(json!({
        "type": "Unigram",
        "vocab": entries,
    }))
}

fn load_hf_tokenizer_from_files(
    tok_path: &Path,
    cfg_path: Option<&Path>,
) -> Result<HfTokenizer, K3Error> {
    let raw_tok = std::fs::read_to_string(tok_path).map_err(|err| K3Error::CapabilityMismatch {
        architecture: "tokenizer".to_owned(),
        reason: format!("failed to read '{}': {err}", tok_path.display()),
    })?;
    let raw_cfg = match cfg_path {
        Some(p) => Some(
            std::fs::read_to_string(p).map_err(|err| K3Error::CapabilityMismatch {
                architecture: "tokenizer".to_owned(),
                reason: format!("failed to read '{}': {err}", p.display()),
            })?,
        ),
        None => None,
    };
    if let Ok(mut parsed) = serde_json::from_str::<Value>(&raw_tok)
        && let Some(model_obj) = parsed.get_mut("model").and_then(Value::as_object_mut)
        && model_obj.get("type").is_none()
        && model_obj.get("merges").is_none()
        && let Some(vocab_obj) = model_obj.get("vocab").and_then(Value::as_object)
        && let Some(unigram_model) = convert_vocab_object_to_unigram(vocab_obj)
    {
        parsed["model"] = unigram_model;
        if let Ok(normalized) = serde_json::to_string(&parsed) {
            return HfTokenizer::from_json_with_config(&normalized, raw_cfg.as_deref());
        }
    }
    HfTokenizer::from_json_with_config(&raw_tok, raw_cfg.as_deref())
}

fn build_hf_tokenizer_from_safetensors_metadata(
    st: &jero_core::SafeTensorsFile<'_>,
    tokens: Vec<String>,
) -> Result<HfTokenizer, K3Error> {
    let mut unigram_vocab = Vec::with_capacity(tokens.len());
    let mut added_tokens = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        unigram_vocab.push(json!([tok, -1.0]));
        if tok.starts_with('<') && tok.ends_with('>')
            || matches!(
                tok.as_str(),
                "[CLS]" | "[SEP]" | "[PAD]" | "[UNK]" | "[MASK]"
            )
        {
            added_tokens.push(json!({
                "id": idx as u64,
                "content": tok,
                "special": true,
                "normalized": false,
            }));
        }
    }

    let tok_json = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "Unigram",
            "vocab": unigram_vocab,
        }
    });

    let parse_u32 = |key: &str| {
        st.metadata_value(key)
            .and_then(|s| s.trim().parse::<usize>().ok())
    };
    let mut cfg_map = Map::new();
    if let Some(bos_id) = parse_u32("tokenizer.ggml.bos_token_id")
        && let Some(bos_str) = tokens.get(bos_id)
    {
        cfg_map.insert("bos_token".to_owned(), Value::String(bos_str.clone()));
    }
    if let Some(eos_id) =
        parse_u32("tokenizer.ggml.eos_token_id").or_else(|| parse_u32("eos_token_id"))
        && let Some(eos_str) = tokens.get(eos_id)
    {
        cfg_map.insert("eos_token".to_owned(), Value::String(eos_str.clone()));
    }
    if let Some(pad_id) = parse_u32("tokenizer.ggml.padding_token_id")
        && let Some(pad_str) = tokens.get(pad_id)
    {
        cfg_map.insert("pad_token".to_owned(), Value::String(pad_str.clone()));
    }
    if let Some(add_bos) = st
        .metadata_value("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.trim().parse::<bool>().ok())
    {
        cfg_map.insert("add_bos_token".to_owned(), Value::Bool(add_bos));
    }
    if let Some(tmpl) = st.metadata_value("tokenizer.chat_template") {
        cfg_map.insert("chat_template".to_owned(), Value::String(tmpl.to_owned()));
    }

    let raw_tok = serde_json::to_string(&tok_json).map_err(|e| K3Error::CapabilityMismatch {
        architecture: st.architecture().to_owned(),
        reason: format!("failed to serialize synthetic tokenizer.json: {e}"),
    })?;
    let raw_cfg = if cfg_map.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&Value::Object(cfg_map)).map_err(|e| {
            K3Error::CapabilityMismatch {
                architecture: st.architecture().to_owned(),
                reason: format!("failed to serialize synthetic tokenizer_config.json: {e}"),
            }
        })?)
    };
    HfTokenizer::from_json_with_config(&raw_tok, raw_cfg.as_deref())
}

/// Loads a [`DiagTokenizer`] from either an embedded `GGUF` tokenizer or a `SafeTensors`
/// checkpoint (`tokenizer.gguf`, `tokenizer.json`, or `SafeTensors` `__metadata__`).
pub fn load_diag_tokenizer(
    model_path: &Path,
    weights: &LockedModelWeights,
) -> Result<DiagTokenizer, K3Error> {
    match weights.parse_container()? {
        ParsedModelContainer::Gguf(gguf) => Ok(DiagTokenizer::Gguf(Box::new(
            GgufTokenizer::from_gguf(&gguf)?,
        ))),
        ParsedModelContainer::SafeTensors(st) => {
            if let Some(parent) = model_path.parent() {
                if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
                    let stem_gguf_tok = parent.join(format!("{stem}.tokenizer.gguf"));
                    if stem_gguf_tok.is_file()
                        && let Ok(bytes) = std::fs::read(&stem_gguf_tok)
                        && let Ok(gguf_tok) = GgufFile::parse(&bytes)
                        && let Ok(tok) = GgufTokenizer::from_gguf(&gguf_tok)
                    {
                        return Ok(DiagTokenizer::Gguf(Box::new(tok)));
                    }
                    let stem_hf_json = parent.join(format!("{stem}.tokenizer.json"));
                    if stem_hf_json.is_file() {
                        let stem_cfg = parent.join(format!("{stem}.tokenizer_config.json"));
                        let dir_cfg = parent.join("tokenizer_config.json");
                        let cfg_opt = if stem_cfg.is_file() {
                            Some(stem_cfg.as_path())
                        } else if dir_cfg.is_file() {
                            Some(dir_cfg.as_path())
                        } else {
                            None
                        };
                        let tok = load_hf_tokenizer_from_files(&stem_hf_json, cfg_opt)?;
                        return Ok(DiagTokenizer::Hf(Box::new(tok)));
                    }
                }
                let gguf_tok_path = parent.join("tokenizer.gguf");
                if gguf_tok_path.is_file()
                    && let Ok(bytes) = std::fs::read(&gguf_tok_path)
                    && let Ok(gguf_tok) = GgufFile::parse(&bytes)
                    && let Ok(tok) = GgufTokenizer::from_gguf(&gguf_tok)
                {
                    return Ok(DiagTokenizer::Gguf(Box::new(tok)));
                }
                let hf_json_path = parent.join("tokenizer.json");
                if hf_json_path.is_file() {
                    let cfg_path = parent.join("tokenizer_config.json");
                    let cfg_opt = cfg_path.is_file().then_some(cfg_path.as_path());
                    let tok = load_hf_tokenizer_from_files(&hf_json_path, cfg_opt)?;
                    return Ok(DiagTokenizer::Hf(Box::new(tok)));
                }
            }

            if let Some(tokens_json) = st.metadata_value("tokenizer.ggml.tokens")
                && let Ok(tokens) = serde_json::from_str::<Vec<String>>(tokens_json)
                && !tokens.is_empty()
            {
                let tok = build_hf_tokenizer_from_safetensors_metadata(&st, tokens)?;
                return Ok(DiagTokenizer::Hf(Box::new(tok)));
            }

            Err(K3Error::CapabilityMismatch {
                architecture: st.architecture().to_owned(),
                reason: format!(
                    "SafeTensors checkpoint '{}' requires a sibling 'tokenizer.json' or 'tokenizer.gguf' (or 'tokenizer.ggml.tokens' metadata)",
                    model_path.display()
                ),
            })
        }
    }
}

/// Streaming detokenizer abstraction over GGUF and [`HfTokenizer`] vocabularies.
#[derive(Debug)]
pub enum DiagDetokenizer<'a> {
    /// Native GGUF streaming detokenizer.
    Gguf(StreamingDetokenizer<'a>),
    /// Hugging Face `tokenizer.json` streaming detokenizer.
    Hf {
        tok: &'a HfTokenizer,
        emitted_ids: Vec<u32>,
        emitted_text: String,
        stop_ids: Vec<u32>,
        stopped: bool,
    },
}

impl DiagDetokenizer<'_> {
    /// Consumes a generated token ID and emits printable text or stops at special tokens.
    pub fn push_token(&mut self, token_id: u32) -> Result<DetokenizeStep, K3Error> {
        match self {
            Self::Gguf(inner) => inner.push_token(token_id),
            Self::Hf {
                tok,
                emitted_ids,
                emitted_text,
                stop_ids,
                stopped,
            } => {
                if stop_ids.contains(&token_id)
                    || tok.special_tokens().is_stop(token_id)
                    || tok.is_special_token(token_id)
                {
                    *stopped = true;
                    return Ok(DetokenizeStep::Stop(String::new()));
                }
                emitted_ids.push(token_id);
                if let Ok(decoded) = tok.decode_with_special_tokens(emitted_ids, true)
                    && let Some(delta) = decoded.strip_prefix(emitted_text.as_str())
                {
                    let delta_owned = delta.to_owned();
                    *emitted_text = decoded;
                    return Ok(DetokenizeStep::Emit(delta_owned));
                }
                match tok.decode_piece(token_id)? {
                    Some(piece) => {
                        emitted_text.push_str(&piece);
                        Ok(DetokenizeStep::Emit(piece))
                    }
                    None => {
                        *stopped = true;
                        Ok(DetokenizeStep::Stop(String::new()))
                    }
                }
            }
        }
    }

    /// Flushes any buffered UTF-8 prefix at end of generation.
    pub fn finish(&mut self) -> String {
        match self {
            Self::Gguf(inner) => inner.finish(),
            Self::Hf { .. } => String::new(),
        }
    }

    /// Returns `true` once a stop token has been encountered.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        match self {
            Self::Gguf(inner) => inner.is_stopped(),
            Self::Hf { stopped, .. } => *stopped,
        }
    }
}

impl DiagTokenizer {
    /// Returns vocabulary size in tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Gguf(tok) => tok.vocab_size(),
            Self::Hf(tok) => tok.vocab_size(),
        }
    }

    /// Returns special token descriptors.
    #[must_use]
    pub fn special_tokens(&self) -> &SpecialTokens {
        match self {
            Self::Gguf(tok) => tok.special_tokens(),
            Self::Hf(tok) => tok.special_tokens(),
        }
    }

    /// Discovers stop token IDs for the loaded vocabulary.
    #[must_use]
    pub fn stop_token_ids(&self) -> Vec<u32> {
        match self {
            Self::Gguf(tok) => discover_stop_token_ids(tok),
            Self::Hf(tok) => discover_hf_stop_token_ids(tok),
        }
    }

    /// Builds a [`GenerationConfig`] aligned with the loaded tokenizer.
    #[must_use]
    pub fn generation_config(&self, ignore_eos: bool) -> GenerationConfig {
        match self {
            Self::Gguf(tok) => GenerationConfig::from_tokenizer(tok).with_ignore_eos(ignore_eos),
            Self::Hf(_) => GenerationConfig::new()
                .with_stop_token_ids(self.stop_token_ids())
                .with_ignore_eos(ignore_eos),
        }
    }

    /// Tokenizes a prompt using family chat templates when requested and bounds-checks against `n_ctx`.
    pub fn tokenize_prompt(
        &self,
        prompt: &str,
        apply_chat_template: bool,
        n_ctx: usize,
    ) -> Result<Vec<u32>, K3Error> {
        match self {
            Self::Gguf(tok) => tokenize_prompt_utf8_safe(tok, prompt, apply_chat_template, n_ctx),
            Self::Hf(tok) => {
                let mut tokens = if apply_chat_template {
                    let formatted = self.format_single_turn_prompt(prompt);
                    self.encode_formatted_prompt(&formatted, true)?
                } else {
                    tok.encode(prompt)?
                };
                deduplicate_leading_bos(&mut tokens, tok.special_tokens().bos_token_id);
                if n_ctx == 0 || tokens.len() >= n_ctx {
                    return Err(K3Error::ContextLengthExceeded {
                        requested_tokens: tokens.len(),
                        max_context_tokens: n_ctx,
                    });
                }
                Ok(tokens)
            }
        }
    }

    /// Encodes a pre-formatted prompt string with single-BOS deduplication.
    pub fn encode_formatted_prompt(
        &self,
        text: &str,
        prepend_bos_once: bool,
    ) -> Result<Vec<u32>, K3Error> {
        match self {
            Self::Gguf(tok) => {
                jero_engine::encode_formatted_prompt_utf8_safe(tok, text, prepend_bos_once)
            }
            Self::Hf(tok) => {
                if prepend_bos_once {
                    tok.encode_formatted(text)
                } else {
                    Ok(tok.encode_single(text, false)?.ids)
                }
            }
        }
    }

    /// Encodes a `(query, document)` cross-encoder pair, returning `(ids, token_type_ids)`
    /// (`[CLS] query [SEP] document [SEP]` with segment IDs `0`/`1` when applicable).
    pub fn encode_pair_ids(
        &self,
        query: &str,
        document: &str,
    ) -> Result<(Vec<u32>, Vec<u32>), K3Error> {
        match self {
            Self::Hf(tok) => tok.encode_pair_ids(query, document),
            Self::Gguf(tok) => {
                let q_ids = tok.encode_without_bos(query)?;
                let d_ids = tok.encode_without_bos(document)?;
                let cls_id = tok
                    .token_to_id("[CLS]")
                    .or_else(|| tok.token_to_id("<s>"))
                    .or(tok.special_tokens().bos_token_id);
                let sep_id = tok
                    .token_to_id("[SEP]")
                    .or_else(|| tok.token_to_id("</s>"))
                    .or(tok.special_tokens().eos_token_id);

                let mut ids = Vec::with_capacity(q_ids.len() + d_ids.len() + 3);
                let mut type_ids = Vec::with_capacity(q_ids.len() + d_ids.len() + 3);
                if let Some(cls) = cls_id {
                    ids.push(cls);
                    type_ids.push(0);
                }
                ids.extend_from_slice(&q_ids);
                type_ids.extend(std::iter::repeat_n(0_u32, q_ids.len()));
                if let Some(sep) = sep_id {
                    ids.push(sep);
                    type_ids.push(0);
                }
                ids.extend_from_slice(&d_ids);
                type_ids.extend(std::iter::repeat_n(1_u32, d_ids.len()));
                if let Some(sep) = sep_id {
                    ids.push(sep);
                    type_ids.push(1);
                }
                Ok((ids, type_ids))
            }
        }
    }

    /// Encodes unformatted text cleanly with single-BOS deduplication.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, K3Error> {
        match self {
            Self::Gguf(tok) => encode_text_utf8_safe(tok, text),
            Self::Hf(tok) => {
                let mut ids = tok.encode(text)?;
                deduplicate_leading_bos(&mut ids, tok.special_tokens().bos_token_id);
                Ok(ids)
            }
        }
    }

    /// Decodes a sequence of tokens excluding stop tokens.
    pub fn decode_excluding_stops(
        &self,
        tokens: &[u32],
        stop_ids: &[u32],
    ) -> Result<String, K3Error> {
        match self {
            Self::Gguf(tok) => detokenize_excluding_stop_tokens(tok, tokens, stop_ids),
            Self::Hf(tok) => {
                let filtered: Vec<u32> = tokens
                    .iter()
                    .copied()
                    .take_while(|id| !stop_ids.contains(id) && !tok.special_tokens().is_stop(*id))
                    .collect();
                tok.decode(&filtered)
            }
        }
    }

    /// Decodes a sequence of tokens via [`Tokenizer::decode`].
    pub fn decode(&self, tokens: &[u32]) -> Result<String, K3Error> {
        match self {
            Self::Gguf(tok) => tok.decode(tokens),
            Self::Hf(tok) => tok.decode(tokens),
        }
    }

    /// Decodes a single token piece.
    pub fn decode_piece(&self, token_id: u32) -> Result<Option<String>, K3Error> {
        match self {
            Self::Gguf(tok) => tok.decode_piece(token_id),
            Self::Hf(tok) => tok.decode_piece(token_id),
        }
    }

    /// Returns raw token string for `token_id`, if present.
    #[must_use]
    pub fn id_to_token(&self, token_id: u32) -> Option<&str> {
        match self {
            Self::Gguf(tok) => tok.id_to_token(token_id),
            Self::Hf(tok) => tok.id_to_token(token_id),
        }
    }

    /// Returns embedded raw chat template if present.
    #[must_use]
    pub fn raw_chat_template(&self) -> Option<&str> {
        match self {
            Self::Gguf(tok) => tok.chat_template().raw_template(),
            Self::Hf(tok) => tok.chat_template().raw_template(),
        }
    }

    /// Formats a single-turn user prompt.
    #[must_use]
    pub fn format_single_turn_prompt(&self, prompt: &str) -> String {
        match self {
            Self::Gguf(tok) => format_single_turn_prompt(tok, prompt),
            Self::Hf(tok) => format_chat_messages_with_options(
                tok.chat_template(),
                tok.special_tokens(),
                |id| tok.id_to_token(id),
                |s| tok.token_to_id(s),
                &[ChatMessage::user(prompt)],
                ChatTemplateOptions::default(),
            ),
        }
    }

    /// Formats multi-turn [`ChatMessage`] inputs using unified [`jero_tokenizer::ChatTemplate`] rules.
    #[must_use]
    pub fn format_messages_with_options(
        &self,
        messages: &[ChatMessage],
        options: ChatTemplateOptions,
    ) -> String {
        match self {
            Self::Gguf(tok) => format_chat_messages_with_options(
                tok.chat_template(),
                tok.special_tokens(),
                |id| tok.id_to_token(id),
                |s| tok.token_to_id(s),
                messages,
                options,
            ),
            Self::Hf(tok) => format_chat_messages_with_options(
                tok.chat_template(),
                tok.special_tokens(),
                |id| tok.id_to_token(id),
                |s| tok.token_to_id(s),
                messages,
                options,
            ),
        }
    }

    /// Creates a streaming detokenizer.
    #[must_use]
    pub fn streaming_detokenizer(&self) -> DiagDetokenizer<'_> {
        match self {
            Self::Gguf(tok) => DiagDetokenizer::Gguf(tok.streaming_detokenizer()),
            Self::Hf(tok) => DiagDetokenizer::Hf {
                tok,
                emitted_ids: Vec::new(),
                emitted_text: String::new(),
                stop_ids: discover_hf_stop_token_ids(tok),
                stopped: false,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SystemMemoryInspector;

    #[test]
    fn test_load_diag_tokenizer_resolves_stem_sidecar_json() {
        let dir = std::env::temp_dir().join(format!(
            "jero_diag_stem_tok_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let st_path = dir.join("sample_model.safetensors");
        let tok_path = dir.join("sample_model.tokenizer.json");
        let st_bytes = jero_core::safetensors::test_helpers::create_synthetic_safetensors(
            &[("model_type", "bert")],
            &[],
        );
        let tok_json = r#"{
            "model": {
                "type": "WordPiece",
                "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4},
                "unk_token": "[UNK]"
            }
        }"#;
        let cfg_path = dir.join("sample_model.config.json");
        std::fs::write(
            &cfg_path,
            r#"{"model_type":"bert","max_position_embeddings":64}"#,
        )
        .expect("write cfg");
        std::fs::write(&st_path, st_bytes).expect("write st");
        std::fs::write(&tok_path, tok_json).expect("write tok");

        let inspector = SystemMemoryInspector::new();
        let (weights, _, _) = LockedModelWeights::open_with_options(&st_path, 64, &inspector, true)
            .expect("open synthetic bert safetensors with sidecar");
        let tok = load_diag_tokenizer(&st_path, &weights)
            .expect("stem tokenizer.json should be resolved");
        assert!(tok.vocab_size() >= 5);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

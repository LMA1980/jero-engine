//! Wave 3 (`LMA1980/jero-engine#237`–`#245`) Integration Certification Tests:
//! - `#240`/`#241`: Unified `jero_tokenizer::ChatTemplate` formatting (`Granite`, `Phi4`,
//!   `Qwen3` `enable_thinking`, `Gemma4`, `BitNet`, `Dory`) and single-BOS deduplication on both
//!   raw and templated prompts.
//! - `#242`: `HfTokenizer::encode_pair_ids` (`[CLS] q [SEP] d [SEP]` + `token_type_ids`) and
//!   `jero-diag --rerank-docs` end-to-end scoring on both segment-ID BERT (`ms-marco` style) and
//!   single-segment XLM-RoBERTa (`bge-reranker` style) checkpoints.
//! - `#243`: `"granite"` GGUF routing to hydrated `GraniteRecipe` (with `embedding_scale`,
//!   `residual_scale`, `attention.scale`, `logit_scale`) rather than `LlamaRecipe`.
//! - `#244`: `jero-diag --ime off` propagation and smart `X100Only` placement for pure `F32` /
//!   encoder models alongside `--coord rayon` fast default.

#![allow(
    clippy::pedantic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::env;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
use jero_core::{GgufFile, GgufValue, QuantType};
use jero_engine::{
    ChatMessage, ChatTemplate, ChatTemplateKind, ChatTemplateOptions, ClusterPhasePolicy,
    ExecutionContext, SingleSlotKvArena, deduplicate_leading_bos,
    encode_formatted_prompt_utf8_safe, format_chat_messages_with_options,
    select_phase_policy_with_ime, verify_model_capabilities,
};
use jero_tokenizer::{GgufTokenizer, HfTokenizer};
use serde_json::{Value, json};

const JERO_DIAG_BIN: &str = env!("CARGO_BIN_EXE_jero-diag");
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn deterministic_f32_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(17).wrapping_add(seed * 31)) % 29) as f32 - 14.0;
            x * scale
        })
        .collect()
}

fn fill_gguf_f32_tensors(raw: &mut [u8], specs: &[(&str, usize, f32)]) {
    let parsed = GgufFile::parse(raw).expect("parse synthetic gguf");
    let patches: Vec<(usize, Vec<u8>)> = specs
        .iter()
        .map(|&(name, seed, scale)| {
            let desc = parsed
                .metadata()
                .tensors()
                .iter()
                .find(|t| t.name() == name)
                .unwrap_or_else(|| panic!("missing tensor {name}"));
            let n_elems: usize = desc.shape().iter().product();
            let start = desc.absolute_offset();
            let vals = if scale == 0.0 {
                vec![1.0_f32; n_elems]
            } else {
                deterministic_f32_vec(n_elems, seed, scale)
            };
            (start, f32_to_le_bytes(&vals))
        })
        .collect();
    for (start, bytes) in patches {
        raw[start..start + bytes.len()].copy_from_slice(&bytes);
    }
}

fn build_synthetic_granite_f32_gguf(
    embed_scale: f32,
    residual_scale: f32,
    attn_scale: f32,
    logit_scale: f32,
) -> Vec<u8> {
    let hidden = 16_usize;
    let ffn = 32_usize;
    let n_q = 2_usize;
    let n_kv = 2_usize;
    let head_dim = 8_usize;
    let vocab = 16_usize;

    let tokens = [
        "<pad>",
        "<bos>",
        "<eos>",
        "system",
        "user",
        "assistant",
        "\n",
        " ",
        "hello",
        "world",
        "Granite",
        "K3",
        "a",
        "b",
        "c",
        "d",
    ];
    let tok_refs: Vec<&str> = tokens.to_vec();
    let tmpl = "{{ messages[0]['content'] }}<|start_of_role|>assistant<|end_of_role|>";

    let kvs = [
        ("granite.block_count", GgufValue::Uint32(1)),
        ("granite.embedding_length", GgufValue::Uint32(hidden as u32)),
        ("granite.feed_forward_length", GgufValue::Uint32(ffn as u32)),
        (
            "granite.attention.head_count",
            GgufValue::Uint32(n_q as u32),
        ),
        (
            "granite.attention.head_count_kv",
            GgufValue::Uint32(n_kv as u32),
        ),
        (
            "granite.attention.key_length",
            GgufValue::Uint32(head_dim as u32),
        ),
        (
            "granite.rope.dimension_count",
            GgufValue::Uint32(head_dim as u32),
        ),
        ("granite.rope.freq_base", GgufValue::Float32(10_000.0)),
        (
            "granite.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1.0e-5),
        ),
        ("granite.context_length", GgufValue::Uint32(64)),
        ("granite.vocab_size", GgufValue::Uint32(vocab as u32)),
        ("granite.embedding_scale", GgufValue::Float32(embed_scale)),
        ("granite.residual_scale", GgufValue::Float32(residual_scale)),
        ("granite.attention.scale", GgufValue::Float32(attn_scale)),
        ("granite.logit_scale", GgufValue::Float32(logit_scale)),
        ("tokenizer.ggml.model", GgufValue::String("gpt2")),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(jero_core::GgufArray::String(tok_refs)),
        ),
        ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1)),
        ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2)),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(true)),
        ("tokenizer.chat_template", GgufValue::String(tmpl)),
    ];

    let emb_shape = [hidden, vocab];
    let norm_shape = [hidden];
    let q_shape = [hidden, n_q * head_dim];
    let kv_shape = [hidden, n_kv * head_dim];
    let o_shape = [n_q * head_dim, hidden];
    let gate_up_shape = [hidden, ffn];
    let down_shape = [ffn, hidden];

    let specs: [(&str, QuantType, &[usize]); 12] = [
        ("token_embd.weight", QuantType::F32, &emb_shape),
        ("blk.0.attn_norm.weight", QuantType::F32, &norm_shape),
        ("blk.0.attn_q.weight", QuantType::F32, &q_shape),
        ("blk.0.attn_k.weight", QuantType::F32, &kv_shape),
        ("blk.0.attn_v.weight", QuantType::F32, &kv_shape),
        ("blk.0.attn_output.weight", QuantType::F32, &o_shape),
        ("blk.0.ffn_norm.weight", QuantType::F32, &norm_shape),
        ("blk.0.ffn_gate.weight", QuantType::F32, &gate_up_shape),
        ("blk.0.ffn_up.weight", QuantType::F32, &gate_up_shape),
        ("blk.0.ffn_down.weight", QuantType::F32, &down_shape),
        ("output_norm.weight", QuantType::F32, &norm_shape),
        ("output.weight", QuantType::F32, &emb_shape),
    ];

    let mut raw = create_synthetic_gguf_v3_with_kvs("granite", 32, &kvs, &specs);
    fill_gguf_f32_tensors(
        &mut raw,
        &[
            ("token_embd.weight", 1, 0.05),
            ("blk.0.attn_norm.weight", 2, 0.0),
            ("blk.0.attn_q.weight", 3, 0.04),
            ("blk.0.attn_k.weight", 4, 0.04),
            ("blk.0.attn_v.weight", 5, 0.04),
            ("blk.0.attn_output.weight", 6, 0.04),
            ("blk.0.ffn_norm.weight", 7, 0.0),
            ("blk.0.ffn_gate.weight", 8, 0.04),
            ("blk.0.ffn_up.weight", 9, 0.04),
            ("blk.0.ffn_down.weight", 10, 0.04),
            ("output_norm.weight", 11, 0.0),
            ("output.weight", 12, 0.05),
        ],
    );
    raw
}

#[test]
fn test_granite_routes_to_granite_recipe_and_applies_all_four_scales() {
    let raw_baseline = build_synthetic_granite_f32_gguf(1.0, 1.0, 0.25, 1.0);
    let raw_scaled = build_synthetic_granite_f32_gguf(12.0, 0.2, 0.0625, 6.0);

    let gguf_base = GgufFile::parse(&raw_baseline).expect("parse baseline granite");
    let gguf_scaled = GgufFile::parse(&raw_scaled).expect("parse scaled granite");

    // Must route to GraniteRecipe (architecture_id == "granite"), never LlamaRecipe!
    let recipe_base = verify_model_capabilities(&gguf_base).expect("hydrate baseline granite");
    let recipe_scaled = verify_model_capabilities(&gguf_scaled).expect("hydrate scaled granite");
    assert_eq!(recipe_base.architecture_id(), "granite");
    assert_eq!(recipe_scaled.architecture_id(), "granite");

    // Pure 2D FP32 model selects X100Only on dual-cluster topology.
    assert_eq!(
        select_phase_policy_with_ime(gguf_base.metadata(), 16, 0xFFFF, true),
        ClusterPhasePolicy::X100Only
    );

    let mut kv_a = SingleSlotKvArena::new(gguf_base.metadata(), 32).expect("kv a");
    let mut kv_b = SingleSlotKvArena::new(gguf_scaled.metadata(), 32).expect("kv b");
    let mut logits_a = vec![0.0_f32; 16];
    let mut logits_b = vec![0.0_f32; 16];
    {
        let mut ctx_a =
            ExecutionContext::new(&[1, 8, 7, 9], 32, &mut logits_a, kv_a.as_mut_slice())
                .expect("ctx a");
        recipe_base
            .prefill_step(&mut ctx_a, &gguf_base)
            .expect("prefill base");
    }
    {
        let mut ctx_b =
            ExecutionContext::new(&[1, 8, 7, 9], 32, &mut logits_b, kv_b.as_mut_slice())
                .expect("ctx b");
        recipe_scaled
            .prefill_step(&mut ctx_b, &gguf_scaled)
            .expect("prefill scaled");
    }

    let max_diff = logits_a
        .iter()
        .zip(&logits_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 0.1,
        "Granite scale hyperparameters must alter output logits, max_diff={max_diff}"
    );
}

#[test]
fn test_unified_chat_templates_thinking_and_single_bos_dedup() {
    let msgs = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("Explain RVV."),
    ];

    // Qwen3 thinking enabled vs disabled (detected via `<think>` inside ChatML template)
    let qwen_tpl = ChatTemplate::new(Some(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}".to_owned(),
    ));
    let qwen_think = format_chat_messages_with_options(
        &qwen_tpl,
        &Default::default(),
        |_| None,
        |_| None,
        &msgs,
        ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
        },
    );
    let qwen_nothink = format_chat_messages_with_options(
        &qwen_tpl,
        &Default::default(),
        |_| None,
        |_| None,
        &msgs,
        ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
        },
    );
    assert!(qwen_think.contains("<|im_start|>assistant\n"));
    assert!(
        qwen_nothink.contains("<think>\n\n</think>\n"),
        "Qwen3 enable_thinking=false must inject closed think tag, got: {qwen_nothink}"
    );

    // Granite, Phi4, Gemma4, BitNet, Dory (ChatML) templates detect distinct ChatTemplateKinds and markers
    for (raw_tpl, expected_kind, expected_marker) in [
        (
            "<|start_of_role|>user<|end_of_role|>{{ content }}<|start_of_role|>assistant<|end_of_role|>",
            ChatTemplateKind::Granite,
            "<|start_of_role|>assistant<|end_of_role|>",
        ),
        (
            "<|im_start|>user<|im_sep|>{{ content }}<|im_end|><|im_start|>assistant<|im_sep|>",
            ChatTemplateKind::Phi4,
            "<|im_start|>assistant<|im_sep|>",
        ),
        (
            "<|turn>user\n{{ content }}<turn|>\n<|turn>model\n",
            ChatTemplateKind::Gemma,
            "<|turn>model\n",
        ),
        (
            "User: {{ content }}<|eot_id|>Assistant:",
            ChatTemplateKind::BitNet,
            "Assistant:",
        ),
        (
            "<|im_start|>user\n{{ content }}<|im_end|>\n<|im_start|>assistant\n",
            ChatTemplateKind::ChatMl,
            "<|im_start|>assistant\n",
        ),
    ] {
        let tpl = ChatTemplate::new(Some(raw_tpl.to_owned()));
        assert_eq!(tpl.kind(), expected_kind);
        let formatted = format_chat_messages_with_options(
            &tpl,
            &Default::default(),
            |_| None,
            |_| None,
            &msgs,
            ChatTemplateOptions::default(),
        );
        assert!(
            formatted.contains(expected_marker),
            "{expected_kind:?} formatted missing '{expected_marker}': {formatted}"
        );
    }

    // Single-BOS deduplication helper & GgufTokenizer::encode_formatted parity
    let mut dup = vec![1, 1, 9, 8];
    deduplicate_leading_bos(&mut dup, Some(1));
    assert_eq!(dup, vec![1, 9, 8]);

    let raw_gguf = build_synthetic_granite_f32_gguf(1.0, 1.0, 0.25, 1.0);
    let gguf = GgufFile::parse(&raw_gguf).expect("parse gguf");
    let tok = GgufTokenizer::from_gguf(&gguf).expect("gguf tokenizer");
    let templated = "<bos>hello world";
    let ids = encode_formatted_prompt_utf8_safe(&tok, templated, true).expect("encode formatted");
    let leading_bos_count = ids.iter().take_while(|&&id| id == 1).count();
    assert_eq!(
        leading_bos_count, 1,
        "must keep exactly one leading BOS: {ids:?}"
    );
}

#[test]
fn test_hf_tokenizer_pair_ids_and_jero_diag_rerank_docs_cli_bert_and_roberta() {
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let hidden = 8_usize;
    let heads = 2_usize;
    let ffn = 16_usize;
    let vocab = 16_usize;

    // 1. WordPiece BERT Cross-Encoder (`ms-marco-MiniLM-L-6-v2` style, 2 token_type rows)
    let bert_dir = env::temp_dir().join(format!(
        "jero_w3_bert_rerank_{}_{}",
        std::process::id(),
        seq
    ));
    std::fs::create_dir_all(&bert_dir).expect("mkdir bert_dir");
    let bert_tok_json = json!({
        "pre_tokenizer": {
            "type": "BertPreTokenizer"
        },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "rust": 4,
                "riscv": 5,
                "banana": 6,
                "vector": 7,
                "bread": 8,
                "matrix": 9
            }
        },
        "added_tokens": [
            { "id": 0, "content": "[PAD]", "special": true },
            { "id": 1, "content": "[UNK]", "special": true },
            { "id": 2, "content": "[CLS]", "special": true },
            { "id": 3, "content": "[SEP]", "special": true }
        ],
        "post_processor": {
            "type": "BertProcessing",
            "cls": ["[CLS]", 2],
            "sep": ["[SEP]", 3]
        }
    });
    std::fs::write(
        bert_dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&bert_tok_json).unwrap(),
    )
    .unwrap();
    let hf_bert = HfTokenizer::from_files(&bert_dir.join("tokenizer.json"), None).unwrap();
    let (pair_ids, type_ids) = hf_bert.encode_pair_ids("rust", "riscv matrix").unwrap();
    assert_eq!(pair_ids, vec![2, 4, 3, 5, 9, 3]);
    assert_eq!(type_ids, vec![0, 0, 0, 1, 1, 1]);

    // Build synthetic CrossEncoder SafeTensors with type_vocab_size = 2 and classifier [1, 8]
    let tensor_data: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (
            "embeddings.word_embeddings.weight",
            vec![vocab, hidden],
            deterministic_f32_vec(vocab * hidden, 1, 0.12),
        ),
        (
            "embeddings.position_embeddings.weight",
            vec![32, hidden],
            deterministic_f32_vec(32 * hidden, 2, 0.03),
        ),
        (
            "embeddings.token_type_embeddings.weight",
            vec![2, hidden],
            deterministic_f32_vec(2 * hidden, 3, 0.05),
        ),
        (
            "embeddings.LayerNorm.weight",
            vec![hidden],
            vec![1.0; hidden],
        ),
        ("embeddings.LayerNorm.bias", vec![hidden], vec![0.0; hidden]),
        (
            "encoder.layer.0.attention.self.query.weight",
            vec![hidden, hidden],
            deterministic_f32_vec(hidden * hidden, 4, 0.05),
        ),
        (
            "encoder.layer.0.attention.self.query.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 5, 0.01),
        ),
        (
            "encoder.layer.0.attention.self.key.weight",
            vec![hidden, hidden],
            deterministic_f32_vec(hidden * hidden, 6, 0.05),
        ),
        (
            "encoder.layer.0.attention.self.key.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 7, 0.01),
        ),
        (
            "encoder.layer.0.attention.self.value.weight",
            vec![hidden, hidden],
            deterministic_f32_vec(hidden * hidden, 8, 0.05),
        ),
        (
            "encoder.layer.0.attention.self.value.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 9, 0.01),
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            vec![hidden, hidden],
            deterministic_f32_vec(hidden * hidden, 10, 0.05),
        ),
        (
            "encoder.layer.0.attention.output.dense.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 11, 0.01),
        ),
        (
            "encoder.layer.0.attention.output.LayerNorm.weight",
            vec![hidden],
            vec![1.0; hidden],
        ),
        (
            "encoder.layer.0.attention.output.LayerNorm.bias",
            vec![hidden],
            vec![0.0; hidden],
        ),
        (
            "encoder.layer.0.intermediate.dense.weight",
            vec![ffn, hidden],
            deterministic_f32_vec(ffn * hidden, 12, 0.04),
        ),
        (
            "encoder.layer.0.intermediate.dense.bias",
            vec![ffn],
            deterministic_f32_vec(ffn, 13, 0.01),
        ),
        (
            "encoder.layer.0.output.dense.weight",
            vec![hidden, ffn],
            deterministic_f32_vec(hidden * ffn, 14, 0.04),
        ),
        (
            "encoder.layer.0.output.dense.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 15, 0.01),
        ),
        (
            "encoder.layer.0.output.LayerNorm.weight",
            vec![hidden],
            vec![1.0; hidden],
        ),
        (
            "encoder.layer.0.output.LayerNorm.bias",
            vec![hidden],
            vec![0.0; hidden],
        ),
        (
            "pooler.dense.weight",
            vec![hidden, hidden],
            deterministic_f32_vec(hidden * hidden, 16, 0.08),
        ),
        (
            "pooler.dense.bias",
            vec![hidden],
            deterministic_f32_vec(hidden, 17, 0.01),
        ),
        (
            "classifier.weight",
            vec![1, hidden],
            deterministic_f32_vec(hidden, 18, 0.25),
        ),
        ("classifier.bias", vec![1], vec![0.05]),
    ];
    let raw_bytes: Vec<(&str, &[usize], Vec<u8>)> = tensor_data
        .iter()
        .map(|(n, s, v)| (*n, s.as_slice(), f32_to_le_bytes(v)))
        .collect();
    let tensor_refs: Vec<(&str, QuantType, &[usize], &[u8])> = raw_bytes
        .iter()
        .map(|(n, s, b)| (*n, QuantType::F32, *s, b.as_slice()))
        .collect();
    let bert_st = create_synthetic_safetensors(
        &[
            ("general.architecture", "cross-encoder"),
            ("num_hidden_layers", "1"),
            ("hidden_size", &hidden.to_string()),
            ("num_attention_heads", &heads.to_string()),
            ("intermediate_size", &ffn.to_string()),
            ("vocab_size", &vocab.to_string()),
            ("max_position_embeddings", "32"),
            ("type_vocab_size", "2"),
            ("layer_norm_eps", "1e-5"),
        ],
        &tensor_refs,
    );
    let bert_model_path = bert_dir.join("model.safetensors");
    std::fs::write(&bert_model_path, &bert_st).unwrap();

    let out_bert = Command::new(JERO_DIAG_BIN)
        .args([
            "--model",
            bert_model_path.to_str().unwrap(),
            "--prompt",
            "rust",
            "--rerank-docs",
            "riscv matrix",
            "banana bread",
            "--threads",
            "1",
            "--n-ctx",
            "32",
            "--json",
        ])
        .output()
        .expect("run jero-diag --rerank-docs bert");
    assert!(
        out_bert.status.success(),
        "jero-diag --rerank-docs failed: {}",
        String::from_utf8_lossy(&out_bert.stderr)
    );
    let report: Value = serde_json::from_slice(&out_bert.stdout).expect("parse rerank json report");
    assert_eq!(report["coordination_profile"], "rayon");
    assert_eq!(report["phase_policy"], "x100-only");
    let results = report["results"].as_array().expect("results array");
    assert_eq!(results.len(), 2);
    assert!(
        results[0]["segment_ids_used"].as_bool().unwrap(),
        "WordPiece BERT reranker must receive non-zero token_type_ids"
    );
    let s0 = results[0]["score"].as_f64().unwrap();
    let s1 = results[1]["score"].as_f64().unwrap();
    assert!(
        s0 >= s1 && (s0 - s1).abs() > 1e-5,
        "scores must be ordered and distinct: {s0} vs {s1}"
    );
    let _ = std::fs::remove_dir_all(&bert_dir);

    // 2. XLM-RoBERTa / bge-reranker style (`type_vocab_size = 1`, all-zero `token_type_ids`)
    let rob_dir =
        env::temp_dir().join(format!("jero_w3_bge_rerank_{}_{}", std::process::id(), seq));
    std::fs::create_dir_all(&rob_dir).expect("mkdir rob_dir");
    let rob_tok_json = json!({
        "pre_tokenizer": {
            "type": "BertPreTokenizer"
        },
        "model": {
            "type": "Unigram",
            "vocab": [
                ["<pad>", -1.0],
                ["<s>", -1.0],
                ["</s>", -1.0],
                ["<unk>", -1.0],
                ["rust", -1.0],
                [" ", -1.0],
                ["riscv", -1.0],
                ["banana", -1.0]
            ]
        },
        "added_tokens": [
            { "id": 0, "content": "<pad>", "special": true },
            { "id": 1, "content": "<s>", "special": true },
            { "id": 2, "content": "</s>", "special": true },
            { "id": 3, "content": "<unk>", "special": true }
        ],
        "post_processor": {
            "type": "RobertaProcessing",
            "cls": ["<s>", 1],
            "sep": ["</s>", 2]
        }
    });
    std::fs::write(
        rob_dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&rob_tok_json).unwrap(),
    )
    .unwrap();
    let hf_rob = HfTokenizer::from_files(&rob_dir.join("tokenizer.json"), None).unwrap();
    let (rob_ids, rob_types) = hf_rob.encode_pair_ids("rust", "riscv").unwrap();
    assert_eq!(rob_ids, vec![1, 4, 2, 2, 6, 2]);
    assert!(rob_types.iter().all(|&t| t == 0));

    let one_type_shape = [1_usize, hidden];
    let rob_tensors: Vec<(&str, QuantType, &[usize], &[u8])> = tensor_refs
        .iter()
        .map(|(n, q, s, b)| {
            if *n == "embeddings.token_type_embeddings.weight" {
                (*n, *q, &one_type_shape[..], &b[..hidden * 4])
            } else {
                (*n, *q, *s, *b)
            }
        })
        .collect();
    let rob_st = create_synthetic_safetensors(
        &[
            ("general.architecture", "bge-reranker"),
            ("num_hidden_layers", "1"),
            ("hidden_size", &hidden.to_string()),
            ("num_attention_heads", &heads.to_string()),
            ("intermediate_size", &ffn.to_string()),
            ("vocab_size", &vocab.to_string()),
            ("max_position_embeddings", "32"),
            ("type_vocab_size", "1"),
            ("layer_norm_eps", "1e-5"),
        ],
        &rob_tensors,
    );
    let rob_model_path = rob_dir.join("model.safetensors");
    std::fs::write(&rob_model_path, &rob_st).unwrap();
    let out_rob = Command::new(JERO_DIAG_BIN)
        .args([
            "--model",
            rob_model_path.to_str().unwrap(),
            "--prompt",
            "rust",
            "--rerank-docs",
            "riscv",
            "banana",
            "--threads",
            "1",
            "--n-ctx",
            "32",
            "--json",
        ])
        .output()
        .expect("run jero-diag --rerank-docs bge-reranker");
    assert!(
        out_rob.status.success(),
        "jero-diag bge-reranker failed: {}",
        String::from_utf8_lossy(&out_rob.stderr)
    );
    let rob_report: Value = serde_json::from_slice(&out_rob.stdout).expect("parse rob json");
    let rob_results = rob_report["results"].as_array().unwrap();
    assert!(!rob_results[0]["segment_ids_used"].as_bool().unwrap());
    let rs0 = rob_results[0]["score"].as_f64().unwrap();
    let rs1 = rob_results[1]["score"].as_f64().unwrap();
    assert!(
        rs0 >= rs1 && (rs0 - rs1).abs() > 1e-5,
        "bge scores must differ: {rs0} vs {rs1}"
    );
    let _ = std::fs::remove_dir_all(&rob_dir);
}

#[test]
fn test_jero_diag_granite_rayon_default_and_ime_off_cli() {
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let model_path = env::temp_dir().join(format!(
        "jero_w3_granite_{}_{}.gguf",
        std::process::id(),
        seq
    ));
    let raw = build_synthetic_granite_f32_gguf(4.0, 0.25, 0.125, 2.0);
    std::fs::write(&model_path, &raw).expect("write granite gguf");

    // Verify omitted --coord defaults to "rayon", --ime off succeeds cleanly, and architecture == "granite".
    let out = Command::new(JERO_DIAG_BIN)
        .args([
            "--model",
            model_path.to_str().unwrap(),
            "--prompt",
            "hello world",
            "--raw-prompt",
            "--ime",
            "off",
            "--threads",
            "1",
            "--n-ctx",
            "64",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .expect("run jero-diag granite --ime off");
    let _ = std::fs::remove_file(&model_path);

    assert!(
        out.status.success(),
        "jero-diag granite --ime off failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).expect("parse granite json");
    assert_eq!(report["architecture"], "granite");
    assert_eq!(report["coordination_profile"], "rayon");
}

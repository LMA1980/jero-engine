//! Distributed inference coordinator supporting pipeline-parallel layer sharding and `--remote-full`.

use std::io::Write;
use std::net::TcpListener as StdTcpListener;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use jero_core::{ArchRecipe, K3Error};
use serde_json::json;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

use crate::affinity::WorkerPool;
use crate::distributed::pipeline::{
    LayerRange, PipelineStageExecutor, StageOutput, validate_contiguous_stages,
};
use crate::distributed::protocol::{
    ForwardStageRequest, NodeHelloRequest, NodeHelloResponse, PROTOCOL_VERSION,
    RemoteGenerateRequest, RpcEnvelope, STAGE_OUTPUT_HIDDEN, STAGE_OUTPUT_LOGITS,
    STAGE_OUTPUT_SAMPLED_TOKEN, SessionOpenRequest, bytes_le_to_f32_vec, f32_slice_to_le_bytes,
    read_rpc_frame, write_rpc_frame,
};
use crate::distributed::tls::{
    TlsClientSettings, build_mtls_client_config, parse_server_name, split_host_port,
    validate_loopback_insecure,
};
use crate::engine::{StopReason, sample_greedy_argmax};
use crate::standalone::{
    StandaloneTokenizer, load_standalone_tokenizer, serve_openai_with_callback,
};
use crate::weights::LockedModelWeights;

enum RpcTransport {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl AsyncRead for RpcTransport {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_read(cx, buf),
            Self::Tls(s) => Pin::new(s.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for RpcTransport {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<Result<usize, std::io::Error>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_write(cx, buf),
            Self::Tls(s) => Pin::new(s.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), std::io::Error>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_flush(cx),
            Self::Tls(s) => Pin::new(s.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<(), std::io::Error>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_shutdown(cx),
            Self::Tls(s) => Pin::new(s.as_mut()).poll_shutdown(cx),
        }
    }
}

/// Configuration for running `jero-engine --distributed`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct DistributedConfig {
    /// Ordered remote peer `host:port` endpoints.
    pub peers: Vec<String>,
    /// Optional explicit local layer shard (otherwise derived from `--layer-split` or `--remote-full`).
    pub local_layers: Option<LayerRange>,
    /// Convenience split index `K` (`0..K` local, `K..total_layers` remote).
    pub layer_split: Option<usize>,
    /// Execute full `0..total_layers` forward pass on the single remote peer.
    pub remote_full: bool,
    /// Optional single-prompt text input.
    pub prompt: Option<String>,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Context length.
    pub n_ctx: usize,
    /// Skip chat template wrapping when `true`.
    pub raw_prompt: bool,
    /// Suppress early EOS stopping when `true`.
    pub ignore_eos: bool,
    /// Emit JSON summary instead of plain text.
    pub json: bool,
    /// Optional cap on HTTP requests when serving `--serve-openai`.
    pub max_requests: Option<usize>,
    /// Mutual TLS client configuration (`None` permitted strictly when `insecure_loopback == true`).
    pub tls: Option<TlsClientSettings>,
    /// Permits plaintext loopback connections strictly on `127.0.0.1` / `::1` / `localhost`.
    pub insecure_loopback: bool,
    /// Logical hardware summary string.
    pub hardware_summary: String,
    /// Cluster label reported in diagnostics.
    pub cluster_label: String,
}

/// Connected peer RPC client with verified handshake metadata.
#[derive(Debug)]
struct PeerClient {
    addr: String,
    stream: RpcTransport,
    hello: NodeHelloResponse,
}

impl std::fmt::Debug for RpcTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plain(_) => f.write_str("Plain(TcpStream)"),
            Self::Tls(_) => f.write_str("Tls(TlsStream)"),
        }
    }
}

impl PeerClient {
    async fn connect(
        addr: &str,
        tls: Option<&TlsClientSettings>,
        insecure_loopback: bool,
        expected_arch: &str,
    ) -> Result<Self, K3Error> {
        let tcp = if insecure_loopback {
            validate_loopback_insecure(addr, "peer")?;
            TcpStream::connect(addr)
                .await
                .map_err(|e| K3Error::CapabilityMismatch {
                    architecture: "distributed_rpc".to_owned(),
                    reason: format!("failed to connect to peer '{addr}': {e}"),
                })?
        } else {
            let _ = tls.ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "distributed_tls".to_owned(),
                reason: "distributed coordinator requires --tls-ca, --tls-cert, and --tls-key (or loopback-only --insecure-loopback)"
                    .to_owned(),
            })?;
            TcpStream::connect(addr)
                .await
                .map_err(|e| K3Error::CapabilityMismatch {
                    architecture: "distributed_rpc".to_owned(),
                    reason: format!("failed to connect to peer '{addr}': {e}"),
                })?
        };
        let _ = tcp.set_nodelay(true);

        let mut stream = if let Some(tls_cfg) = tls.filter(|_| !insecure_loopback) {
            let cfg = build_mtls_client_config(tls_cfg)?;
            let connector = TlsConnector::from(cfg);
            let sni_host = match tls_cfg.server_name.as_deref() {
                Some(override_name) => override_name.to_owned(),
                None => split_host_port(addr)?.0,
            };
            let server_name = parse_server_name(&sni_host)?;
            let tls_stream = connector.connect(server_name, tcp).await.map_err(|e| {
                K3Error::CapabilityMismatch {
                    architecture: "distributed_tls".to_owned(),
                    reason: format!("mTLS handshake with peer '{addr}' failed: {e}"),
                }
            })?;
            RpcTransport::Tls(Box::new(tls_stream))
        } else {
            RpcTransport::Plain(tcp)
        };

        write_rpc_frame(
            &mut stream,
            &RpcEnvelope::NodeHelloReq(NodeHelloRequest {
                protocol_version: PROTOCOL_VERSION,
                client_node_id: "jero-coordinator".to_owned(),
                expected_arch: expected_arch.to_owned(),
            }),
        )
        .await
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("failed to send NodeHello to '{addr}': {e}"),
        })?;

        let hello = match read_rpc_frame(&mut stream).await {
            Ok(Some(RpcEnvelope::NodeHelloResp(h))) => h,
            Ok(other) => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "distributed_rpc".to_owned(),
                    reason: format!("unexpected hello response from '{addr}': {other:?}"),
                });
            }
            Err(e) => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "distributed_rpc".to_owned(),
                    reason: format!("failed to read NodeHelloResponse from '{addr}': {e}"),
                });
            }
        };

        if hello.protocol_version != PROTOCOL_VERSION {
            return Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "protocol version mismatch with '{addr}': got {}, expected {PROTOCOL_VERSION}",
                    hello.protocol_version
                ),
            });
        }
        if !expected_arch.is_empty() && hello.arch != expected_arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "architecture mismatch with '{addr}': got '{}', expected '{expected_arch}'",
                    hello.arch
                ),
            });
        }

        Ok(Self {
            addr: addr.to_owned(),
            stream,
            hello,
        })
    }

    async fn open_session(&mut self, session_id: u64, n_ctx: usize) -> Result<(), K3Error> {
        let req = SessionOpenRequest {
            session_id,
            n_ctx: u32::try_from(n_ctx).unwrap_or(u32::MAX),
            layer_start: self.hello.layer_start,
            layer_end: self.hello.layer_end,
        };
        write_rpc_frame(&mut self.stream, &RpcEnvelope::SessionOpenReq(req))
            .await
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!("send SessionOpen failed for '{}': {e}", self.addr),
            })?;
        match read_rpc_frame(&mut self.stream).await {
            Ok(Some(RpcEnvelope::SessionOpenResp(resp))) if resp.status == 0 => Ok(()),
            Ok(Some(RpcEnvelope::SessionOpenResp(resp))) => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "peer '{}' rejected SessionOpen (status {}): {}",
                    self.addr, resp.status, resp.message
                ),
            }),
            other => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "invalid SessionOpenResponse from '{}': {other:?}",
                    self.addr
                ),
            }),
        }
    }

    async fn forward_stage(
        &mut self,
        session_id: u64,
        seq_pos: usize,
        seq_len: usize,
        is_prefill: bool,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<(StageOutput, u64, f64), K3Error> {
        let req_bytes = f32_slice_to_le_bytes(hidden);
        let tx_bytes = req_bytes.len() as u64;
        let req = ForwardStageRequest {
            session_id,
            seq_pos: u32::try_from(seq_pos).unwrap_or(u32::MAX),
            seq_len: u32::try_from(seq_len).unwrap_or(u32::MAX),
            is_prefill,
            layer_start: self.hello.layer_start,
            layer_end: self.hello.layer_end,
            tokens: tokens.to_vec(),
            hidden_le_bytes: req_bytes,
        };
        let t0 = Instant::now();
        write_rpc_frame(&mut self.stream, &RpcEnvelope::ForwardStageReq(req))
            .await
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!("send ForwardStage failed for '{}': {e}", self.addr),
            })?;
        match read_rpc_frame(&mut self.stream).await {
            Ok(Some(RpcEnvelope::ForwardStageResp(resp))) if resp.status == 0 => {
                let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let total_bytes = tx_bytes.saturating_add(resp.payload_le_bytes.len() as u64);
                match resp.output_kind {
                    STAGE_OUTPUT_HIDDEN => Ok((
                        StageOutput::Hidden(bytes_le_to_f32_vec(&resp.payload_le_bytes)?),
                        total_bytes,
                        rtt_ms,
                    )),
                    STAGE_OUTPUT_LOGITS => Ok((
                        StageOutput::Logits(bytes_le_to_f32_vec(&resp.payload_le_bytes)?),
                        total_bytes,
                        rtt_ms,
                    )),
                    STAGE_OUTPUT_SAMPLED_TOKEN => Err(K3Error::CapabilityMismatch {
                        architecture: "distributed_rpc".to_owned(),
                        reason: "unexpected sampled-token-only stage output".to_owned(),
                    }),
                    other => Err(K3Error::CapabilityMismatch {
                        architecture: "distributed_rpc".to_owned(),
                        reason: format!("unknown stage output_kind {other}"),
                    }),
                }
            }
            Ok(Some(RpcEnvelope::ForwardStageResp(resp))) => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "peer '{}' ForwardStage error (status {}): {}",
                    self.addr, resp.status, resp.message
                ),
            }),
            other => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "invalid ForwardStageResponse from '{}': {other:?}",
                    self.addr
                ),
            }),
        }
    }

    async fn remote_generate(
        &mut self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: usize,
        n_ctx: usize,
        ignore_eos: bool,
    ) -> Result<(Vec<u32>, StopReason, u64, u64), K3Error> {
        let req = RemoteGenerateRequest {
            session_id,
            prompt_tokens: prompt_tokens.to_vec(),
            max_tokens: u32::try_from(max_tokens).unwrap_or(u32::MAX),
            n_ctx: u32::try_from(n_ctx).unwrap_or(u32::MAX),
            ignore_eos,
        };
        write_rpc_frame(&mut self.stream, &RpcEnvelope::RemoteGenerateReq(req))
            .await
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!("send RemoteGenerate failed for '{}': {e}", self.addr),
            })?;
        match read_rpc_frame(&mut self.stream).await {
            Ok(Some(RpcEnvelope::RemoteGenerateResp(resp))) if resp.status == 0 => {
                let stop = if resp.stop_reason_kind == 1 {
                    StopReason::EosToken {
                        token_id: resp.stop_token_id,
                    }
                } else {
                    StopReason::MaxTokens
                };
                Ok((
                    resp.generated_tokens,
                    stop,
                    resp.prefill_micros,
                    resp.decode_micros,
                ))
            }
            Ok(Some(RpcEnvelope::RemoteGenerateResp(resp))) => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "peer '{}' RemoteGenerate error (status {}): {}",
                    self.addr, resp.status, resp.message
                ),
            }),
            other => Err(K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!(
                    "invalid RemoteGenerateResponse from '{}': {other:?}",
                    self.addr
                ),
            }),
        }
    }
}

/// Completed distributed generation result and timing breakdown.
#[derive(Debug, Clone)]
pub struct DistributedGenerationResult {
    /// Generated token IDs.
    pub token_ids: Vec<u32>,
    /// Decoded generated text.
    pub text: String,
    /// Stop reason.
    pub stop_reason: StopReason,
    /// Prefill latency in milliseconds.
    pub prefill_ms: f64,
    /// Decode latency in milliseconds.
    pub decode_ms: f64,
    /// Mode description (`"remote-full"` or `"pipeline"`).
    pub mode: String,
    /// Verified peer hardware descriptions.
    pub peer_summaries: Vec<String>,
    /// Median per-token RPC round-trip latency in milliseconds (decode steps only).
    pub rpc_roundtrip_ms_p50: f64,
    /// Mean payload bytes exchanged per decode step (`tx + rx`).
    pub bytes_per_token: u64,
}

/// Active coordinator connected to one or more remote RPC stage nodes.
#[derive(Debug)]
pub struct DistributedCoordinator {
    local_stage: Option<PipelineStageExecutor>,
    peers: Vec<PeerClient>,
    remote_full: bool,
    tokenizer: StandaloneTokenizer,
    n_ctx: usize,
    ignore_eos: bool,
    next_session_id: u64,
}

impl DistributedCoordinator {
    /// Connects to all configured peers, validates contiguous layer coverage, and initializes
    /// local shard execution when running pipeline-parallel mode.
    ///
    /// # Errors
    /// Returns [`K3Error`] on missing peers, TLS errors, handshake mismatches, or non-contiguous layers.
    pub async fn connect(
        config: &DistributedConfig,
        weights: Arc<LockedModelWeights>,
        recipe: Arc<dyn ArchRecipe>,
        tokenizer: StandaloneTokenizer,
    ) -> Result<Self, K3Error> {
        if config.peers.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "distributed".to_owned(),
                reason: "distributed mode requires at least one --peer <host:port>".to_owned(),
            });
        }
        let expected_arch = weights.metadata().architecture().to_owned();
        let total_layers = crate::distributed::pipeline::model_total_layers(weights.as_ref());
        let local_hidden = crate::distributed::pipeline::model_hidden_dim(weights.as_ref());

        let mut peers = Vec::with_capacity(config.peers.len());
        for addr in &config.peers {
            peers.push(
                PeerClient::connect(
                    addr,
                    config.tls.as_ref(),
                    config.insecure_loopback,
                    &expected_arch,
                )
                .await?,
            );
        }

        let local_stage = if config.remote_full {
            if peers.len() != 1 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "distributed".to_owned(),
                    reason: "--remote-full accepts exactly one --peer".to_owned(),
                });
            }
            let r = LayerRange::new(
                usize::try_from(peers[0].hello.layer_start).unwrap_or(usize::MAX),
                usize::try_from(peers[0].hello.layer_end).unwrap_or(0),
            )?;
            validate_contiguous_stages(&[r], total_layers)?;
            None
        } else {
            let local_range = if let Some(explicit) = config.local_layers {
                explicit
            } else if let Some(split_k) = config.layer_split {
                LayerRange::new(0, split_k)?
            } else {
                let first_remote =
                    usize::try_from(peers[0].hello.layer_start).unwrap_or(total_layers);
                if first_remote == 0 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "distributed".to_owned(),
                        reason:
                            "peer starts at layer 0; specify --remote-full or start peer at K > 0"
                                .to_owned(),
                    });
                }
                LayerRange::new(0, first_remote)?
            };

            let mut all_ranges = Vec::with_capacity(1 + peers.len());
            all_ranges.push(local_range);
            for p in &peers {
                let peer_hidden = usize::try_from(p.hello.hidden_dim).unwrap_or(0);
                if peer_hidden != local_hidden {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "distributed".to_owned(),
                        reason: format!(
                            "hidden_dim mismatch with '{}': peer={peer_hidden}, local={local_hidden}",
                            p.addr
                        ),
                    });
                }
                all_ranges.push(LayerRange::new(
                    usize::try_from(p.hello.layer_start).unwrap_or(usize::MAX),
                    usize::try_from(p.hello.layer_end).unwrap_or(0),
                )?);
            }
            validate_contiguous_stages(&all_ranges, total_layers)?;
            Some(PipelineStageExecutor::try_new(
                weights,
                recipe,
                local_range,
                config.n_ctx,
            )?)
        };

        Ok(Self {
            local_stage,
            peers,
            remote_full: config.remote_full,
            tokenizer,
            n_ctx: config.n_ctx,
            ignore_eos: config.ignore_eos,
            next_session_id: 1,
        })
    }

    async fn forward_pipeline_step(
        &mut self,
        session_id: u64,
        pos: usize,
        seq_len: usize,
        is_prefill: bool,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, u64, f64), K3Error> {
        let local = self
            .local_stage
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "distributed".to_owned(),
                reason: "missing local stage executor in pipeline mode".to_owned(),
            })?;
        let mut stage_out = local.execute_stage(pos, seq_len, is_prefill, tokens, &[])?;
        let mut step_bytes = 0_u64;
        let mut step_rtt_ms = 0.0_f64;
        for peer in &mut self.peers {
            let hidden = match stage_out {
                StageOutput::Hidden(h) => h,
                StageOutput::Logits(_) => {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "distributed".to_owned(),
                        reason: "intermediate stage unexpectedly returned logits".to_owned(),
                    });
                }
            };
            let (out, bytes, rtt) = peer
                .forward_stage(session_id, pos, seq_len, is_prefill, tokens, &hidden)
                .await?;
            stage_out = out;
            step_bytes = step_bytes.saturating_add(bytes);
            step_rtt_ms += rtt;
        }
        match stage_out {
            StageOutput::Logits(l) => Ok((l, step_bytes, step_rtt_ms)),
            StageOutput::Hidden(_) => Err(K3Error::CapabilityMismatch {
                architecture: "distributed".to_owned(),
                reason: "terminal pipeline stage did not return logits".to_owned(),
            }),
        }
    }

    /// Generates `max_tokens` deterministically across the distributed node topology.
    ///
    /// # Errors
    /// Returns [`K3Error`] on RPC failure, context overflow, or invalid stage outputs.
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates remote-full vs pipeline session open, prefill, decode, and RPC metrics"
    )]
    pub async fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<DistributedGenerationResult, K3Error> {
        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        let peer_summaries: Vec<String> = self
            .peers
            .iter()
            .map(|p| {
                format!(
                    "{}[{}..{}]: {}",
                    p.addr, p.hello.layer_start, p.hello.layer_end, p.hello.hardware_summary
                )
            })
            .collect();

        if self.remote_full {
            let (token_ids, stop_reason, prefill_us, decode_us) = self.peers[0]
                .remote_generate(
                    session_id,
                    prompt_tokens,
                    max_tokens,
                    self.n_ctx,
                    self.ignore_eos,
                )
                .await?;
            let text = self.tokenizer.decode(&token_ids);
            #[expect(clippy::cast_precision_loss, reason = "microseconds to ms display")]
            return Ok(DistributedGenerationResult {
                token_ids,
                text,
                stop_reason,
                prefill_ms: prefill_us as f64 / 1000.0,
                decode_ms: decode_us as f64 / 1000.0,
                mode: "remote-full".to_owned(),
                peer_summaries,
                rpc_roundtrip_ms_p50: 0.0,
                bytes_per_token: 0,
            });
        }

        for peer in &mut self.peers {
            peer.open_session(session_id, self.n_ctx).await?;
        }
        if let Some(local) = self.local_stage.as_mut() {
            local.reset_kv();
        } else {
            return Err(K3Error::CapabilityMismatch {
                architecture: "distributed".to_owned(),
                reason: "missing local stage executor in pipeline mode".to_owned(),
            });
        }

        let prefill_start = Instant::now();
        let (mut logits, _pf_bytes, _pf_rtt) = self
            .forward_pipeline_step(session_id, 0, prompt_tokens.len(), true, prompt_tokens)
            .await?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let stop_ids = self.tokenizer.stop_token_ids().to_vec();
        let mut generated = Vec::new();
        let mut stop_reason = StopReason::MaxTokens;
        let mut pos = prompt_tokens.len();
        let mut rpc_rtts = Vec::with_capacity(max_tokens);
        let mut rpc_bytes_total = 0_u64;
        let decode_start = Instant::now();

        if max_tokens > 0 {
            let mut next_tok = sample_greedy_argmax(&logits).unwrap_or(0);
            for _step in 0..max_tokens {
                generated.push(next_tok);
                if !self.ignore_eos && stop_ids.contains(&next_tok) {
                    stop_reason = StopReason::EosToken { token_id: next_tok };
                    break;
                }
                if generated.len() >= max_tokens || pos >= self.n_ctx {
                    stop_reason = StopReason::MaxTokens;
                    break;
                }
                let (next_logits, step_bytes, step_rtt) = self
                    .forward_pipeline_step(session_id, pos, 1, false, &[next_tok])
                    .await?;
                logits = next_logits;
                rpc_bytes_total = rpc_bytes_total.saturating_add(step_bytes);
                rpc_rtts.push(step_rtt);
                pos += 1;
                next_tok = sample_greedy_argmax(&logits).unwrap_or(0);
            }
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let rpc_roundtrip_ms_p50 = if rpc_rtts.is_empty() {
            0.0
        } else {
            rpc_rtts.sort_by(f64::total_cmp);
            rpc_rtts[rpc_rtts.len() / 2]
        };
        let bytes_per_token = if rpc_rtts.is_empty() {
            0
        } else {
            rpc_bytes_total / (rpc_rtts.len() as u64)
        };
        let text = self.tokenizer.decode(&generated);

        Ok(DistributedGenerationResult {
            token_ids: generated,
            text,
            stop_reason,
            prefill_ms,
            decode_ms,
            mode: "pipeline".to_owned(),
            peer_summaries,
            rpc_roundtrip_ms_p50,
            bytes_per_token,
        })
    }
}

/// Runs `jero-engine --distributed` in either single-prompt mode or OpenAI-compatible HTTP mode.
///
/// # Errors
/// Returns [`K3Error`] on missing mode arguments, connection/mTLS failure, or generation errors.
pub async fn run_distributed<W: Write>(
    config: &DistributedConfig,
    weights: Arc<LockedModelWeights>,
    recipe: Arc<dyn ArchRecipe>,
    _pool: &WorkerPool,
    openai_listener: Option<StdTcpListener>,
    mut out: W,
) -> Result<(), K3Error> {
    let vocab = crate::distributed::pipeline::model_vocab_size(weights.as_ref());
    let tokenizer = load_standalone_tokenizer(weights.as_ref(), vocab);
    let mut coord =
        DistributedCoordinator::connect(config, Arc::clone(&weights), recipe, tokenizer.clone())
            .await?;

    if let Some(listener) = openai_listener {
        let model_id = weights.metadata().architecture().to_owned();
        let rt = tokio::runtime::Handle::current();
        let default_max = config.max_tokens;
        let hardware = config.hardware_summary.clone();
        let cluster = config.cluster_label.clone();
        return serve_openai_with_callback(
            &listener,
            &model_id,
            &hardware,
            &cluster,
            if config.remote_full {
                "distributed-remote-full"
            } else {
                "distributed-pipeline"
            },
            config.max_requests,
            default_max,
            &mut out,
            |prompt, max_toks| {
                let ids = tokenizer.encode(prompt, config.raw_prompt);
                let res = rt.block_on(coord.generate_tokens(&ids, max_toks))?;
                Ok((ids.len(), res.token_ids, res.text, res.stop_reason))
            },
        );
    }

    let prompt = config
        .prompt
        .as_deref()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "distributed".to_owned(),
            reason: "distributed mode requires either --prompt <text> or --serve-openai <ip:port>"
                .to_owned(),
        })?;
    let prompt_tokens = coord.tokenizer.encode(prompt, config.raw_prompt);
    let res = coord
        .generate_tokens(&prompt_tokens, config.max_tokens)
        .await?;
    let stop_str = match res.stop_reason {
        StopReason::EosToken { token_id } => format!("eos:{token_id}"),
        StopReason::MaxTokens => "max_tokens".to_owned(),
    };
    #[expect(clippy::cast_precision_loss, reason = "token count fits in f64")]
    let tok_per_sec = if res.decode_ms > 0.0 {
        (res.token_ids.len() as f64) / (res.decode_ms / 1000.0)
    } else {
        0.0
    };

    if config.json {
        let payload = json!({
            "mode": format!("distributed-{}", res.mode),
            "hardware": config.hardware_summary,
            "cluster": config.cluster_label,
            "peers": res.peer_summaries,
            "prompt_tokens": prompt_tokens.len(),
            "generated_tokens": res.token_ids.len(),
            "generated_token_ids": res.token_ids,
            "text": res.text,
            "stop_reason": stop_str,
            "prefill_ms": res.prefill_ms,
            "decode_ms": res.decode_ms,
            "tokens_per_sec": tok_per_sec,
            "rpc_roundtrip_ms_p50": res.rpc_roundtrip_ms_p50,
            "bytes_per_token": res.bytes_per_token,
        });
        let _ = writeln!(out, "{payload}");
    } else {
        let _ = writeln!(out, "{}", res.text);
    }
    let _ = out.flush();
    Ok(())
}

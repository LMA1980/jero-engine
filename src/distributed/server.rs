//! Distributed RPC server hosting a full model or layer shard over `rustls` mutual TLS.

use std::io::Write;
use std::net::TcpListener as StdTcpListener;
use std::sync::Arc;
use std::time::Instant;

use jero_core::{ArchRecipe, K3Error};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio_rustls::TlsAcceptor;

use crate::affinity::WorkerPool;
use crate::chat_template::discover_stop_token_ids;
use crate::distributed::pipeline::{LayerRange, PipelineStageExecutor, StageOutput};
use crate::distributed::protocol::{
    ForwardStageResponse, NodeHelloResponse, NodePongResponse, PROTOCOL_VERSION, RpcEnvelope,
    STAGE_OUTPUT_HIDDEN, STAGE_OUTPUT_LOGITS, SessionOpenResponse, SessionResetResponse,
    bytes_le_to_f32_vec, f32_slice_to_le_bytes, read_rpc_frame, write_rpc_frame,
};
use crate::distributed::tls::{
    TlsServerSettings, build_mtls_server_config, validate_loopback_insecure,
};
use crate::engine::StopReason;
use crate::weights::LockedModelWeights;
use jero_tokenizer::GgufTokenizer;

/// Configuration for running `jero-engine --rpc-listen`.
#[derive(Debug, Clone)]
pub struct RpcServerConfig {
    /// Listen endpoint string (used for loopback security validation).
    pub bind_addr: String,
    /// Optional explicit layer range hosted by this node (`None` = full `0..total_layers`).
    pub layer_range: Option<LayerRange>,
    /// Context capacity allocated for the node's KV cache.
    pub n_ctx: usize,
    /// Logical node identifier echoed in `NodeHelloResponse`.
    pub node_id: String,
    /// Human-readable hardware summary echoed in `NodeHelloResponse`.
    pub hardware_summary: String,
    /// Mutual TLS server settings (`None` permitted strictly when `insecure_loopback == true`).
    pub tls: Option<TlsServerSettings>,
    /// Permits plaintext loopback connections strictly on `127.0.0.1` / `::1` / `localhost`.
    pub insecure_loopback: bool,
    /// Optional cap on accepted connections (used by automated tests and diagnostics).
    pub max_connections: Option<usize>,
}

struct ServerState {
    executor: Mutex<PipelineStageExecutor>,
    pool: WorkerPool,
    stop_token_ids: Vec<u32>,
    node_id: String,
    hardware_summary: String,
}

/// Runs the distributed RPC server on a pre-bound [`StdTcpListener`].
///
/// Immediately prints `JERO_RPC_LISTEN_ADDR=<ip:port>` to `stdout_out` and flushes so launching
/// supervisors or test harnesses can discover ephemeral `:0` ports without polling.
///
/// # Errors
/// Returns [`K3Error`] on invalid TLS/loopback configuration, invalid layer range, or socket failure.
#[allow(clippy::too_many_lines)]
pub async fn run_rpc_server<W: Write>(
    config: RpcServerConfig,
    listener: StdTcpListener,
    weights: Arc<LockedModelWeights>,
    recipe: Arc<dyn ArchRecipe>,
    pool: WorkerPool,
    mut stdout_out: W,
) -> Result<(), K3Error> {
    let acceptor = if config.insecure_loopback {
        validate_loopback_insecure(&config.bind_addr, "bind")?;
        let local_ip = listener
            .local_addr()
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!("failed to query listener local_addr: {e}"),
            })?;
        validate_loopback_insecure(&local_ip.to_string(), "bind")?;
        None
    } else {
        let tls_cfg = config.tls.as_ref().ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: "RPC server requires --tls-ca, --tls-cert, and --tls-key (or loopback-only --insecure-loopback)"
                .to_owned(),
        })?;
        Some(TlsAcceptor::from(build_mtls_server_config(tls_cfg)?))
    };

    let total_layers = crate::distributed::pipeline::model_total_layers(weights.as_ref());
    let range = config.layer_range.unwrap_or(LayerRange {
        start: 0,
        end: total_layers,
    });
    let executor =
        PipelineStageExecutor::try_new(Arc::clone(&weights), recipe, range, config.n_ctx)?;

    let stop_token_ids = jero_core::GgufFile::parse(weights.as_bytes())
        .ok()
        .and_then(|gguf| GgufTokenizer::from_gguf(&gguf).ok())
        .map(|tok| discover_stop_token_ids(&tok))
        .unwrap_or_default();

    listener
        .set_nonblocking(true)
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("failed to set RPC listener non-blocking: {e}"),
        })?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("failed to read RPC listener local_addr: {e}"),
        })?;
    let tokio_listener =
        TcpListener::from_std(listener).map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("failed to convert std TcpListener to tokio: {e}"),
        })?;

    let _ = writeln!(stdout_out, "JERO_RPC_LISTEN_ADDR={local_addr}");
    let _ = stdout_out.flush();

    let state = Arc::new(ServerState {
        executor: Mutex::new(executor),
        pool,
        stop_token_ids,
        node_id: config.node_id,
        hardware_summary: config.hardware_summary,
    });

    let mut accepted = 0_usize;
    let mut handles = Vec::new();
    loop {
        if let Some(limit) = config.max_connections
            && accepted >= limit
        {
            break;
        }
        let (stream, _peer) = match tokio_listener.accept().await {
            Ok(pair) => pair,
            Err(e) => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "distributed_rpc".to_owned(),
                    reason: format!("RPC accept failed: {e}"),
                });
            }
        };
        let _ = stream.set_nodelay(true);
        accepted += 1;
        handles.retain(|h: &tokio::task::JoinHandle<()>| !h.is_finished());
        let state_ref = Arc::clone(&state);
        if let Some(ref tls_acceptor) = acceptor {
            let acceptor_clone = tls_acceptor.clone();
            handles.push(tokio::spawn(async move {
                if let Ok(tls_stream) = acceptor_clone.accept(stream).await {
                    let _ = handle_client_stream(tls_stream, state_ref).await;
                }
            }));
        } else {
            handles.push(tokio::spawn(async move {
                let _ = handle_client_stream(stream, state_ref).await;
            }));
        }
    }
    for handle in handles {
        let _ = handle.await;
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_client_stream<S>(
    mut stream: S,
    state: Arc<ServerState>,
) -> Result<(), std::io::Error>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    while let Some(msg) = read_rpc_frame(&mut stream).await? {
        let reply = match msg {
            RpcEnvelope::NodeHelloReq(req) => {
                let exec = state.executor.lock().await;
                let _ = req;
                RpcEnvelope::NodeHelloResp(NodeHelloResponse {
                    protocol_version: PROTOCOL_VERSION,
                    node_id: state.node_id.clone(),
                    arch: exec.architecture().to_owned(),
                    hardware_summary: state.hardware_summary.clone(),
                    total_layers: u32::try_from(exec.total_layers()).unwrap_or(u32::MAX),
                    layer_start: u32::try_from(exec.range().start).unwrap_or(u32::MAX),
                    layer_end: u32::try_from(exec.range().end).unwrap_or(u32::MAX),
                    hidden_dim: u32::try_from(exec.hidden_dim()).unwrap_or(u32::MAX),
                    vocab_size: u32::try_from(exec.vocab_size()).unwrap_or(u32::MAX),
                    max_n_ctx: u32::try_from(exec.n_ctx()).unwrap_or(u32::MAX),
                })
            }
            RpcEnvelope::NodePingReq(req) => {
                RpcEnvelope::NodePongResp(NodePongResponse { nonce: req.nonce })
            }
            RpcEnvelope::SessionOpenReq(req) => {
                let mut exec = state.executor.lock().await;
                exec.reset_kv();
                let req_start = usize::try_from(req.layer_start).ok();
                let req_end = usize::try_from(req.layer_end).ok();
                let ok_range = match (req_start, req_end) {
                    (Some(s), Some(e)) => s < e && s >= exec.range().start && e <= exec.range().end,
                    _ => false,
                };
                let ok_ctx = usize::try_from(req.n_ctx).unwrap_or(usize::MAX) <= exec.n_ctx();
                if !ok_range {
                    RpcEnvelope::SessionOpenResp(SessionOpenResponse {
                        session_id: req.session_id,
                        status: 10,
                        message: format!(
                            "layer range mismatch: requested {}..{}, server hosts {}",
                            req.layer_start,
                            req.layer_end,
                            exec.range().format_spec()
                        ),
                    })
                } else if !ok_ctx {
                    RpcEnvelope::SessionOpenResp(SessionOpenResponse {
                        session_id: req.session_id,
                        status: 12,
                        message: format!(
                            "requested n_ctx {} exceeds server max_n_ctx {}",
                            req.n_ctx,
                            exec.n_ctx()
                        ),
                    })
                } else {
                    RpcEnvelope::SessionOpenResp(SessionOpenResponse {
                        session_id: req.session_id,
                        status: 0,
                        message: String::new(),
                    })
                }
            }
            RpcEnvelope::SessionResetReq(req) => {
                let mut exec = state.executor.lock().await;
                exec.reset_kv();
                RpcEnvelope::SessionResetResp(SessionResetResponse {
                    session_id: req.session_id,
                    status: 0,
                    message: String::new(),
                })
            }
            RpcEnvelope::ForwardStageReq(req) => {
                let mut exec = state.executor.lock().await;
                let start_t = Instant::now();
                let hidden = match bytes_le_to_f32_vec(&req.hidden_le_bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        write_rpc_frame(
                            &mut stream,
                            &RpcEnvelope::ForwardStageResp(ForwardStageResponse {
                                session_id: req.session_id,
                                status: 13,
                                output_kind: 0,
                                sampled_token: 0,
                                payload_le_bytes: Vec::new(),
                                compute_micros: 0,
                                message: e.to_string(),
                            }),
                        )
                        .await?;
                        continue;
                    }
                };
                let active_range = LayerRange::new(
                    usize::try_from(req.layer_start).unwrap_or(0),
                    usize::try_from(req.layer_end).unwrap_or(0),
                )
                .ok();
                let res = exec.execute_stage_with_pool(
                    usize::try_from(req.seq_pos).unwrap_or(0),
                    usize::try_from(req.seq_len).unwrap_or(0),
                    req.is_prefill,
                    &req.tokens,
                    &hidden,
                    active_range,
                    Some(&state.pool),
                );
                let compute_micros =
                    u64::try_from(start_t.elapsed().as_micros()).unwrap_or(u64::MAX);
                match res {
                    Ok(StageOutput::Hidden(values)) => {
                        RpcEnvelope::ForwardStageResp(ForwardStageResponse {
                            session_id: req.session_id,
                            status: 0,
                            output_kind: STAGE_OUTPUT_HIDDEN,
                            sampled_token: 0,
                            payload_le_bytes: f32_slice_to_le_bytes(&values),
                            compute_micros,
                            message: String::new(),
                        })
                    }
                    Ok(StageOutput::Logits(values)) => {
                        RpcEnvelope::ForwardStageResp(ForwardStageResponse {
                            session_id: req.session_id,
                            status: 0,
                            output_kind: STAGE_OUTPUT_LOGITS,
                            sampled_token: 0,
                            payload_le_bytes: f32_slice_to_le_bytes(&values),
                            compute_micros,
                            message: String::new(),
                        })
                    }
                    Err(e) => RpcEnvelope::ForwardStageResp(ForwardStageResponse {
                        session_id: req.session_id,
                        status: 10,
                        output_kind: 0,
                        sampled_token: 0,
                        payload_le_bytes: Vec::new(),
                        compute_micros,
                        message: e.to_string(),
                    }),
                }
            }
            RpcEnvelope::RemoteGenerateReq(req) => {
                let mut exec = state.executor.lock().await;
                match exec.generate_full(
                    &req.prompt_tokens,
                    usize::try_from(req.max_tokens).unwrap_or(0),
                    &state.stop_token_ids,
                    req.ignore_eos,
                    &state.pool,
                ) {
                    Ok(out) => {
                        let (kind, tok) = match out.stop_reason {
                            StopReason::EosToken { token_id } => (1_u32, token_id),
                            StopReason::MaxTokens => (2_u32, 0),
                        };
                        RpcEnvelope::RemoteGenerateResp(
                            crate::distributed::protocol::RemoteGenerateResponse {
                                session_id: req.session_id,
                                status: 0,
                                generated_tokens: out.tokens,
                                stop_reason_kind: kind,
                                stop_token_id: tok,
                                prefill_micros: out.prefill_micros,
                                decode_micros: out.decode_micros,
                                message: String::new(),
                            },
                        )
                    }
                    Err(e) => RpcEnvelope::RemoteGenerateResp(
                        crate::distributed::protocol::RemoteGenerateResponse {
                            session_id: req.session_id,
                            status: 10,
                            generated_tokens: Vec::new(),
                            stop_reason_kind: 0,
                            stop_token_id: 0,
                            prefill_micros: 0,
                            decode_micros: 0,
                            message: e.to_string(),
                        },
                    ),
                }
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unexpected client RPC message tag {}", other.msg_type()),
                ));
            }
        };
        write_rpc_frame(&mut stream, &reply).await?;
    }
    Ok(())
}

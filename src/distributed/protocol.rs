//! Apache Fory binary RPC schema (`type IDs 301..=312`) and framed async transport.
//!
//! All tensor payloads are encoded as little-endian IEEE-754 `f32` byte arrays for unambiguous
//! cross-ISA serialization between `aarch64` and `riscv64` compute nodes.

#![allow(clippy::used_underscore_binding)]

use std::io;
use std::sync::OnceLock;

use fory::{Fory, ForyStruct};
use jero_core::K3Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// 4-byte ASCII magic (`"JRDP"`) prefixing every distributed RPC frame.
pub const FRAME_MAGIC: u32 = 0x4A52_4450;

/// Current distributed RPC wire protocol version.
pub const PROTOCOL_VERSION: u32 = 1;

/// Hard maximum RPC frame payload size (`64 MiB`) enforced prior to allocation.
pub const MAX_RPC_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Header byte width: `magic: u32 | msg_type: u16 | flags: u16 | payload_len: u32`.
pub const FRAME_HEADER_BYTES: usize = 12;

/// Fory type ID / message tag for [`NodeHelloRequest`].
pub const RPC_MSG_NODE_HELLO_REQ: u16 = 301;
/// Fory type ID / message tag for [`NodeHelloResponse`].
pub const RPC_MSG_NODE_HELLO_RESP: u16 = 302;
/// Fory type ID / message tag for [`SessionOpenRequest`].
pub const RPC_MSG_SESSION_OPEN_REQ: u16 = 303;
/// Fory type ID / message tag for [`SessionOpenResponse`].
pub const RPC_MSG_SESSION_OPEN_RESP: u16 = 304;
/// Fory type ID / message tag for [`SessionResetRequest`].
pub const RPC_MSG_SESSION_RESET_REQ: u16 = 305;
/// Fory type ID / message tag for [`SessionResetResponse`].
pub const RPC_MSG_SESSION_RESET_RESP: u16 = 306;
/// Fory type ID / message tag for [`ForwardStageRequest`].
pub const RPC_MSG_FORWARD_STAGE_REQ: u16 = 307;
/// Fory type ID / message tag for [`ForwardStageResponse`].
pub const RPC_MSG_FORWARD_STAGE_RESP: u16 = 308;
/// Fory type ID / message tag for [`RemoteGenerateRequest`].
pub const RPC_MSG_REMOTE_GENERATE_REQ: u16 = 309;
/// Fory type ID / message tag for [`RemoteGenerateResponse`].
pub const RPC_MSG_REMOTE_GENERATE_RESP: u16 = 310;
/// Fory type ID / message tag for [`NodePingRequest`].
pub const RPC_MSG_NODE_PING_REQ: u16 = 311;
/// Fory type ID / message tag for [`NodePongResponse`].
pub const RPC_MSG_NODE_PONG_RESP: u16 = 312;

/// Output payload tag indicating hidden activations `[seq_len * hidden_dim]` (`f32` LE bytes).
pub const STAGE_OUTPUT_HIDDEN: u32 = 1;
/// Output payload tag indicating final vocabulary logits `[vocab_size]` (`f32` LE bytes).
pub const STAGE_OUTPUT_LOGITS: u32 = 2;
/// Output payload tag indicating a greedy-sampled token ID in `sampled_token`.
pub const STAGE_OUTPUT_SAMPLED_TOKEN: u32 = 3;

/// Initial capability handshake sent by coordinator to each RPC stage node.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct NodeHelloRequest {
    /// Wire protocol version requested by the coordinator.
    pub protocol_version: u32,
    /// Logical identifier of the connecting coordinator node.
    pub client_node_id: String,
    /// Expected model architecture string (empty skips strict check).
    pub expected_arch: String,
}

/// Stage node capability response returned during handshake.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct NodeHelloResponse {
    /// Wire protocol version implemented by the server node.
    pub protocol_version: u32,
    /// Logical server node identifier.
    pub node_id: String,
    /// Loaded model architecture identifier.
    pub arch: String,
    /// Human-readable hardware/ISA summary.
    pub hardware_summary: String,
    /// Total layers defined by the loaded model.
    pub total_layers: u32,
    /// Inclusive starting layer index hosted by this node.
    pub layer_start: u32,
    /// Exclusive ending layer index hosted by this node.
    pub layer_end: u32,
    /// Hidden dimension width for activation exchange.
    pub hidden_dim: u32,
    /// Vocabulary size for logits exchange.
    pub vocab_size: u32,
    /// Maximum context length configured on this node.
    pub max_n_ctx: u32,
}

/// Opens or re-initializes a stateful KV-cache session on a stage node.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct SessionOpenRequest {
    /// Caller-assigned session identifier.
    pub session_id: u64,
    /// Requested context capacity in tokens.
    pub n_ctx: u32,
    /// Inclusive start layer index expected for the session.
    pub layer_start: u32,
    /// Exclusive end layer index expected for the session.
    pub layer_end: u32,
}

/// Acknowledgement returned for [`SessionOpenRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct SessionOpenResponse {
    /// Echoed session identifier.
    pub session_id: u64,
    /// Status code (`0` = OK, non-zero = error).
    pub status: u32,
    /// Diagnostic message on failure.
    pub message: String,
}

/// Resets cached KV state for an active session.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct SessionResetRequest {
    /// Session identifier to reset.
    pub session_id: u64,
}

/// Acknowledgement returned for [`SessionResetRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct SessionResetResponse {
    /// Echoed session identifier.
    pub session_id: u64,
    /// Status code (`0` = OK, non-zero = error).
    pub status: u32,
    /// Diagnostic message on failure.
    pub message: String,
}

/// Executes one pipeline stage (`layer_start..layer_end`) for a prefill chunk or decode token.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct ForwardStageRequest {
    /// Active KV-cache session identifier.
    pub session_id: u64,
    /// Starting sequence position inside the KV cache.
    pub seq_pos: u32,
    /// Number of tokens processed in this invocation.
    pub seq_len: u32,
    /// `true` for prefill pass, `false` for autoregressive decode step.
    pub is_prefill: bool,
    /// Inclusive layer start index for this stage call.
    pub layer_start: u32,
    /// Exclusive layer end index for this stage call.
    pub layer_end: u32,
    /// Input token IDs (required when `layer_start == 0` or `synthetic` architecture).
    pub tokens: Vec<u32>,
    /// Input activation matrix `[seq_len * hidden_dim]` encoded as little-endian `f32` bytes.
    pub hidden_le_bytes: Vec<u8>,
}

/// Output produced by executing one pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct ForwardStageResponse {
    /// Echoed session identifier.
    pub session_id: u64,
    /// Status code (`0` = OK, non-zero = error).
    pub status: u32,
    /// Output discriminant (`STAGE_OUTPUT_HIDDEN`, `STAGE_OUTPUT_LOGITS`, `STAGE_OUTPUT_SAMPLED_TOKEN`).
    pub output_kind: u32,
    /// Greedy token ID when `output_kind == STAGE_OUTPUT_SAMPLED_TOKEN`.
    pub sampled_token: u32,
    /// Output floats (`hidden` or `logits`) encoded as little-endian `f32` bytes.
    pub payload_le_bytes: Vec<u8>,
    /// Measured stage compute latency in microseconds.
    pub compute_micros: u64,
    /// Diagnostic message on failure.
    pub message: String,
}

/// Executes an end-to-end generation loop on a remote full-model RPC node (`--remote-full`).
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct RemoteGenerateRequest {
    /// Active session identifier.
    pub session_id: u64,
    /// Tokenized prompt IDs.
    pub prompt_tokens: Vec<u32>,
    /// Maximum tokens to generate after prefill.
    pub max_tokens: u32,
    /// Requested context length.
    pub n_ctx: u32,
    /// Suppress early EOS stopping when `true`.
    pub ignore_eos: bool,
}

/// Completion payload returned for [`RemoteGenerateRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct RemoteGenerateResponse {
    /// Echoed session identifier.
    pub session_id: u64,
    /// Status code (`0` = OK, non-zero = error).
    pub status: u32,
    /// Generated token IDs.
    pub generated_tokens: Vec<u32>,
    /// Stop reason discriminant (`0` = none, `1` = EOS token, `2` = max tokens).
    pub stop_reason_kind: u32,
    /// Stop token ID when `stop_reason_kind == 1`.
    pub stop_token_id: u32,
    /// Measured prefill latency in microseconds.
    pub prefill_micros: u64,
    /// Measured decode latency in microseconds.
    pub decode_micros: u64,
    /// Diagnostic message on failure.
    pub message: String,
}

/// Liveness ping request.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct NodePingRequest {
    /// Caller nonce echoed in response.
    pub nonce: u64,
}

/// Liveness pong response.
#[derive(Debug, Clone, PartialEq, Eq, Default, ForyStruct)]
pub struct NodePongResponse {
    /// Echoed caller nonce.
    pub nonce: u64,
}

/// Typed RPC message envelope decoded from a framed stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcEnvelope {
    /// Handshake request.
    NodeHelloReq(NodeHelloRequest),
    /// Handshake response.
    NodeHelloResp(NodeHelloResponse),
    /// Session open request.
    SessionOpenReq(SessionOpenRequest),
    /// Session open response.
    SessionOpenResp(SessionOpenResponse),
    /// Session reset request.
    SessionResetReq(SessionResetRequest),
    /// Session reset response.
    SessionResetResp(SessionResetResponse),
    /// Forward stage request.
    ForwardStageReq(ForwardStageRequest),
    /// Forward stage response.
    ForwardStageResp(ForwardStageResponse),
    /// Remote full generation request.
    RemoteGenerateReq(RemoteGenerateRequest),
    /// Remote full generation response.
    RemoteGenerateResp(RemoteGenerateResponse),
    /// Ping request.
    NodePingReq(NodePingRequest),
    /// Pong response.
    NodePongResp(NodePongResponse),
}

impl RpcEnvelope {
    /// Returns the wire message tag (`301..=312`).
    #[must_use]
    pub const fn msg_type(&self) -> u16 {
        match self {
            Self::NodeHelloReq(_) => RPC_MSG_NODE_HELLO_REQ,
            Self::NodeHelloResp(_) => RPC_MSG_NODE_HELLO_RESP,
            Self::SessionOpenReq(_) => RPC_MSG_SESSION_OPEN_REQ,
            Self::SessionOpenResp(_) => RPC_MSG_SESSION_OPEN_RESP,
            Self::SessionResetReq(_) => RPC_MSG_SESSION_RESET_REQ,
            Self::SessionResetResp(_) => RPC_MSG_SESSION_RESET_RESP,
            Self::ForwardStageReq(_) => RPC_MSG_FORWARD_STAGE_REQ,
            Self::ForwardStageResp(_) => RPC_MSG_FORWARD_STAGE_RESP,
            Self::RemoteGenerateReq(_) => RPC_MSG_REMOTE_GENERATE_REQ,
            Self::RemoteGenerateResp(_) => RPC_MSG_REMOTE_GENERATE_RESP,
            Self::NodePingReq(_) => RPC_MSG_NODE_PING_REQ,
            Self::NodePongResp(_) => RPC_MSG_NODE_PONG_RESP,
        }
    }
}

/// Returns the shared Apache Fory codec registered with deterministic type IDs `301..=312`.
///
/// # Panics
/// Panics only if internal static Fory type registration fails (programming invariant).
#[must_use]
pub fn global_rpc_fory() -> &'static Fory {
    static FORY: OnceLock<Fory> = OnceLock::new();
    FORY.get_or_init(|| {
        let mut fory = Fory::builder().compatible(true).build();
        fory.register::<NodeHelloRequest>(u32::from(RPC_MSG_NODE_HELLO_REQ))
            .expect("register NodeHelloRequest");
        fory.register::<NodeHelloResponse>(u32::from(RPC_MSG_NODE_HELLO_RESP))
            .expect("register NodeHelloResponse");
        fory.register::<SessionOpenRequest>(u32::from(RPC_MSG_SESSION_OPEN_REQ))
            .expect("register SessionOpenRequest");
        fory.register::<SessionOpenResponse>(u32::from(RPC_MSG_SESSION_OPEN_RESP))
            .expect("register SessionOpenResponse");
        fory.register::<SessionResetRequest>(u32::from(RPC_MSG_SESSION_RESET_REQ))
            .expect("register SessionResetRequest");
        fory.register::<SessionResetResponse>(u32::from(RPC_MSG_SESSION_RESET_RESP))
            .expect("register SessionResetResponse");
        fory.register::<ForwardStageRequest>(u32::from(RPC_MSG_FORWARD_STAGE_REQ))
            .expect("register ForwardStageRequest");
        fory.register::<ForwardStageResponse>(u32::from(RPC_MSG_FORWARD_STAGE_RESP))
            .expect("register ForwardStageResponse");
        fory.register::<RemoteGenerateRequest>(u32::from(RPC_MSG_REMOTE_GENERATE_REQ))
            .expect("register RemoteGenerateRequest");
        fory.register::<RemoteGenerateResponse>(u32::from(RPC_MSG_REMOTE_GENERATE_RESP))
            .expect("register RemoteGenerateResponse");
        fory.register::<NodePingRequest>(u32::from(RPC_MSG_NODE_PING_REQ))
            .expect("register NodePingRequest");
        fory.register::<NodePongResponse>(u32::from(RPC_MSG_NODE_PONG_RESP))
            .expect("register NodePongResponse");
        fory
    })
}

/// Encodes an `f32` slice into little-endian IEEE-754 bytes for cross-ISA transport.
#[must_use]
pub fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        let byte_len = values.len().saturating_mul(size_of::<f32>());
        let mut out = vec![0_u8; byte_len];
        // SAFETY: `f32` is plain-old-data with no padding bytes; little-endian layout matches wire order.
        let src = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        out.copy_from_slice(src);
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Decodes little-endian IEEE-754 bytes into an `f32` vector, failing closed on unaligned lengths.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if `bytes.len()` is not divisible by 4.
pub fn bytes_le_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, K3Error> {
    if !bytes.len().is_multiple_of(4) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!(
                "f32 payload byte length {} is not a multiple of 4",
                bytes.len()
            ),
        });
    }
    let count = bytes.len() / 4;
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0_f32; count];
        // SAFETY: `out` is aligned and writable for `bytes.len()` bytes; `copy_from_slice` allows unaligned `bytes`.
        let dst =
            unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes.len()) };
        dst.copy_from_slice(bytes);
        Ok(out)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

fn serialize_envelope(msg: &RpcEnvelope) -> Result<Vec<u8>, io::Error> {
    let fory = global_rpc_fory();
    let res = match msg {
        RpcEnvelope::NodeHelloReq(m) => fory.serialize(m),
        RpcEnvelope::NodeHelloResp(m) => fory.serialize(m),
        RpcEnvelope::SessionOpenReq(m) => fory.serialize(m),
        RpcEnvelope::SessionOpenResp(m) => fory.serialize(m),
        RpcEnvelope::SessionResetReq(m) => fory.serialize(m),
        RpcEnvelope::SessionResetResp(m) => fory.serialize(m),
        RpcEnvelope::ForwardStageReq(m) => fory.serialize(m),
        RpcEnvelope::ForwardStageResp(m) => fory.serialize(m),
        RpcEnvelope::RemoteGenerateReq(m) => fory.serialize(m),
        RpcEnvelope::RemoteGenerateResp(m) => fory.serialize(m),
        RpcEnvelope::NodePingReq(m) => fory.serialize(m),
        RpcEnvelope::NodePongResp(m) => fory.serialize(m),
    };
    res.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("fory serialize: {e}")))
}

fn deserialize_envelope(msg_type: u16, payload: &[u8]) -> Result<RpcEnvelope, io::Error> {
    let fory = global_rpc_fory();
    let map_err = |e: fory::Error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("fory deserialize msg {msg_type}: {e}"),
        )
    };
    match msg_type {
        RPC_MSG_NODE_HELLO_REQ => Ok(RpcEnvelope::NodeHelloReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_NODE_HELLO_RESP => Ok(RpcEnvelope::NodeHelloResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_SESSION_OPEN_REQ => Ok(RpcEnvelope::SessionOpenReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_SESSION_OPEN_RESP => Ok(RpcEnvelope::SessionOpenResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_SESSION_RESET_REQ => Ok(RpcEnvelope::SessionResetReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_SESSION_RESET_RESP => Ok(RpcEnvelope::SessionResetResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_FORWARD_STAGE_REQ => Ok(RpcEnvelope::ForwardStageReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_FORWARD_STAGE_RESP => Ok(RpcEnvelope::ForwardStageResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_REMOTE_GENERATE_REQ => Ok(RpcEnvelope::RemoteGenerateReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_REMOTE_GENERATE_RESP => Ok(RpcEnvelope::RemoteGenerateResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_NODE_PING_REQ => Ok(RpcEnvelope::NodePingReq(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        RPC_MSG_NODE_PONG_RESP => Ok(RpcEnvelope::NodePongResp(
            fory.deserialize(payload).map_err(map_err)?,
        )),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown RPC message type {other}"),
        )),
    }
}

/// Writes one framed Apache Fory message using a 12-byte big-endian header.
///
/// # Errors
/// Returns [`io::Error`] if serialization fails, payload exceeds [`MAX_RPC_FRAME_BYTES`], or
/// the underlying stream errors.
pub async fn write_rpc_frame<W>(writer: &mut W, msg: &RpcEnvelope) -> Result<(), io::Error>
where
    W: AsyncWrite + Unpin,
{
    let payload = serialize_envelope(msg)?;
    if payload.len() > MAX_RPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "RPC payload size {} exceeds limit {MAX_RPC_FRAME_BYTES}",
                payload.len()
            ),
        ));
    }
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RPC payload overflows u32"))?;
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    header[0..4].copy_from_slice(&FRAME_MAGIC.to_be_bytes());
    header[4..6].copy_from_slice(&msg.msg_type().to_be_bytes());
    header[6..8].copy_from_slice(&0_u16.to_be_bytes());
    header[8..12].copy_from_slice(&payload_len.to_be_bytes());
    writer.write_all(&header).await?;
    writer.write_all(&payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads one framed Apache Fory message, failing closed on bad magic or oversized length.
///
/// Returns `Ok(None)` on clean EOF before the frame header begins.
///
/// # Errors
/// Returns [`io::Error`] on malformed header, truncated frame, oversized payload, or Fory decode error.
pub async fn read_rpc_frame<R>(reader: &mut R) -> Result<Option<RpcEnvelope>, io::Error>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    let mut read_pos = 0_usize;
    while read_pos < FRAME_HEADER_BYTES {
        let n = reader.read(&mut header[read_pos..]).await?;
        if n == 0 {
            if read_pos == 0 {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated RPC frame header",
            ));
        }
        read_pos += n;
    }

    let magic = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    if magic != FRAME_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid RPC frame magic 0x{magic:08X} (expected 0x{FRAME_MAGIC:08X})"),
        ));
    }
    let msg_type = u16::from_be_bytes([header[4], header[5]]);
    let payload_len = usize::try_from(u32::from_be_bytes([
        header[8], header[9], header[10], header[11],
    ]))
    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "payload_len overflows usize"))?;
    if payload_len > MAX_RPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RPC payload_len {payload_len} exceeds max {MAX_RPC_FRAME_BYTES}"),
        ));
    }

    let mut payload = vec![0_u8; payload_len];
    reader.read_exact(&mut payload).await?;
    deserialize_envelope(msg_type, &payload).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_rpc_frame_roundtrip_and_bounds_check() {
        let msg = RpcEnvelope::ForwardStageReq(ForwardStageRequest {
            session_id: 7,
            seq_pos: 3,
            seq_len: 2,
            is_prefill: true,
            layer_start: 2,
            layer_end: 4,
            tokens: vec![1, 2],
            hidden_le_bytes: f32_slice_to_le_bytes(&[1.5, -2.25, 0.0, 42.0]),
        });
        let mut buf = Vec::new();
        write_rpc_frame(&mut buf, &msg).await.expect("write frame");
        let mut cursor = io::Cursor::new(buf);
        let decoded = read_rpc_frame(&mut cursor)
            .await
            .expect("read frame")
            .expect("non-eof");
        assert_eq!(decoded, msg);

        // Oversized header must fail closed before allocation.
        let mut bad = [0_u8; FRAME_HEADER_BYTES];
        bad[0..4].copy_from_slice(&FRAME_MAGIC.to_be_bytes());
        bad[4..6].copy_from_slice(&RPC_MSG_NODE_PING_REQ.to_be_bytes());
        let huge = u32::try_from(MAX_RPC_FRAME_BYTES + 1).expect("fits u32");
        bad[8..12].copy_from_slice(&huge.to_be_bytes());
        let mut bad_cursor = io::Cursor::new(bad);
        assert!(read_rpc_frame(&mut bad_cursor).await.is_err());
    }
}

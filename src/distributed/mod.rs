//! Heterogeneous distributed inference over Apache Fory binary RPC and `rustls` mutual TLS.
//!
//! Supports both pipeline-parallel layer sharding (`0..K` local + `K..N` remote) and full-worker
//! remote RPC dispatch (`--remote-full`) across heterogeneous `aarch64` (Apple M5 family) and
//! `riscv64` (`SpacemiT` K3) compute nodes.

pub mod coordinator;
pub mod pipeline;
pub mod protocol;
pub mod server;
pub mod tls;

pub use coordinator::{DistributedConfig, DistributedCoordinator, run_distributed};
pub use pipeline::{LayerRange, PipelineStageExecutor, StageOutput};
pub use protocol::{
    FRAME_MAGIC, ForwardStageRequest, ForwardStageResponse, MAX_RPC_FRAME_BYTES, NodeHelloRequest,
    NodeHelloResponse, NodePingRequest, NodePongResponse, PROTOCOL_VERSION,
    RPC_MSG_FORWARD_STAGE_REQ, RPC_MSG_FORWARD_STAGE_RESP, RPC_MSG_NODE_HELLO_REQ,
    RPC_MSG_NODE_HELLO_RESP, RPC_MSG_NODE_PING_REQ, RPC_MSG_NODE_PONG_RESP,
    RPC_MSG_REMOTE_GENERATE_REQ, RPC_MSG_REMOTE_GENERATE_RESP, RPC_MSG_SESSION_OPEN_REQ,
    RPC_MSG_SESSION_OPEN_RESP, RPC_MSG_SESSION_RESET_REQ, RPC_MSG_SESSION_RESET_RESP,
    RemoteGenerateRequest, RemoteGenerateResponse, RpcEnvelope, SessionOpenRequest,
    SessionOpenResponse, SessionResetRequest, SessionResetResponse, bytes_le_to_f32_vec,
    f32_slice_to_le_bytes, global_rpc_fory, read_rpc_frame, write_rpc_frame,
};
pub use server::{RpcServerConfig, run_rpc_server};
pub use tls::{
    TlsClientSettings, TlsServerSettings, build_mtls_client_config, build_mtls_server_config,
    is_loopback_host_port, validate_loopback_insecure,
};

//! Mutual TLS (`rustls 0.23` + `tokio-rustls 0.26`) configuration and loopback safety checks.

use std::fs::File;
use std::io::BufReader;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jero_core::K3Error;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::server::WebPkiClientVerifier;
use rustls::{ClientConfig, RootCertStore, ServerConfig};

/// PEM certificate paths required for mTLS server authentication and client verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsServerSettings {
    /// CA certificate bundle used to verify connecting client certificates.
    pub ca_path: PathBuf,
    /// Server certificate chain PEM path.
    pub cert_path: PathBuf,
    /// Server private key PEM path.
    pub key_path: PathBuf,
}

/// PEM certificate paths and optional SNI override required for mTLS client connections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsClientSettings {
    /// CA certificate bundle used to verify server certificates.
    pub ca_path: PathBuf,
    /// Client certificate chain PEM path.
    pub cert_path: PathBuf,
    /// Client private key PEM path.
    pub key_path: PathBuf,
    /// Explicit TLS server name / SAN override (defaults to peer host).
    pub server_name: Option<String>,
}

#[allow(deprecated)]
fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn load_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, K3Error> {
    let file = File::open(path).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "distributed_tls".to_owned(),
        reason: format!("failed to open TLS certificate '{}': {e}", path.display()),
    })?;
    let mut reader = BufReader::new(file);
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!(
                "failed to parse PEM certificates from '{}': {e}",
                path.display()
            ),
        })?;
    if certs.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("no PEM certificates found in '{}'", path.display()),
        });
    }
    Ok(certs)
}

fn load_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, K3Error> {
    let file = File::open(path).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "distributed_tls".to_owned(),
        reason: format!("failed to open TLS private key '{}': {e}", path.display()),
    })?;
    let mut reader = BufReader::new(file);
    rustls_pemfile::private_key(&mut reader)
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!(
                "failed to parse PEM private key from '{}': {e}",
                path.display()
            ),
        })?
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("no PEM private key found in '{}'", path.display()),
        })
}

fn build_root_store(ca_path: &Path) -> Result<Arc<RootCertStore>, K3Error> {
    let mut store = RootCertStore::empty();
    for cert in load_certs(ca_path)? {
        store.add(cert).map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("invalid CA certificate in '{}': {e}", ca_path.display()),
        })?;
    }
    Ok(Arc::new(store))
}

/// Builds a mutual-TLS [`ServerConfig`] enforcing mandatory CA-signed client authentication.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if any PEM file is missing, invalid, or rejected by `rustls`.
pub fn build_mtls_server_config(
    settings: &TlsServerSettings,
) -> Result<Arc<ServerConfig>, K3Error> {
    let provider = ring_provider();
    let roots = build_root_store(&settings.ca_path)?;
    let client_verifier = WebPkiClientVerifier::builder_with_provider(roots, Arc::clone(&provider))
        .build()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("failed to construct mTLS client verifier: {e}"),
        })?;
    let certs = load_certs(&settings.cert_path)?;
    let key = load_private_key(&settings.key_path)?;
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("failed to configure TLS protocol versions: {e}"),
        })?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(certs, key)
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("invalid TLS server certificate/key pair: {e}"),
        })?;
    Ok(Arc::new(config))
}

/// Builds a mutual-TLS [`ClientConfig`] presenting the configured client certificate chain.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if any PEM file is missing, invalid, or rejected by `rustls`.
pub fn build_mtls_client_config(
    settings: &TlsClientSettings,
) -> Result<Arc<ClientConfig>, K3Error> {
    let provider = ring_provider();
    let roots = build_root_store(&settings.ca_path)?;
    let certs = load_certs(&settings.cert_path)?;
    let key = load_private_key(&settings.key_path)?;
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("failed to configure TLS protocol versions: {e}"),
        })?
        .with_root_certificates(roots)
        .with_client_auth_cert(certs, key)
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_tls".to_owned(),
            reason: format!("invalid TLS client certificate/key pair: {e}"),
        })?;
    Ok(Arc::new(config))
}

/// Parses a TLS [`ServerName`] from an explicit override or peer `host:port` string.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if the hostname/IP is not a valid TLS server name.
pub fn parse_server_name(host: &str) -> Result<ServerName<'static>, K3Error> {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Ok(ServerName::from(ip));
    }
    ServerName::try_from(trimmed.to_owned()).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "distributed_tls".to_owned(),
        reason: format!("invalid TLS server name '{host}': {e}"),
    })
}

/// Splits a `host:port` endpoint string (supporting bracketed IPv6 `[::1]:9000`).
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if the endpoint lacks a valid host or `u16` port.
pub fn split_host_port(addr: &str) -> Result<(String, u16), K3Error> {
    let trimmed = addr.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return Ok((sock.ip().to_string(), sock.port()));
    }
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some((host, port_str)) = rest.split_once("]:")
    {
        let port = port_str
            .parse::<u16>()
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "distributed_rpc".to_owned(),
                reason: format!("invalid port in '{addr}': {e}"),
            })?;
        return Ok((host.to_owned(), port));
    }
    let (host, port_str) = trimmed
        .rsplit_once(':')
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("expected host:port endpoint, got '{addr}'"),
        })?;
    if host.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("missing host in endpoint '{addr}'"),
        });
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|e| K3Error::CapabilityMismatch {
            architecture: "distributed_rpc".to_owned(),
            reason: format!("invalid port in '{addr}': {e}"),
        })?;
    Ok((host.to_owned(), port))
}

/// Returns `true` strictly when `addr` targets a loopback IP literal (`127.0.0.0/8`, `::1`)
/// or `"localhost"` resolving exclusively to loopback addresses.
#[must_use]
pub fn is_loopback_host_port(addr: &str) -> bool {
    let Ok((host, port)) = split_host_port(addr) else {
        return false;
    };
    if let Ok(ip) = host.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    if !host.eq_ignore_ascii_case("localhost") {
        return false;
    }
    let Ok(resolved) = (host.as_str(), port).to_socket_addrs() else {
        return false;
    };
    let addrs: Vec<SocketAddr> = resolved.collect();
    !addrs.is_empty() && addrs.iter().all(|a| a.ip().is_loopback())
}

/// Fails closed when `--insecure-loopback` is requested against any non-loopback endpoint.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if `addr` is not strictly loopback.
pub fn validate_loopback_insecure(addr: &str, role: &str) -> Result<(), K3Error> {
    if is_loopback_host_port(addr) {
        return Ok(());
    }
    Err(K3Error::CapabilityMismatch {
        architecture: "distributed_tls".to_owned(),
        reason: format!(
            "--insecure-loopback is forbidden for non-loopback {role} address '{addr}'; supply --tls-ca, --tls-cert, and --tls-key"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loopback_validation_rejects_non_loopback() {
        assert!(is_loopback_host_port("127.0.0.1:9000"));
        assert!(is_loopback_host_port("127.0.0.1:0"));
        assert!(is_loopback_host_port("[::1]:9000"));
        assert!(!is_loopback_host_port("0.0.0.0:9000"));
        assert!(!is_loopback_host_port("[::]:9000"));
        assert!(!is_loopback_host_port("192.0.2.10:9000"));
        assert!(!is_loopback_host_port("worker.example.invalid:9000"));
        assert!(validate_loopback_insecure("192.0.2.10:9000", "peer").is_err());
        assert!(validate_loopback_insecure("0.0.0.0:9000", "bind").is_err());
    }
}

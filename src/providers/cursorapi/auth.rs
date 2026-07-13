//! Auth for the OpenAI-compatible Cursor local API.
//!
//! API for Cursor expects `Authorization: Bearer cursor-local` by default.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::paths;

const DEFAULT_TOKEN: &str = "cursor-local";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct StoredCursorApiAuth {
    pub access: String,
}

pub fn load_cursorapi_token() -> String {
    if let Some(token) = env_cursorapi_token() {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(Some(auth)) = load_auth_file()
        && !auth.access.trim().is_empty()
    {
        return auth.access;
    }
    DEFAULT_TOKEN.to_string()
}

pub fn env_cursorapi_token() -> Option<String> {
    std::env::var("CCP_CURSORAPI_AUTH_TOKEN")
        .ok()
        .or_else(|| std::env::var("CURSORAPI_AUTH_TOKEN").ok())
}

pub fn auth_file_path() -> PathBuf {
    paths::provider_auth_file("cursorapi")
}

pub fn load_auth_file() -> anyhow::Result<Option<StoredCursorApiAuth>> {
    let path = auth_file_path();
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)?;
    Ok(Some(serde_json::from_str(&raw)?))
}

pub fn save_auth_file(auth: &StoredCursorApiAuth) -> anyhow::Result<()> {
    if auth.access.trim().is_empty() {
        anyhow::bail!("cursorapi auth token is required");
    }
    let path = auth_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::File::create(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    file.write_all(serde_json::to_string_pretty(auth)?.as_bytes())?;
    file.write_all(b"\n")?;
    Ok(())
}

pub fn clear_auth_file() -> anyhow::Result<()> {
    let path = auth_file_path();
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

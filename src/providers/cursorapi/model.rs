//! Model ids for the OpenAI-compatible Cursor local API (API for Cursor).

use crate::registry::CURSORAPI_MODELS;

pub const DEFAULT_PREFIX: &str = "cursorapi:";

/// Resolve Claude Code model id → upstream OpenAI model slug.
pub fn resolve_upstream_model(requested: &str) -> Result<String, String> {
    let stripped = strip_prefix(requested);
    if !is_allowed_upstream(&stripped) {
        return Err(format!(
            "model \"{requested}\" is not in the cursorapi catalog"
        ));
    }
    Ok(stripped)
}

pub fn strip_prefix(model: &str) -> String {
    model
        .strip_prefix(DEFAULT_PREFIX)
        .unwrap_or(model)
        .to_string()
}

pub fn catalog_models() -> Vec<String> {
    let mut out: Vec<String> = CURSORAPI_MODELS.iter().map(|m| (*m).to_string()).collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn is_allowed_upstream(upstream: &str) -> bool {
    CURSORAPI_MODELS.iter().any(|entry| {
        let catalog = strip_prefix(entry);
        catalog == upstream || *entry == upstream
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_prefix() {
        assert_eq!(
            resolve_upstream_model("cursorapi:composer-2.5").unwrap(),
            "composer-2.5"
        );
    }

    #[test]
    fn accepts_bare_composer() {
        assert_eq!(
            resolve_upstream_model("composer-2.5").unwrap(),
            "composer-2.5"
        );
    }

    #[test]
    fn rejects_unknown() {
        assert!(resolve_upstream_model("cursorapi:nope").is_err());
    }
}

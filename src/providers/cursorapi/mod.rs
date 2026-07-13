//! OpenAI-compatible Cursor upstream (API for Cursor defaults).
//!
//! Speaks `/v1/chat/completions` against a local OpenAI-compatible gateway
//! instead of Cursor's proprietary Connect protocol. Defaults target
//! `http://127.0.0.1:8789/v1` with bearer `cursor-local`.

pub mod auth;
pub mod client;
pub mod model;
pub mod request;

use std::sync::Arc;

use async_trait::async_trait;
use axum::{
    Json,
    body::Body,
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::anthropic::{
    error::json_error,
    schema::{CountTokensResponse, MessagesRequest},
};
use crate::provider::{CliHandlers, Provider, RequestContext};
use crate::providers::kimi::translate::accumulate::accumulate_response;
use crate::providers::kimi::translate::stream::translate_stream_bytes;

use self::auth::{clear_auth_file, load_cursorapi_token, save_auth_file, StoredCursorApiAuth};
use self::client::{CursorApiClient, CursorApiError};
use self::model::{catalog_models, resolve_upstream_model};
use self::request::translate_request;

pub struct CursorApiProvider {
    client: Arc<CursorApiClient>,
}

impl CursorApiProvider {
    pub fn new() -> Self {
        Self {
            client: Arc::new(
                CursorApiClient::new(crate::config::cursorapi_base_url())
                    .expect("cursorapi transport is unavailable"),
            ),
        }
    }
}

impl Default for CursorApiProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Provider for CursorApiProvider {
    fn name(&self) -> &'static str {
        "cursorapi"
    }

    fn supported_models(&self) -> Vec<String> {
        catalog_models()
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &CURSORAPI_CLI
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let requested = body
            .model
            .clone()
            .unwrap_or_else(|| "cursorapi:composer-2.5".into());
        let upstream_model = match resolve_upstream_model(&requested) {
            Ok(model) => model,
            Err(error) => {
                return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", error);
            }
        };

        let translated = match translate_request(&body, &upstream_model) {
            Ok(value) => value,
            Err(error) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    error.to_string(),
                );
            }
        };

        if let Some(monitor) = &ctx.monitor {
            monitor.model_resolved(&ctx.req_id, &upstream_model);
            monitor.upstream_started(&ctx.req_id);
        }

        let upstream_bytes = match self.client.post_chat(&translated, ctx.traffic.clone()).await {
            Ok(bytes) => bytes,
            Err(error) => return map_error(error),
        };

        let message_id = format!("msg_{}", uuid::Uuid::new_v4().simple());

        if body.stream {
            match translate_stream_bytes(&upstream_bytes, &message_id, &requested) {
                Ok(sse) => {
                    if let Some(monitor) = ctx.monitor.as_ref() {
                        let (input_tokens, output_tokens) =
                            crate::monitor::usage_from_anthropic_sse(&sse);
                        monitor.stream_progress(
                            &ctx.req_id,
                            sse.len() as u64,
                            sse.windows(2).filter(|w| *w == *b"\n\n").count() as u64,
                            input_tokens,
                            output_tokens,
                        );
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(http::header::CONTENT_TYPE, "text/event-stream")
                        .header(http::header::CACHE_CONTROL, "no-cache")
                        .header(http::header::CONNECTION, "keep-alive")
                        .body(Body::from(sse))
                        .expect("valid SSE response")
                }
                Err(error) => json_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    format!("cursorapi stream translate failed: {error}"),
                ),
            }
        } else {
            match accumulate_response(&upstream_bytes, &message_id, &requested) {
                Ok(value) => {
                    if let Some(traffic) = ctx.traffic.as_ref() {
                        traffic.write_json("051-downstream-response", &value);
                    }
                    if let Some(monitor) = ctx.monitor.as_ref() {
                        monitor.usage_updated(
                            &ctx.req_id,
                            value
                                .pointer("/usage/input_tokens")
                                .and_then(|v| v.as_u64()),
                            value
                                .pointer("/usage/output_tokens")
                                .and_then(|v| v.as_u64()),
                        );
                    }
                    (StatusCode::OK, Json(value)).into_response()
                }
                Err(error) => json_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    format!("cursorapi response translate failed: {error}"),
                ),
            }
        }
    }

    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let requested = body
            .model
            .clone()
            .unwrap_or_else(|| "cursorapi:composer-2.5".into());
        if let Err(error) = resolve_upstream_model(&requested) {
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", error);
        }
        // Reuse kimi's heuristic counter via a minimal estimate.
        let tokens = crate::providers::merge::count_tokens::count_tokens(&body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.usage_updated(&ctx.req_id, Some(tokens), None);
        }
        (
            StatusCode::OK,
            Json(CountTokensResponse {
                input_tokens: tokens,
            }),
        )
            .into_response()
    }
}

fn map_error(error: CursorApiError) -> Response {
    let status = error.status;
    match status.as_u16() {
        401 | 403 => json_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            error.message,
        ),
        429 => {
            let mut response = json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                error.message,
            );
            if let Some(retry_after) = error.retry_after.as_deref()
                && let Ok(value) = retry_after.parse::<http::HeaderValue>()
            {
                response.headers_mut().insert("retry-after", value);
            }
            response
        }
        400 => json_error(StatusCode::BAD_REQUEST, "invalid_request_error", error.message),
        _ if status.is_server_error() || status == StatusCode::BAD_GATEWAY => {
            json_error(StatusCode::BAD_GATEWAY, "api_error", error.message)
        }
        _ => json_error(status, "api_error", error.message),
    }
}

#[derive(Clone, Copy)]
struct CursorApiCli;

impl CliHandlers for CursorApiCli {
    fn login(&self) -> anyhow::Result<()> {
        eprintln!(
            "API for Cursor uses a local bearer token (default: cursor-local).\n\
             Override with CCP_CURSORAPI_AUTH_TOKEN, or write:\n\
               {{\"access\":\"cursor-local\"}} → {}",
            auth::auth_file_path().display()
        );
        anyhow::bail!("use CCP_CURSORAPI_AUTH_TOKEN / default cursor-local instead of login");
    }

    fn device(&self) -> anyhow::Result<()> {
        self.login()
    }

    fn status(&self) -> anyhow::Result<()> {
        let token = load_cursorapi_token();
        let source = if auth::env_cursorapi_token().is_some() {
            "environment"
        } else if auth::load_auth_file()?.is_some() {
            "auth file"
        } else {
            "default (cursor-local)"
        };
        println!("Authenticated via {source} (token length {})", token.len());
        Ok(())
    }

    fn logout(&self) -> anyhow::Result<()> {
        clear_auth_file()?;
        Ok(())
    }
}

const CURSORAPI_CLI: CursorApiCli = CursorApiCli;

#[allow(dead_code)]
pub fn write_test_auth(access: &str) -> anyhow::Result<()> {
    save_auth_file(&StoredCursorApiAuth {
        access: access.to_string(),
    })
}

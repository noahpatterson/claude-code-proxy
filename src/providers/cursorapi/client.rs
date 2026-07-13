//! HTTP client for OpenAI-compatible chat.completions (API for Cursor).

use std::sync::Arc;
use std::time::Duration;

use http::StatusCode;

use crate::traffic::TrafficCapture;

use super::auth::load_cursorapi_token;
use super::request::ChatCompletionsRequest;

const MAX_BUFFERED_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

pub struct CursorApiClient {
    client: Arc<reqwest::Client>,
    chat_url: String,
}

pub struct CursorApiError {
    pub status: StatusCode,
    pub retry_after: Option<String>,
    pub message: String,
}

impl CursorApiClient {
    pub fn new(base_url: String) -> anyhow::Result<Self> {
        let client = Arc::new(
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(120))
                .build()?,
        );
        Ok(Self {
            client,
            chat_url: chat_completions_url(&base_url),
        })
    }

    pub async fn post_chat(
        &self,
        body: &ChatCompletionsRequest,
        traffic: Option<Arc<TrafficCapture>>,
    ) -> Result<Vec<u8>, CursorApiError> {
        let token = load_cursorapi_token();

        if let Some(capture) = traffic.as_ref() {
            let body_value = serde_json::to_value(body).unwrap_or(serde_json::Value::Null);
            capture.write_json("020-upstream-request", &body_value);
            capture.write_json(
                "021-upstream-request-metadata",
                &serde_json::json!({
                    "method": "POST",
                    "url": self.chat_url,
                    "provider": "cursorapi",
                    "transport": "http",
                    "headers": {
                        "accept": "text/event-stream",
                        "content-type": "application/json",
                        "authorization": "[redacted]",
                    },
                }),
            );
        }

        let response = self
            .client
            .post(&self.chat_url)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .header("authorization", format!("Bearer {token}"))
            .json(body)
            .send()
            .await
            .map_err(|_| CursorApiError {
                status: StatusCode::BAD_GATEWAY,
                retry_after: None,
                message: "cursorapi upstream request failed".into(),
            })?;

        let status = response.status();
        if let Some(capture) = traffic.as_ref() {
            capture.write_json(
                "030-upstream-response-headers",
                &serde_json::json!({"status": status.as_u16()}),
            );
        }

        if !status.is_success() {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let body_bytes = response.bytes().await.unwrap_or_default();
            let message = extract_error_message(&body_bytes)
                .unwrap_or_else(|| format!("upstream returned HTTP {status}"));
            if let Some(capture) = traffic.as_ref() {
                let detail = serde_json::from_slice::<serde_json::Value>(&body_bytes)
                    .unwrap_or_else(|_| serde_json::json!({"body_bytes": body_bytes.len()}));
                capture.write_json(
                    "031-upstream-error-body",
                    &serde_json::json!({"status": status.as_u16(), "body": detail}),
                );
            }
            return Err(CursorApiError {
                status,
                retry_after,
                message,
            });
        }

        let mut bytes = Vec::new();
        let mut stream = response.bytes_stream();
        use futures_util::StreamExt;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| CursorApiError {
                status: StatusCode::BAD_GATEWAY,
                retry_after: None,
                message: "cursorapi upstream stream failed".into(),
            })?;
            if bytes.len().saturating_add(chunk.len()) > MAX_BUFFERED_RESPONSE_BYTES {
                return Err(CursorApiError {
                    status: StatusCode::BAD_GATEWAY,
                    retry_after: None,
                    message: "cursorapi upstream response exceeds the size limit".into(),
                });
            }
            bytes.extend_from_slice(&chunk);
        }

        if let Some(capture) = traffic.as_ref() {
            capture.write_bytes("032-upstream-response-body.sse", &bytes);
        }

        Ok(bytes)
    }
}

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

fn extract_error_message(body: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    value
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            value
                .get("message")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_from_v1_base() {
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8789/v1"),
            "http://127.0.0.1:8789/v1/chat/completions"
        );
    }

    #[test]
    fn url_idempotent() {
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8789/v1/chat/completions"),
            "http://127.0.0.1:8789/v1/chat/completions"
        );
    }
}

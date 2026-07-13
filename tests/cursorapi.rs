//! HTTP-level tests for the OpenAI-compatible cursorapi provider.

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use claude_code_proxy::{registry::Registry, server::app};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex, OnceLock};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tower::util::ServiceExt;

static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    let m = ENV_LOCK.get_or_init(|| Mutex::new(()));
    match m.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct EnvGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let previous = std::env::var_os(key);
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn openai_sse_ok() -> Vec<u8> {
    concat!(
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cursorapi ok\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n",
        "data: [DONE]\n\n"
    )
    .as_bytes()
    .to_vec()
}

async fn spawn_chat_upstream(
    captured: Arc<Mutex<Option<(String, Option<String>, Value)>>>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let addr_str = format!("http://{addr}/v1");

    let app = axum::Router::new().fallback({
        let captured = captured.clone();
        move |req: Request<Body>| {
            let captured = captured.clone();
            async move {
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let path = req.uri().path().to_string();
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let json: Value = serde_json::from_slice(&bytes).unwrap_or_default();
                let _ = captured.lock().map(|mut g| *g = Some((path, auth, json)));
                http::Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(openai_sse_ok()))
                    .unwrap()
            }
        }
    });

    tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });

    addr_str
}

async fn call_messages(model: &str) -> axum::response::Response {
    app(Arc::new(Registry::with_default_alias()))
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-claude-code-session-id", "cursorapi-smoke")
                .body(Body::from(
                    json!({
                        "model": model,
                        "max_tokens": 64,
                        "stream": false,
                        "messages": [{"role":"user","content":"hello"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn composer_routes_through_cursorapi_openai_upstream() {
    let _guard = env_lock();
    let config = TempDir::new().unwrap();
    let captured = Arc::new(Mutex::new(None));
    let upstream = spawn_chat_upstream(captured.clone()).await;

    let _config_env = EnvGuard::set("CCP_CONFIG_DIR", config.path());
    let _base_url_env = EnvGuard::set("CCP_CURSORAPI_BASE_URL", &upstream);
    let _token_env = EnvGuard::set("CCP_CURSORAPI_AUTH_TOKEN", "cursor-local");

    let response = call_messages("composer-2.5").await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(value["content"][0]["text"], "cursorapi ok");

    let (path, auth, sent) = captured.lock().unwrap().clone().unwrap();
    assert_eq!(path, "/v1/chat/completions");
    assert_eq!(auth.as_deref(), Some("Bearer cursor-local"));
    assert_eq!(sent["model"], "composer-2.5");
    assert_eq!(sent["stream"], true);
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn prefixed_cursorapi_model_works() {
    let _guard = env_lock();
    let config = TempDir::new().unwrap();
    let captured = Arc::new(Mutex::new(None));
    let upstream = spawn_chat_upstream(captured.clone()).await;

    let _config_env = EnvGuard::set("CCP_CONFIG_DIR", config.path());
    let _base_url_env = EnvGuard::set("CCP_CURSORAPI_BASE_URL", &upstream);
    let _token_env = EnvGuard::set("CCP_CURSORAPI_AUTH_TOKEN", "cursor-local");

    let response = call_messages("cursorapi:grok-4.5").await;
    assert_eq!(response.status(), StatusCode::OK);
    let (_, _, sent) = captured.lock().unwrap().clone().unwrap();
    assert_eq!(sent["model"], "grok-4.5");
}

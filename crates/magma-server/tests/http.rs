//! The HTTP API end to end, against a fake backend (no model file or GPU needed).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use magma::backend::Backend;
use magma::template::ChatTemplate;
use magma::tokenizer::{TokenId, Tokenizer, Vocab};
use magma_server::engine::Engine;
use magma_server::{AppState, router};
use serde_json::{Value, json};
use tower::ServiceExt;

const N_VOCAB: usize = 30;
const N_CTX: usize = 64;

/// Always predicts `(last token + 1) % N_VOCAB`.
struct Counting {
    n_past: usize,
}

impl Backend for Counting {
    fn eval(&mut self, tokens: &[TokenId]) -> magma::Result<Vec<f32>> {
        if tokens.is_empty() || self.n_past + tokens.len() > N_CTX {
            return Err(magma::Error::InvalidInput("bad eval".into()));
        }
        self.n_past += tokens.len();
        let mut logits = vec![0.0; N_VOCAB];
        logits[(*tokens.last().unwrap() as usize + 1) % N_VOCAB] = 1.0;
        Ok(logits)
    }
    fn n_past(&self) -> usize {
        self.n_past
    }
    fn n_ctx(&self) -> usize {
        N_CTX
    }
    fn truncate(&mut self, n: usize) {
        self.n_past = self.n_past.min(n);
    }
    fn max_batch(&self) -> usize {
        8
    }
    fn name(&self) -> &'static str {
        "counting"
    }
}

/// 0..=25: a..z, 26 `<|end|>` (end of turn), 27 `<|user|>`, 28 `<|assistant|>`, 29 `<|system|>`.
/// With the counting backend an assistant turn therefore reads "abc...z" and then ends.
fn app(with_template: bool) -> axum::Router {
    let mut texts: Vec<String> = ('a'..='z').map(String::from).collect();
    texts.extend(["<|end|>", "<|user|>", "<|assistant|>", "<|system|>"].map(String::from));
    let mut types = vec![1; 26];
    types.extend([3, 3, 3, 3]);
    let tokenizer = Arc::new(
        Tokenizer::from_parts(Vocab {
            texts,
            types,
            pre: "gpt-2".into(),
            eos: Some(26),
            ..Vocab::default()
        })
        .unwrap(),
    );
    let template = with_template.then(|| {
        ChatTemplate::new(
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
            "",
            "<|end|>",
        )
        .unwrap()
    });
    let engine = Engine::new(tokenizer.clone(), Box::new(Counting { n_past: 0 })).unwrap();
    router(Arc::new(AppState::new(engine, tokenizer, template, "test-model".into())))
}

async fn send(app: &axum::Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post_json(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let (status, text) = send(app, "POST", path, Some(body)).await;
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
}

/// The JSON payloads of an SSE body, and whether it ended with `[DONE]`.
fn sse_events(body: &str) -> (Vec<Value>, bool) {
    let mut events = Vec::new();
    let mut done = false;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        assert!(!done, "data after [DONE]");
        if data == "[DONE]" {
            done = true;
        } else {
            events.push(serde_json::from_str(data).unwrap());
        }
    }
    (events, done)
}

fn user(content: &str) -> Value {
    json!({ "role": "user", "content": content })
}

#[tokio::test(flavor = "multi_thread")]
async fn health_models_and_unknown_routes() {
    let app = app(true);
    let (status, body) = send(&app, "GET", "/health", None).await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, r#"{"status":"ok"}"#));

    let (status, body) = send(&app, "GET", "/v1/models", None).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["data"][0]["id"], "test-model");

    let (status, body) = send(&app, "GET", "/v1/nope", None).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "not_found");
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_completion_returns_the_reply_and_usage() {
    let app = app(true);
    let (status, body) = post_json(&app, "/v1/chat/completions", json!({ "messages": [user("hi")], "temperature": 0 })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["choices"][0]["message"], json!({ "role": "assistant", "content": "abcdefghijklmnopqrstuvwxyz" }));
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    // Prompt: <|user|> h i <|end|> <|assistant|> = 5 tokens; reply: <|system|> + 26 letters.
    assert_eq!(body["usage"]["prompt_tokens"], 5);
    assert_eq!(body["usage"]["completion_tokens"], 27);
    assert_eq!(body["usage"]["total_tokens"], 32);
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
}

#[tokio::test(flavor = "multi_thread")]
async fn length_limit_stop_strings_and_prefix_cache() {
    let app = app(true);
    let request = |extra: Value| {
        let mut body = json!({ "messages": [user("hi")], "temperature": 0 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };

    let (_, body) = post_json(&app, "/v1/chat/completions", request(json!({ "max_tokens": 4 }))).await;
    assert_eq!(body["choices"][0]["message"]["content"], "abc");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Same prompt again: everything but its last token comes from the cache.
    let (_, body) = post_json(&app, "/v1/chat/completions", request(json!({ "stop": ["fg", "zz"] }))).await;
    assert_eq!(body["choices"][0]["message"]["content"], "abcde");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_stream_emits_role_text_finish_usage_and_done() {
    let app = app(true);
    let (status, body) = send(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({ "messages": [user("hi")], "temperature": 0, "max_tokens": 4, "stream": true,
                     "stream_options": { "include_usage": true } })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (events, done) = sse_events(&body);
    assert!(done, "stream must end with [DONE]: {body}");

    assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "abc");
    let ids: std::collections::HashSet<_> = events.iter().map(|e| e["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 1, "all chunks share one id");
    assert!(events.iter().all(|e| e["object"] == "chat.completion.chunk"));

    let n = events.len();
    assert_eq!(events[n - 2]["choices"][0]["finish_reason"], "length");
    assert_eq!(events[n - 2]["choices"][0]["delta"], json!({}));
    assert_eq!(events[n - 1]["choices"], json!([]));
    assert_eq!(events[n - 1]["usage"]["completion_tokens"], 4);

    // Without include_usage there is no usage chunk.
    let (_, body) = send(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({ "messages": [user("hi")], "max_tokens": 2, "stream": true })),
    )
    .await;
    let (events, done) = sse_events(&body);
    assert!(done && events.iter().all(|e| e.get("usage").is_none()));
}

#[tokio::test(flavor = "multi_thread")]
async fn text_completion_plain_and_streamed() {
    let app = app(false);
    let (status, body) = post_json(&app, "/v1/completions", json!({ "prompt": "uvw", "temperature": 0 })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "xyz");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 3);

    let (_, body) = send(&app, "POST", "/v1/completions", Some(json!({ "prompt": ["uvw"], "temperature": 0, "stream": true }))).await;
    let (events, done) = sse_events(&body);
    let text: String = events.iter().filter_map(|e| e["choices"][0]["text"].as_str()).collect();
    assert!(done);
    assert_eq!(text, "xyz");
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_requests_get_openai_shaped_errors() {
    let app = app(true);
    let long = "a".repeat(N_CTX);
    let cases = [
        ("/v1/chat/completions", json!({}), None),
        ("/v1/chat/completions", json!({ "messages": [] }), None),
        ("/v1/chat/completions", json!({ "messages": [user("x")], "tools": [{ "type": "function" }] }), None),
        ("/v1/chat/completions", json!({ "messages": [user("x")], "n": 3 }), None),
        ("/v1/chat/completions", json!({ "messages": [user(&long)] }), Some("context_length_exceeded")),
        ("/v1/completions", json!({ "prompt": "" }), None),
        ("/v1/completions", json!({ "prompt": ["a", "b"] }), None),
        ("/v1/completions", json!({ "prompt": long }), Some("context_length_exceeded")),
    ];
    for (path, request, code) in cases {
        let (status, body) = post_json(&app, path, request.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {request}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(!body["error"]["message"].as_str().unwrap().is_empty());
        assert_eq!(body["error"]["code"], json!(code), "{path} {request}");
    }

    let (status, text) = send(&app, "POST", "/v1/chat/completions", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(text.contains("invalid request body"));

    // The server still works afterwards.
    let (status, _) = post_json(&app, "/v1/completions", json!({ "prompt": "a", "max_tokens": 1 })).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_without_a_template_is_refused() {
    let app = app(false);
    let (status, body) = post_json(&app, "/v1/chat/completions", json!({ "messages": [user("x")] })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"]["message"].as_str().unwrap().contains("chat template"));
}

//! The HTTP API end to end, against a fake backend (no model file or GPU needed).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use magma::backend::{Backend, MultiBackend, Work};
use magma::template::ChatTemplate;
use magma::tokenizer::{TokenId, Tokenizer, Vocab};
use magma_server::engine::Engine;
use magma_server::{AppState, router};
use serde_json::{Value, json};
use tower::ServiceExt;

const N_VOCAB: usize = 35;
const N_CTX: usize = 64;
/// The text of token 32.
const CALL_JSON: &str = r#"{"name":"f","arguments":{"a":1}}"#;

/// Always predicts the token after the last one (and `a` after `<|system|>`).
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
        let last = *tokens.last().unwrap() as usize;
        logits[if last == 29 { 0 } else { (last + 1) % N_VOCAB }] = 1.0;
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

/// [`Counting`] in several slots, evaluated together.
struct CountingSlots {
    n_past: Vec<usize>,
}

impl MultiBackend for CountingSlots {
    fn n_slots(&self) -> usize {
        self.n_past.len()
    }
    fn n_ctx(&self) -> usize {
        N_CTX
    }
    fn max_batch(&self) -> usize {
        8
    }
    fn max_rows(&self) -> usize {
        8
    }
    fn max_draft(&self) -> usize {
        0
    }
    fn max_branches(&self) -> usize {
        0
    }
    fn keeps_checkpoints(&self) -> bool {
        false
    }
    fn n_past(&self, slot: usize) -> usize {
        self.n_past[slot]
    }
    fn truncate(&mut self, slot: usize, n: usize) {
        self.n_past[slot] = self.n_past[slot].min(n);
    }
    fn checkpoint(&mut self, _: usize) {}
    fn forget_branches(&mut self, _: usize, _: &[u32]) {}
    fn check(&self, w: &Work<'_>) -> magma::Result<()> {
        if w.tokens.is_empty() || self.n_past[w.slot] + w.tokens.len() > N_CTX {
            return Err(magma::Error::InvalidInput("bad eval".into()));
        }
        Ok(())
    }
    fn step(&mut self, work: &[Work<'_>]) -> magma::Result<Vec<Vec<Vec<f32>>>> {
        Ok(work
            .iter()
            .map(|w| {
                let mut one = Counting { n_past: self.n_past[w.slot] };
                let n = w.tokens.len();
                let mut rows = Vec::new();
                for (i, t) in w.tokens.iter().enumerate() {
                    let logits = one.eval(std::slice::from_ref(t)).unwrap();
                    if i >= n - w.n_out {
                        rows.push(logits);
                    }
                }
                self.n_past[w.slot] = one.n_past;
                rows
            })
            .collect())
    }
    fn name(&self) -> &'static str {
        "counting"
    }
}

/// 0..=25: a..z, 26 `<|end|>` (end of turn), 27 `<|user|>`, 28 `<|assistant|>`, 29 `<|system|>`.
/// With the counting backend an assistant turn therefore reads "abc...z" and then ends.
///
/// When tools are offered the template ends the prompt with 30 `<|tooluse|>` instead, which
/// the backend continues with 31 `<tool_call>`, 32 (a JSON call of tool `f`),
/// 33 `</tool_call>`, 34 `<|im_end|>` (end of turn).
fn app(with_template: bool) -> axum::Router {
    app_with(with_template.then_some(""))
}

/// `template_extra` is appended to the chat template; `None` means no template at all.
fn app_with(template_extra: Option<&str>) -> axum::Router {
    let mut texts: Vec<String> = ('a'..='z').map(String::from).collect();
    texts.extend(["<|end|>", "<|user|>", "<|assistant|>", "<|system|>"].map(String::from));
    texts.extend(["<|tooluse|>", "<tool_call>", CALL_JSON, "</tool_call>", "<|im_end|>"].map(String::from));
    let mut types = vec![1; 26];
    types.extend([3, 3, 3, 3, 3, 3, 1, 3, 3]);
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
    let template = template_extra.map(|extra| {
        let source = format!("{}{extra}", "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}{% if tools %}<|tooluse|>{% else %}<|assistant|>{% endif %}{% endif %}");
        ChatTemplate::new(
            &source,
            "",
            "<|end|>",
        )
        .unwrap()
    });
    let engine = Engine::new(tokenizer.clone(), Box::new(Counting { n_past: 0 })).unwrap();
    router(Arc::new(AppState::new(engine, tokenizer, template, "test-model".into())))
}

/// The app without a template, with `n` slots.
fn app_with_slots(n: usize) -> axum::Router {
    let texts: Vec<String> = ('a'..='z').map(String::from).chain(["<|end|>".to_string()]).collect();
    let mut types = vec![1; 26];
    types.push(3);
    let tokenizer = Arc::new(
        Tokenizer::from_parts(Vocab {
            texts: texts.into_iter().chain((27..N_VOCAB).map(|i| format!("<|{i}|>"))).collect(),
            types: types.into_iter().chain(std::iter::repeat_n(3, N_VOCAB - 27)).collect(),
            pre: "gpt-2".into(),
            eos: Some(26),
            ..Vocab::default()
        })
        .unwrap(),
    );
    let engine = Engine::with_slots(tokenizer.clone(), Box::new(CountingSlots { n_past: vec![0; n] })).unwrap();
    router(Arc::new(AppState::new(engine, tokenizer, None, "test-model".into())))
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
    assert_eq!(body["timings"]["predicted_n"], 27);
    assert_eq!(body["timings"]["prompt_n"], 5);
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
    // Both closing chunks say how fast the reply was written, as llama.cpp does.
    for last in &events[n - 2..] {
        assert_eq!(last["timings"]["predicted_n"], 4);
        assert!(last["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
    }
    assert!(events[..n - 2].iter().all(|e| e.get("timings").is_none()));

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

fn tool(name: &str) -> Value {
    json!({ "type": "function", "function": { "name": name, "parameters": { "type": "object" } } })
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_calls_are_returned_structured() {
    let app = app(true);
    let request = json!({ "messages": [user("hi")], "temperature": 0, "tools": [tool("f")] });
    let (status, body) = post_json(&app, "/v1/chat/completions", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null(), "{body}");
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"], json!({ "name": "f", "arguments": "{\"a\":1}" }));
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(body["usage"]["completion_tokens"], 3);

    // Streamed: no text, one chunk with the call, then the finish reason.
    let mut streamed = request.clone();
    streamed["stream"] = json!(true);
    let (_, text) = send(&app, "POST", "/v1/chat/completions", Some(streamed)).await;
    let (events, done) = sse_events(&text);
    assert!(done);
    assert!(events.iter().all(|e| e["choices"][0]["delta"]["content"].as_str().unwrap_or("").is_empty()), "{text}");
    let with_calls: Vec<&Value> = events.iter().filter(|e| e["choices"][0]["delta"].get("tool_calls").is_some()).collect();
    assert_eq!(with_calls.len(), 1);
    let call = &with_calls[0]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!((call["index"].as_u64(), call["function"]["name"].as_str()), (Some(0), Some("f")));
    assert_eq!(call["function"]["arguments"], "{\"a\":1}");
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

    // The follow-up turn with the tool's result is accepted.
    let follow_up = json!({ "temperature": 0, "max_tokens": 2, "messages": [
        user("hi"),
        { "role": "assistant", "content": null, "tool_calls": [calls[0].clone()] },
        { "role": "tool", "tool_call_id": calls[0]["id"], "content": "ok" },
    ]});
    let (status, body) = post_json(&app, "/v1/chat/completions", follow_up).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_of_an_unknown_tool_stays_text() {
    let app = app(true);
    // The model calls `f`, but only `g` is on offer.
    let request = json!({ "messages": [user("hi")], "temperature": 0, "tools": [tool("g")] });
    let (status, body) = post_json(&app, "/v1/chat/completions", request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["message"]["content"], format!("<tool_call>{CALL_JSON}</tool_call>"));
    assert!(choice["message"].get("tool_calls").is_none());

    // tool_choice "none" turns tools off; forcing a call is refused; so are tools on the
    // plain completion endpoint.
    let off = json!({ "messages": [user("hi")], "temperature": 0, "max_tokens": 3, "tools": [tool("f")], "tool_choice": "none" });
    let (_, body) = post_json(&app, "/v1/chat/completions", off).await;
    assert_eq!(body["choices"][0]["message"]["content"], "ab");
    // Forcing a call needs a call notation this server knows; the test template has none.
    let forced = json!({ "messages": [user("hi")], "tools": [tool("f")], "tool_choice": "required" });
    let (status, body) = post_json(&app, "/v1/chat/completions", forced).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"]["message"].as_str().unwrap().contains("notation"), "{body}");
    let plain = json!({ "prompt": "a", "tools": [tool("f")] });
    assert_eq!(post_json(&app, "/v1/completions", plain).await.0, StatusCode::BAD_REQUEST);
}

/// A template that teaches the Hermes notation lets the server constrain and force calls.
const HERMES_NOTE: &str = "{# calls are written as <tool_call>{...}</tool_call> #}";

#[tokio::test(flavor = "multi_thread")]
async fn forced_tool_calls_and_json_replies() {
    let app = app_with(Some(HERMES_NOTE));
    for choice in [json!("required"), json!({ "type": "function", "function": { "name": "f" } })] {
        let request = json!({ "messages": [user("hi")], "temperature": 0, "tools": [tool("g"), tool("f")], "tool_choice": choice });
        let (status, body) = post_json(&app, "/v1/chat/completions", request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
        assert_eq!(choice["message"]["tool_calls"][0]["function"], json!({ "name": "f", "arguments": "{\"a\":1}" }));
        // The call opener is part of the prompt; the reply is the JSON token alone, and
        // generation stops by itself when the call is complete.
        assert_eq!(body["usage"]["completion_tokens"], 1);
    }

    // response_format: the reply is constrained to JSON. The model would rather write
    // letters; the only JSON in its vocabulary is token 32.
    let request = json!({ "messages": [user("hi")], "temperature": 0, "response_format": { "type": "json_object" } });
    let (status, body) = post_json(&app, "/v1/chat/completions", request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], CALL_JSON);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    let schema = json!({ "type": "object", "properties": { "name": { "const": "f" }, "arguments": { "type": "object" } }, "required": ["name"] });
    let request = json!({ "prompt": "ab", "temperature": 0,
        "response_format": { "type": "json_schema", "json_schema": { "name": "x", "schema": schema } } });
    let (_, body) = post_json(&app, "/v1/completions", request).await;
    assert_eq!(body["choices"][0]["text"], CALL_JSON, "{body}");

    // A schema nothing in the vocabulary can satisfy ends the reply at once instead of
    // producing something else.
    let request = json!({ "prompt": "ab", "temperature": 0,
        "response_format": { "type": "json_schema", "json_schema": { "name": "x", "schema": { "type": "array" } } } });
    let (status, body) = post_json(&app, "/v1/completions", request).await;
    assert_eq!((status, body["choices"][0]["text"].as_str()), (StatusCode::OK, Some("")), "{body}");

    for bad in [
        json!({ "messages": [user("hi")], "tools": [tool("f")], "response_format": { "type": "json_object" } }),
        json!({ "messages": [user("hi")], "response_format": { "type": "yaml" } }),
        json!({ "messages": [user("hi")], "tools": [tool("f")], "tool_choice": { "type": "function", "function": { "name": "nope" } } }),
    ] {
        assert_eq!(post_json(&app, "/v1/chat/completions", bad.clone()).await.0, StatusCode::BAD_REQUEST, "{bad}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn slots_serve_requests_side_by_side() {
    let app = app_with_slots(2);
    let (status, body) = send(&app, "GET", "/props", None).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!((body["total_slots"].as_u64(), body["default_generation_settings"]["n_ctx"].as_u64()), (Some(2), Some(N_CTX as u64)));

    // Several at once, each continuing its own prompt.
    let requests = ["a", "m", "q", "f"].map(|p| {
        let app = app.clone();
        tokio::spawn(async move {
            let (status, body) = post_json(&app, "/v1/completions", json!({ "prompt": p, "max_tokens": 5, "temperature": 0 })).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            (p, body["choices"][0]["text"].as_str().unwrap().to_string())
        })
    });
    for r in requests {
        let (prompt, text) = r.await.unwrap();
        let next = |c: char, n: u8| (c as u8 + n) as char;
        let start = prompt.chars().next().unwrap();
        let want: String = (1..=5).map(|n| next(start, n)).collect();
        assert_eq!(text, want, "after {prompt:?}");
    }

    // A slot can be asked for; it is reported in the timings.
    let (status, body) = post_json(&app, "/v1/completions", json!({ "prompt": "c", "max_tokens": 2, "temperature": 0, "id_slot": 1, "cache_prompt": true })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["text"], "de");
    assert_eq!(body["timings"]["id_slot"], 1);
}

/// [`Counting`], slowly: a reply takes long enough to be stopped half-way.
struct Slow(Counting);

impl Backend for Slow {
    fn eval(&mut self, tokens: &[TokenId]) -> magma::Result<Vec<f32>> {
        std::thread::sleep(std::time::Duration::from_millis(20));
        self.0.eval(tokens)
    }
    fn n_past(&self) -> usize {
        self.0.n_past()
    }
    fn n_ctx(&self) -> usize {
        N_CTX
    }
    fn truncate(&mut self, n: usize) {
        self.0.truncate(n);
    }
    fn max_batch(&self) -> usize {
        8
    }
    fn name(&self) -> &'static str {
        "slow"
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn stopping_the_engine_ends_a_reply_in_progress() {
    use magma::session::{GenerateParams, StopReason};
    use magma_server::engine::Event;

    let texts: Vec<String> = ('a'..='z').map(String::from).chain((26..N_VOCAB).map(|i| format!("<|{i}|>"))).collect();
    let tokenizer = Arc::new(
        Tokenizer::from_parts(Vocab {
            texts,
            types: (0..N_VOCAB).map(|i| if i < 26 { 1 } else { 3 }).collect(),
            pre: "gpt-2".into(),
            eos: Some(26),
            ..Vocab::default()
        })
        .unwrap(),
    );
    let engine = Engine::new(tokenizer, Box::new(Slow(Counting { n_past: 0 }))).unwrap();
    let mut params = GenerateParams::default();
    params.sampler.temperature = 0.0;
    // "a" is followed by "b".."z": 25 slow steps unless the reply is stopped.
    let mut first = engine.submit(vec![0], params.clone(), None).unwrap();
    let mut queued = engine.submit(vec![0], params.clone(), None).unwrap();
    assert!(matches!(first.recv().await, Some(Event::Text(_))));
    engine.stop();

    let mut last = None;
    while let Some(event) = first.recv().await {
        last = Some(event);
    }
    match last {
        Some(Event::Done { reason, completion_tokens, .. }) => {
            assert_eq!(reason, StopReason::Cancelled);
            assert!(completion_tokens < 20, "{completion_tokens} tokens were written");
        }
        other => panic!("the reply ended with {other:?}"),
    }
    // What was waiting never starts, and nothing more is accepted.
    assert!(queued.recv().await.is_none());
    assert!(engine.submit(vec![0], params, None).is_err());
}

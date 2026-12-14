//! OpenAI-compatible HTTP API on top of a magma session.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
//! `POST /v1/completions`. One model, one request generating at a time; further requests
//! queue. Consecutive requests reuse the KV cache for their common token prefix.

pub mod api;
pub mod engine;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use magma::template::ChatTemplate;
use magma::tokenizer::{TokenId, Tokenizer};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use api::{ApiError, ChatRequest, CommonOptions, CompletionRequest, Endpoint, ResponseMeta, Usage, finish_reason};
use engine::{Engine, Event};

/// Largest accepted request body.
const MAX_BODY_BYTES: usize = 8 << 20;

pub struct AppState {
    pub engine: Engine,
    pub tokenizer: Arc<Tokenizer>,
    /// `None` if the model ships no chat template; chat requests are then refused.
    pub template: Option<ChatTemplate>,
    /// Name reported in responses and by `/v1/models`.
    pub model_id: String,
    created: u64,
    counter: AtomicU64,
}

impl AppState {
    pub fn new(engine: Engine, tokenizer: Arc<Tokenizer>, template: Option<ChatTemplate>, model_id: String) -> Self {
        Self {
            engine,
            tokenizer,
            template,
            model_id,
            created: unix_time(),
            counter: AtomicU64::new(0),
        }
    }
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, axum::Json(self.body())).into_response()
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .fallback(not_found)
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

async fn health() -> axum::Json<Value> {
    axum::Json(json!({ "status": "ok" }))
}

async fn not_found() -> ApiError {
    ApiError {
        status: 404,
        kind: "invalid_request_error",
        code: Some("not_found"),
        message: "unknown endpoint; available: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions".into(),
    }
}

async fn models(State(state): State<Arc<AppState>>) -> axum::Json<Value> {
    axum::Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": state.created,
            "owned_by": "magma",
        }],
    }))
}

fn parse<T: DeserializeOwned>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid(format!("invalid request body: {e}")))
}

async fn chat_completions(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let request: ChatRequest = parse(&body)?;
    let template = state
        .template
        .as_ref()
        .ok_or_else(|| ApiError::invalid("this model has no chat template; use /v1/completions"))?;
    let messages = request.messages()?;
    let text = template
        .render(&messages, true)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let mut prompt = state.tokenizer.encode(&text, true, true);
    // Some templates write the BOS token themselves; avoid doubling it.
    if let (Some(bos), [first, second, ..]) = (state.tokenizer.bos(), prompt.as_slice()) {
        if *first == bos && *second == bos {
            prompt.remove(0);
        }
    }
    respond(&state, Endpoint::Chat, prompt, &request.options).await
}

async fn completions(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let request: CompletionRequest = parse(&body)?;
    let prompt = state.tokenizer.encode(request.prompt()?, true, true);
    respond(&state, Endpoint::Completion, prompt, &request.options).await
}

async fn respond(
    state: &Arc<AppState>,
    endpoint: Endpoint,
    prompt: Vec<TokenId>,
    options: &CommonOptions,
) -> Result<Response, ApiError> {
    let n_ctx = state.engine.n_ctx();
    if prompt.is_empty() {
        return Err(ApiError::invalid("the prompt is empty"));
    }
    if prompt.len() >= n_ctx {
        return Err(ApiError::context_exceeded(format!(
            "the prompt is {} tokens long but the context window is {n_ctx} tokens, leaving no room for a reply",
            prompt.len()
        )));
    }
    let serial = state.counter.fetch_add(1, Ordering::Relaxed);
    let created = unix_time();
    // Requests without a seed get a different one each time.
    let fallback_seed = created.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ serial;
    let params = options.generate_params(n_ctx - prompt.len(), fallback_seed)?;

    let meta = ResponseMeta {
        endpoint,
        id: format!(
            "{}-{created:x}{serial:06x}",
            if endpoint == Endpoint::Chat { "chatcmpl" } else { "cmpl" }
        ),
        created,
        model: state.model_id.clone(),
    };
    let mut events = state.engine.submit(prompt, params)?;

    if options.stream {
        let include_usage = options.include_usage();
        let (tx, rx) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
        // The task ends as soon as the client disconnects (sending fails), which drops
        // `events` and thereby cancels the generation.
        tokio::spawn(async move {
            let send = |v: Value| tx.send(Ok(SseEvent::default().data(v.to_string())));
            if let Some(first) = meta.role_chunk() {
                if send(first).await.is_err() {
                    return;
                }
            }
            while let Some(event) = events.recv().await {
                let sent = match event {
                    Event::Text(text) => send(meta.text_chunk(&text)).await,
                    Event::Done {
                        reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                    } => {
                        let mut sent = send(meta.finish_chunk(finish_reason(reason))).await;
                        if sent.is_ok() && include_usage {
                            let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
                            sent = send(meta.usage_chunk(usage)).await;
                        }
                        sent
                    }
                    Event::Failed(error) => send(error.body()).await,
                };
                if sent.is_err() {
                    return;
                }
            }
            let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
        });
        return Ok(Sse::new(ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let mut text = String::new();
    while let Some(event) = events.recv().await {
        match event {
            Event::Text(piece) => text.push_str(&piece),
            Event::Done {
                reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
                return Ok(axum::Json(meta.full(&text, finish_reason(reason), usage)).into_response());
            }
            Event::Failed(error) => return Err(error),
        }
    }
    Err(ApiError::internal("the generation worker stopped before finishing the request"))
}

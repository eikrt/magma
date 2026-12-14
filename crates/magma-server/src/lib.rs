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
use magma::grammar::Constraint;
use magma::tools::{self, ToolCall, ToolStream};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use api::{
    ApiError, ChatRequest, CommonOptions, CompletionRequest, Endpoint, ResponseMeta, ToolChoice, Usage, finish_reason,
};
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
    /// Print each rendered chat prompt to stderr (for debugging templates).
    pub log_prompts: bool,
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
            log_prompts: false,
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
    let (tools, choice) = request.options.tools()?;
    let mut text = template
        .render(&messages, &tools, true)
        .map_err(|e| ApiError::invalid(e.to_string()))?;

    let mut plan = Plan::default();
    if !tools.is_empty() {
        plan.tool_names = tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
            .collect();
        if request.options.response_grammar()?.is_some() {
            return Err(ApiError::invalid("`response_format` cannot be combined with `tools`"));
        }
        let style = template.call_style();
        let forced = choice != ToolChoice::Auto;
        match (style, forced) {
            (None, true) => {
                return Err(ApiError::invalid(
                    "forcing a tool call is not supported with this model: its chat template uses an unknown call notation",
                ));
            }
            // Calls are still recognised, just not guaranteed to be well-formed.
            (None, false) => {}
            (Some(style), _) => {
                let callable: Vec<_> = match &choice {
                    ToolChoice::Function(name) => {
                        tools.iter().filter(|t| t["function"]["name"] == name.as_str()).cloned().collect()
                    }
                    _ => tools.clone(),
                };
                plan.constraint = Some(tools::call_constraint(style, &callable, forced));
                if forced {
                    // Start the reply inside a call; the constraint covers the rest.
                    plan.prefill = style.opener;
                    text.push_str(style.opener.unwrap_or(""));
                }
            }
        }
    }
    if state.log_prompts {
        eprintln!("--- prompt ---\n{text}\n--- end of prompt ---");
    }
    let mut prompt = state.tokenizer.encode(&text, true, true);
    // Some templates write the BOS token themselves; avoid doubling it.
    if let (Some(bos), [first, second, ..]) = (state.tokenizer.bos(), prompt.as_slice()) {
        if *first == bos && *second == bos {
            prompt.remove(0);
        }
    }
    respond(&state, Endpoint::Chat, prompt, &request.options, plan).await
}

/// What a request needs besides its prompt.
#[derive(Default)]
struct Plan {
    /// Names of the tools on offer; empty without tools.
    tool_names: Vec<String>,
    constraint: Option<Constraint>,
    /// Text put at the end of the prompt that belongs to the reply.
    prefill: Option<&'static str>,
}

async fn completions(State(state): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let request: CompletionRequest = parse(&body)?;
    if request.options.mentions_tools() {
        return Err(ApiError::invalid("tools are only available on /v1/chat/completions"));
    }
    let prompt = state.tokenizer.encode(request.prompt()?, true, true);
    respond(&state, Endpoint::Completion, prompt, &request.options, Plan::default()).await
}

/// Turns generated text into what the client sees: text, and tool calls when tools are on
/// offer.
struct Reply {
    tools: Option<ToolStream>,
    call_id_prefix: String,
}

impl Reply {
    /// Text to pass on now.
    fn push(&mut self, text: String) -> String {
        match &mut self.tools {
            Some(stream) => stream.push(&text),
            None => text,
        }
    }

    /// The remaining text and the tool calls, once generation is over.
    fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let Some(stream) = self.tools.take() else {
            return (String::new(), Vec::new());
        };
        let (rest, mut calls) = stream.finish();
        for (i, call) in calls.iter_mut().enumerate() {
            call.id = format!("{}{i}", self.call_id_prefix);
        }
        (rest, calls)
    }
}

async fn respond(
    state: &Arc<AppState>,
    endpoint: Endpoint,
    prompt: Vec<TokenId>,
    options: &CommonOptions,
    plan: Plan,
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
    let mut params = options.generate_params(n_ctx - prompt.len(), fallback_seed)?;
    let mut reply = Reply {
        tools: None,
        call_id_prefix: format!("call_{created:x}{serial:04x}"),
    };
    params.constraint = match (plan.constraint, options.response_grammar()?) {
        (Some(calls), _) => Some(calls),
        (None, Some(grammar)) => Some(Constraint::whole_output(grammar)),
        (None, None) => None,
    };
    let tool_names = plan.tool_names;
    if !tool_names.is_empty() {
        // Call markers that are special tokens would otherwise be generated silently.
        params.visible_special = tools::OPENERS
            .iter()
            .chain(tools::CLOSERS)
            .filter_map(|marker| state.tokenizer.token_id(marker))
            .filter(|&id| state.tokenizer.is_special(id))
            .collect();
        let mut stream = ToolStream::new(tool_names);
        stream.push(plan.prefill.unwrap_or(""));
        reply.tools = Some(stream);
    }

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
                    Event::Text(text) => {
                        let text = reply.push(text);
                        if text.is_empty() {
                            continue;
                        }
                        send(meta.text_chunk(&text)).await
                    }
                    Event::Done {
                        reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                    } => {
                        let (rest, calls) = reply.finish();
                        let mut finish = finish_reason(reason);
                        let mut sent = Ok(());
                        if !rest.is_empty() {
                            sent = send(meta.text_chunk(&rest)).await;
                        }
                        if sent.is_ok() && !calls.is_empty() {
                            finish = "tool_calls";
                            sent = send(meta.tool_calls_chunk(&calls)).await;
                        }
                        if sent.is_ok() {
                            sent = send(meta.finish_chunk(finish)).await;
                        }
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
            Event::Text(piece) => text.push_str(&reply.push(piece)),
            Event::Done {
                reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                let (rest, calls) = reply.finish();
                text.push_str(&rest);
                let finish = if calls.is_empty() { finish_reason(reason) } else { "tool_calls" };
                let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
                return Ok(axum::Json(meta.full(&text, &calls, finish, usage)).into_response());
            }
            Event::Failed(error) => return Err(error),
        }
    }
    Err(ApiError::internal("the generation worker stopped before finishing the request"))
}

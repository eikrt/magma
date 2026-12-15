//! OpenAI-compatible HTTP API on top of a magma session.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
//! `POST /v1/completions`, and llama.cpp's `GET /props`. One model, with one or more slots
//! that generate at the same time (see [`engine`]); further requests queue. A request
//! reuses the KV cache of its slot for the beginning its prompt shares with the last one.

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
use magma::grammar::{Constraint, Trigger};
use magma::reasoning::{self, ThinkStream};
use magma::tools::{self, ToolCall, ToolStream};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use api::{
    ApiError, ChatRequest, CommonOptions, CompletionRequest, Endpoint, ResponseMeta, Timings, ToolChoice, Usage,
    finish_reason,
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
    /// Speculative decoding for requests that do not set `draft` themselves: the most
    /// tokens to guess ahead, 0 for none.
    pub draft: usize,
    /// Planned parallel decoding: whether requests that do not set `parallel` themselves
    /// use it, and its settings.
    pub parallel: bool,
    pub parallel_params: magma::plan::ParallelParams,
    /// The most tokens of a reply to requests that set no limit themselves; `None` for
    /// the rest of the context.
    pub max_tokens: Option<usize>,
    /// Reasoning level for chat requests that say nothing about reasoning; `None` leaves
    /// it to the chat template.
    pub reasoning_effort: Option<String>,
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
            draft: 0,
            parallel: false,
            parallel_params: Default::default(),
            max_tokens: None,
            reasoning_effort: None,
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
        .route("/props", get(props))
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
        message: "unknown endpoint; available: GET /health, GET /props, GET /v1/models, POST /v1/chat/completions, POST /v1/completions".into(),
    }
}

/// What llama.cpp's server reports here and clients read: the slots, and the context of
/// one of them.
async fn props(State(state): State<Arc<AppState>>) -> axum::Json<Value> {
    axum::Json(json!({
        "model_alias": state.model_id,
        "total_slots": state.engine.n_slots(),
        "default_generation_settings": { "n_ctx": state.engine.n_ctx() },
    }))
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
        .render_with(&messages, &tools, true, &request.template_variables(state.reasoning_effort.as_deref())?)
        .map_err(|e| ApiError::invalid(e.to_string()))?;

    let mut plan = Plan {
        reasoning: Some(reasoning::prompt_opens_reasoning(&text)),
        ..Plan::default()
    };
    if !tools.is_empty() {
        plan.string_parameters = tools::string_parameters(&tools);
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
    /// `(tool, parameter)` pairs declared as strings.
    string_parameters: Vec<(String, String)>,
    /// For chat: whether the prompt ends inside a reasoning block. `None` where reasoning
    /// is not told apart from the answer.
    reasoning: Option<bool>,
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

/// Turns generated text into what the client sees: reasoning, text, and tool calls when
/// tools are on offer.
struct Reply {
    think: Option<ThinkStream>,
    tools: Option<ToolStream>,
    call_id_prefix: String,
}

impl Reply {
    /// Reasoning and text to pass on now.
    fn push(&mut self, text: String) -> (String, String) {
        let (reasoning, text) = match &mut self.think {
            Some(stream) => {
                let split = stream.push(&text);
                (split.reasoning, split.content)
            }
            None => (String::new(), text),
        };
        let text = match &mut self.tools {
            Some(stream) => stream.push(&text),
            None => text,
        };
        (reasoning, text)
    }

    /// The remaining reasoning and text and the tool calls, once generation is over.
    fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let held = self.think.as_mut().map(ThinkStream::finish).unwrap_or_default();
        let Some(mut stream) = self.tools.take() else {
            return (held.reasoning, held.content, Vec::new());
        };
        let mut text = stream.push(&held.content);
        let (rest, mut calls) = stream.finish();
        text.push_str(&rest);
        for (i, call) in calls.iter_mut().enumerate() {
            call.id = format!("{}{i}", self.call_id_prefix);
        }
        (held.reasoning, text, calls)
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
    if options.draft.is_none() {
        params.draft = state.draft;
    }
    if let (None, None, Some(limit)) = (options.max_tokens, options.max_completion_tokens, state.max_tokens) {
        params.max_tokens = params.max_tokens.min(limit);
    }
    // A model that reasons first does so as usual; the plan is made for the answer after it.
    if options.parallel.unwrap_or(state.parallel) {
        params.parallel = Some(state.parallel_params.clone());
        if plan.reasoning == Some(true) {
            params.plan_after = Some(reasoning::CLOSE.to_string());
        }
    }
    let mut reply = Reply {
        think: plan.reasoning.map(ThinkStream::new),
        tools: None,
        call_id_prefix: format!("call_{created:x}{serial:04x}"),
    };
    params.constraint = match (plan.constraint, options.response_grammar()?) {
        (Some(calls), _) => Some(calls),
        // The answer is the document; reasoning in front of it stays free.
        (None, Some(grammar)) if plan.reasoning == Some(true) => {
            Some(Constraint::new(grammar, Trigger::Text(reasoning::CLOSE.to_string()), false))
        }
        (None, Some(grammar)) => Some(Constraint::whole_output(grammar)),
        (None, None) => None,
    };
    // Markers that are special tokens would otherwise be generated silently.
    let visible = |markers: &[&str]| -> Vec<TokenId> {
        markers
            .iter()
            .filter_map(|marker| state.tokenizer.token_id(marker))
            .filter(|&id| state.tokenizer.is_special(id))
            .collect()
    };
    if plan.reasoning.is_some() {
        params.visible_special = visible(&[reasoning::OPEN, reasoning::CLOSE]);
    }
    let tool_names = plan.tool_names;
    if !tool_names.is_empty() {
        params.visible_special.extend(visible(tools::OPENERS));
        params.visible_special.extend(visible(tools::CLOSERS));
        let mut stream = ToolStream::new(tool_names);
        stream.set_string_parameters(plan.string_parameters);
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
    let slot = options.id_slot.and_then(|s| usize::try_from(s).ok());
    let mut events = state.engine.submit(prompt, params, slot)?;
    let several = state.engine.n_slots() > 1;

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
                        let (reasoning, text) = reply.push(text);
                        let mut sent = Ok(());
                        if !reasoning.is_empty() {
                            sent = send(meta.reasoning_chunk(&reasoning)).await;
                        }
                        if sent.is_ok() && !text.is_empty() {
                            sent = send(meta.text_chunk(&text)).await;
                        }
                        sent
                    }
                    Event::Done {
                        reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        prompt_time,
                        generate_time,
                        slot,
                        parts,
                        parallel_tokens,
                        parallel_time,
                    } => {
                        let (reasoning, rest, calls) = reply.finish();
                        let mut finish = finish_reason(reason);
                        let mut sent = Ok(());
                        if !reasoning.is_empty() {
                            sent = send(meta.reasoning_chunk(&reasoning)).await;
                        }
                        if sent.is_ok() && !rest.is_empty() {
                            sent = send(meta.text_chunk(&rest)).await;
                        }
                        if sent.is_ok() && !calls.is_empty() {
                            finish = "tool_calls";
                            sent = send(meta.tool_calls_chunk(&calls)).await;
                        }
                        let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
                        let timings = Timings::new(usage, prompt_time, generate_time)
                            .slot(several.then_some(slot))
                            .parallel(parts, parallel_tokens, parallel_time);
                        if sent.is_ok() {
                            sent = send(timings.attach(meta.finish_chunk(finish))).await;
                        }
                        if sent.is_ok() && include_usage {
                            sent = send(timings.attach(meta.usage_chunk(usage))).await;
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
    let mut thoughts = String::new();
    while let Some(event) = events.recv().await {
        match event {
            Event::Text(piece) => {
                let (reasoning, piece) = reply.push(piece);
                thoughts.push_str(&reasoning);
                text.push_str(&piece);
            }
            Event::Done {
                reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                prompt_time,
                generate_time,
                slot,
                parts,
                parallel_tokens,
                parallel_time,
            } => {
                let (reasoning, rest, calls) = reply.finish();
                thoughts.push_str(&reasoning);
                text.push_str(&rest);
                let finish = if calls.is_empty() { finish_reason(reason) } else { "tool_calls" };
                let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
                let timings = Timings::new(usage, prompt_time, generate_time)
                    .slot(several.then_some(slot))
                    .parallel(parts, parallel_tokens, parallel_time);
                return Ok(axum::Json(timings.attach(meta.full(&text, &thoughts, &calls, finish, usage))).into_response());
            }
            Event::Failed(error) => return Err(error),
        }
    }
    Err(ApiError::internal("the generation worker stopped before finishing the request"))
}

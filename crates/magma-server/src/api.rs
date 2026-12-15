//! OpenAI-compatible request and response types.

use std::sync::Arc;
use std::time::Duration;

use magma::grammar::Grammar;
use magma::sampler::SamplerParams;
use magma::session::{GenerateParams, StopReason};
use magma::template::ChatMessage;
use magma::tools::{CallDelta, ToolCall};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// An error in the shape OpenAI clients expect, with its HTTP status.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub message: String,
}

impl ApiError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            kind: "invalid_request_error",
            code: None,
            message: message.into(),
        }
    }

    pub fn context_exceeded(message: impl Into<String>) -> Self {
        Self {
            code: Some("context_length_exceeded"),
            ..Self::invalid(message)
        }
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            kind: "server_error",
            code: Some("overloaded"),
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            kind: "server_error",
            code: None,
            message: message.into(),
        }
    }

    pub fn body(&self) -> Value {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": null,
                "code": self.code,
            }
        })
    }
}

/// Whether the model must call a tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides between answering and calling.
    Auto,
    /// The reply must be a call of one of the tools.
    Required,
    /// The reply must be a call of this tool.
    Function(String),
}

/// `stop` may be a single string or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// Sampling and length options shared by both endpoints.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct CommonOptions {
    pub max_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<i64>,
    /// Extension: speculative decoding, guessing at most this many tokens ahead (0..=7 is
    /// useful, 0 is off; the default comes from the server's configuration file). Changes
    /// the speed only, never the output.
    #[serde(default)]
    pub draft: Option<u64>,
    /// Extension: planned parallel decoding, which outlines the answer and then writes its
    /// parts side by side (the default and the settings come from the server's
    /// configuration file). Faster for long answers, but changes the output. Not used with
    /// tools or a response format; a model that reasons does so first, as usual.
    #[serde(default)]
    pub parallel: Option<bool>,
    /// llama.cpp's: the slot to serve the request in, to find its cache there (a server
    /// with several slots; others are ignored, as is a slot that does not exist).
    /// `cache_prompt` is accepted and ignored: the cache is always used.
    #[serde(default)]
    pub id_slot: Option<i64>,
    #[serde(default)]
    pub cache_prompt: Option<bool>,
    pub stop: Option<Stop>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    // Extensions beyond the OpenAI API.
    pub top_k: Option<u64>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    // Recognised so that unsupported uses can be refused instead of silently ignored.
    pub n: Option<u64>,
    pub logprobs: Option<Value>,
    pub top_logprobs: Option<Value>,
    pub tools: Option<Value>,
    pub tool_choice: Option<Value>,
    pub functions: Option<Value>,
    pub response_format: Option<Value>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub logit_bias: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<RequestMessage>,
    /// How much the model should reason before answering, for models whose chat template
    /// has such a switch: `"none"` (or `"off"`) for not at all, otherwise a level the
    /// template knows.
    pub reasoning_effort: Option<String>,
    /// Extension: turn reasoning on or off without naming a level.
    pub enable_thinking: Option<bool>,
    /// Extension: further variables for the chat template.
    pub chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    #[serde(flatten)]
    pub options: CommonOptions,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RequestMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    /// Calls made by the assistant in an earlier turn.
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    /// On a `tool` message: the call this is the result of.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// On an assistant message: its reasoning, as this server returns it. Templates that
    /// keep earlier reasoning in the prompt read it.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// The same under the name some other servers use.
    #[serde(default)]
    pub reasoning: Option<String>,
}

/// Message content: a string, or a list of typed parts of which only text is supported.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub prompt: Prompt,
    #[serde(flatten)]
    pub options: CommonOptions,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    One(String),
    Many(Vec<String>),
}

fn is_set(v: &Option<Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(_) => true,
    }
}

impl CommonOptions {
    /// Turn the request options into generation parameters.
    ///
    /// * `remaining`: tokens left in the context after the prompt.
    /// * `fallback_seed`: used when the request has no seed.
    pub fn generate_params(&self, remaining: usize, fallback_seed: u64) -> Result<GenerateParams, ApiError> {
        let unsupported = [
            ("functions", is_set(&self.functions)),
            ("logprobs", is_set(&self.logprobs)),
            ("top_logprobs", is_set(&self.top_logprobs)),
            ("logit_bias", is_set(&self.logit_bias)),
            ("n > 1", self.n.is_some_and(|n| n != 1)),
            ("frequency_penalty", self.frequency_penalty.is_some_and(|p| p != 0.0)),
            ("presence_penalty", self.presence_penalty.is_some_and(|p| p != 0.0)),
        ];
        if let Some((name, _)) = unsupported.iter().find(|(_, used)| *used) {
            return Err(ApiError::invalid(format!("`{name}` is not supported by this server")));
        }

        let finite = |name: &str, v: Option<f32>, min: f32, max: f32| -> Result<Option<f32>, ApiError> {
            match v {
                Some(v) if !v.is_finite() || v < min || v > max => Err(ApiError::invalid(format!(
                    "`{name}` must be between {min} and {max}"
                ))),
                other => Ok(other),
            }
        };
        let defaults = SamplerParams::default();
        let sampler = SamplerParams {
            temperature: finite("temperature", self.temperature, 0.0, 100.0)?.unwrap_or(defaults.temperature),
            top_p: finite("top_p", self.top_p, 0.0, 1.0)?.unwrap_or(defaults.top_p),
            min_p: finite("min_p", self.min_p, 0.0, 1.0)?.unwrap_or(defaults.min_p),
            repeat_penalty: finite("repeat_penalty", self.repeat_penalty, 0.01, 100.0)?
                .unwrap_or(defaults.repeat_penalty),
            top_k: self.top_k.map_or(defaults.top_k, |k| usize::try_from(k).unwrap_or(usize::MAX)),
            repeat_last_n: defaults.repeat_last_n,
            // Negative seeds conventionally mean "random".
            seed: match self.seed {
                Some(s) if s >= 0 => s as u64,
                _ => fallback_seed,
            },
        };

        let stop = match &self.stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
        };
        if stop.len() > 16 {
            return Err(ApiError::invalid("at most 16 stop sequences are supported"));
        }

        let requested = self.max_completion_tokens.or(self.max_tokens);
        let max_tokens = requested.map_or(remaining, |m| usize::try_from(m).unwrap_or(usize::MAX).min(remaining));
        Ok(GenerateParams {
            max_tokens,
            sampler,
            stop,
            visible_special: Vec::new(),
            constraint: None,
            draft: self.draft.map_or(0, |d| usize::try_from(d).unwrap_or(usize::MAX)),
            parallel: None,
            plan_after: None,
        })
    }

    /// The tool definitions the model may call, validated, and whether it must call one.
    /// No tools when the request offers none or sets `tool_choice` to `"none"`.
    pub fn tools(&self) -> Result<(Vec<Value>, ToolChoice), ApiError> {
        let choice = match &self.tool_choice {
            None | Some(Value::Null) => ToolChoice::Auto,
            Some(Value::String(choice)) if choice == "auto" => ToolChoice::Auto,
            Some(Value::String(choice)) if choice == "none" => return Ok((Vec::new(), ToolChoice::Auto)),
            Some(Value::String(choice)) if choice == "required" => ToolChoice::Required,
            Some(choice @ Value::Object(_)) => {
                let name = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
                match (choice.get("type").and_then(Value::as_str), name) {
                    (Some("function"), Some(name)) => ToolChoice::Function(name.to_string()),
                    _ => {
                        return Err(ApiError::invalid(
                            "`tool_choice` object must be {\"type\": \"function\", \"function\": {\"name\": ...}}",
                        ));
                    }
                }
            }
            Some(_) => {
                return Err(ApiError::invalid(
                    "`tool_choice` must be \"auto\", \"none\", \"required\" or a function choice",
                ));
            }
        };
        let tools = match &self.tools {
            None | Some(Value::Null) => &Vec::new(),
            Some(Value::Array(tools)) => tools,
            Some(_) => return Err(ApiError::invalid("`tools` must be an array")),
        };
        let mut names = Vec::new();
        for (i, tool) in tools.iter().enumerate() {
            if tool.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ApiError::invalid(format!("tools[{i}]: only tools of type `function` are supported")));
            }
            let function = tool.get("function").filter(|f| f.is_object());
            let name = function.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
            if name.is_empty() {
                return Err(ApiError::invalid(format!("tools[{i}]: `function.name` is required")));
            }
            if names.contains(&name) {
                return Err(ApiError::invalid(format!("tools[{i}]: duplicate tool name `{name}`")));
            }
            names.push(name);
        }
        match &choice {
            ToolChoice::Required if tools.is_empty() => {
                return Err(ApiError::invalid("`tool_choice` is \"required\" but no tools are given"));
            }
            ToolChoice::Function(name) if !names.contains(&name.as_str()) => {
                return Err(ApiError::invalid(format!("`tool_choice` names `{name}`, which is not among `tools`")));
            }
            _ => {}
        }
        Ok((tools.clone(), choice))
    }

    /// The grammar the whole reply must follow, from `response_format`: any JSON object
    /// for `json_object`, the given schema for `json_schema`, none for `text`.
    pub fn response_grammar(&self) -> Result<Option<Arc<Grammar>>, ApiError> {
        let Some(format) = self.response_format.as_ref().filter(|f| !f.is_null()) else {
            return Ok(None);
        };
        match format.get("type").and_then(Value::as_str) {
            Some("text") => Ok(None),
            Some("json_object") => Ok(Some(Grammar::any_object())),
            Some("json_schema") => {
                let schema = format
                    .get("json_schema")
                    .and_then(|s| s.get("schema"))
                    .filter(|s| s.is_object())
                    .ok_or_else(|| ApiError::invalid("`response_format.json_schema.schema` must be a JSON Schema object"))?;
                Ok(Some(Grammar::from_schema(schema)))
            }
            _ => Err(ApiError::invalid(
                "`response_format.type` must be \"text\", \"json_object\" or \"json_schema\"",
            )),
        }
    }

    /// Whether the request mentions tools at all (for endpoints that have none).
    pub fn mentions_tools(&self) -> bool {
        is_set(&self.tools) || is_set(&self.tool_choice)
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options.as_ref().is_some_and(|o| o.include_usage)
    }
}

impl ChatRequest {
    /// Variables for the chat template besides the conversation: the reasoning switches,
    /// under the names templates commonly read.
    ///
    /// * `default_effort`: the level for requests that say nothing about reasoning, and
    ///   for those that only turn it on.
    pub fn template_variables(&self, default_effort: Option<&str>) -> Result<serde_json::Map<String, Value>, ApiError> {
        let mut variables = self.chat_template_kwargs.clone().unwrap_or_default();
        let effort = self.reasoning_effort.as_deref().map(str::trim);
        let off = matches!(effort, Some("none" | "off"));
        if effort == Some("") {
            return Err(ApiError::invalid("`reasoning_effort` must not be empty"));
        }
        if off && self.enable_thinking == Some(true) {
            return Err(ApiError::invalid(
                "`enable_thinking` is true but `reasoning_effort` turns reasoning off",
            ));
        }
        match (effort, self.enable_thinking) {
            (Some(_), _) if off => {
                variables.insert("enable_thinking".into(), false.into());
            }
            (Some(level), _) => {
                variables.insert("enable_thinking".into(), true.into());
                variables.insert("reasoning_effort".into(), level.into());
            }
            (None, Some(enabled)) => {
                variables.insert("enable_thinking".into(), enabled.into());
            }
            (None, None) => {}
        }
        // The server's default gives way to everything the request says, also where it
        // sets the template's variables itself.
        let stated = effort.is_some()
            || self.enable_thinking == Some(false)
            || ["enable_thinking", "reasoning_effort"].iter().any(|k| self.chat_template_kwargs.as_ref().is_some_and(|v| v.contains_key(*k)));
        match default_effort.map(str::trim) {
            Some(level) if !stated && matches!(level, "none" | "off") => {
                variables.entry("enable_thinking").or_insert(false.into());
            }
            Some(level) if !stated && !level.is_empty() => {
                variables.insert("enable_thinking".into(), true.into());
                variables.insert("reasoning_effort".into(), level.into());
            }
            _ => {}
        }
        Ok(variables)
    }

    /// The conversation as plain role/text messages.
    pub fn messages(&self) -> Result<Vec<ChatMessage>, ApiError> {
        if self.messages.is_empty() {
            return Err(ApiError::invalid("`messages` must not be empty"));
        }
        self.messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let content = match &m.content {
                    None => String::new(),
                    Some(Content::Text(t)) => t.clone(),
                    Some(Content::Parts(parts)) => {
                        let mut text = String::new();
                        for part in parts {
                            match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                                (Some("text"), Some(t)) => text.push_str(t),
                                (ty, _) => {
                                    return Err(ApiError::invalid(format!(
                                        "messages[{i}]: content parts of type `{}` are not supported (text only)",
                                        ty.unwrap_or("?")
                                    )));
                                }
                            }
                        }
                        text
                    }
                };
                let mut tool_calls = Vec::new();
                for (j, call) in m.tool_calls.iter().flatten().enumerate() {
                    tool_calls.push(
                        request_tool_call(call)
                            .map_err(|e| ApiError::invalid(format!("messages[{i}].tool_calls[{j}]: {e}")))?,
                    );
                }
                if !tool_calls.is_empty() && m.role != "assistant" {
                    return Err(ApiError::invalid(format!(
                        "messages[{i}]: only assistant messages can have `tool_calls`"
                    )));
                }
                Ok(ChatMessage {
                    role: m.role.clone(),
                    content,
                    tool_calls,
                    tool_call_id: m.tool_call_id.clone(),
                    name: m.name.clone(),
                    reasoning: m.reasoning_content.clone().or_else(|| m.reasoning.clone()),
                })
            })
            .collect()
    }
}

/// A tool call as clients send it back: `{"id", "type": "function", "function": {"name",
/// "arguments": "<JSON text>"}}`.
fn request_tool_call(call: &Value) -> Result<ToolCall, String> {
    let function = call.get("function").ok_or("`function` is required")?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or("`function.name` is required")?;
    let arguments = match function.get("arguments") {
        None | Some(Value::Null) => Value::Object(Default::default()),
        Some(Value::String(text)) if text.trim().is_empty() => Value::Object(Default::default()),
        Some(Value::String(text)) => {
            serde_json::from_str(text).map_err(|e| format!("`function.arguments` is not valid JSON: {e}"))?
        }
        Some(object @ Value::Object(_)) => object.clone(),
        Some(_) => return Err("`function.arguments` must be a JSON string".into()),
    };
    Ok(ToolCall {
        id: call.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
        name: name.to_string(),
        arguments,
    })
}

/// Tool calls in the shape of a response (`index` only in streamed chunks).
fn response_tool_calls(calls: &[ToolCall], with_index: bool) -> Value {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut call = serde_json::Map::new();
            if with_index {
                call.insert("index".into(), i.into());
            }
            call.insert("id".into(), c.id.clone().into());
            call.insert("type".into(), "function".into());
            call.insert(
                "function".into(),
                serde_json::json!({ "name": c.name, "arguments": c.arguments.to_string() }),
            );
            Value::Object(call)
        })
        .collect()
}

impl CompletionRequest {
    pub fn prompt(&self) -> Result<&str, ApiError> {
        match &self.prompt {
            Prompt::One(p) => Ok(p),
            Prompt::Many(v) if v.len() == 1 => Ok(&v[0]),
            Prompt::Many(_) => Err(ApiError::invalid("exactly one prompt per request is supported")),
        }
    }
}

/// `finish_reason` for a completed generation.
pub fn finish_reason(reason: StopReason) -> &'static str {
    match reason {
        StopReason::EndToken | StopReason::StopString | StopReason::Cancelled => "stop",
        StopReason::MaxTokens | StopReason::ContextFull => "length",
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptDetails,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct PromptDetails {
    /// Prompt tokens served from the KV cache of the previous request.
    pub cached_tokens: usize,
}

impl Usage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: PromptDetails { cached_tokens },
        }
    }
}

/// How long the server took, in the shape llama.cpp reports it, which clients read to show
/// speeds as the server measured them. Sent next to `usage` and in the chunk that ends a
/// stream.
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Timings {
    /// Prompt tokens taken from the KV cache.
    pub cache_n: usize,
    /// Prompt tokens that were evaluated.
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub prompt_per_token_ms: f64,
    pub prompt_per_second: f64,
    /// Tokens of the reply.
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub predicted_per_token_ms: f64,
    pub predicted_per_second: f64,
    /// The slot that served the request (with several).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id_slot: Option<usize>,
    /// Planned parallel decoding: the parts written side by side, their tokens, and the
    /// time and speed of that phase alone. Absent for an answer without a plan.
    #[serde(skip_serializing_if = "is_zero")]
    pub parallel_parts: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub parallel_n: usize,
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub parallel_ms: f64,
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub parallel_per_second: f64,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

fn is_zero_f64(n: &f64) -> bool {
    *n == 0.0
}

impl Timings {
    pub fn new(usage: Usage, prompt_time: Duration, generate_time: Duration) -> Self {
        let cache_n = usage.prompt_tokens_details.cached_tokens;
        let prompt_n = usage.prompt_tokens.saturating_sub(cache_n);
        let predicted_n = usage.completion_tokens;
        let (prompt_ms, predicted_ms) = (
            prompt_time.as_secs_f64() * 1e3,
            generate_time.as_secs_f64() * 1e3,
        );
        // Rates of nothing, or over no time, are 0: JSON has no other number for them.
        let ratio = |a: f64, b: f64| if a > 0.0 && b > 0.0 { a / b } else { 0.0 };
        Self {
            cache_n,
            prompt_n,
            prompt_ms,
            prompt_per_token_ms: ratio(prompt_ms, prompt_n as f64),
            prompt_per_second: ratio(prompt_n as f64 * 1e3, prompt_ms),
            predicted_n,
            predicted_ms,
            predicted_per_token_ms: ratio(predicted_ms, predicted_n as f64),
            predicted_per_second: ratio(predicted_n as f64 * 1e3, predicted_ms),
            id_slot: None,
            parallel_parts: 0,
            parallel_n: 0,
            parallel_ms: 0.0,
            parallel_per_second: 0.0,
        }
    }

    /// With the slot that served the request.
    pub fn slot(self, id_slot: Option<usize>) -> Self {
        Self { id_slot, ..self }
    }

    /// With the phase of planned parallel decoding: `parts` written side by side, `n`
    /// tokens in `time`.
    pub fn parallel(self, parts: usize, n: usize, time: Duration) -> Self {
        if parts == 0 {
            return self;
        }
        let ms = time.as_secs_f64() * 1e3;
        Self {
            parallel_parts: parts,
            parallel_n: n,
            parallel_ms: ms,
            parallel_per_second: if n > 0 && ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 },
            ..self
        }
    }

    /// `response` with these timings as its `timings` field.
    pub fn attach(self, mut response: Value) -> Value {
        if let Some(object) = response.as_object_mut() {
            object.insert(
                "timings".into(),
                serde_json::to_value(self).expect("timings serialize"),
            );
        }
        response
    }
}

/// Which endpoint a response is for; decides the JSON shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Chat,
    Completion,
}

/// Identity fields repeated in every response object of one request.
#[derive(Debug, Clone)]
pub struct ResponseMeta {
    pub endpoint: Endpoint,
    pub id: String,
    pub created: u64,
    pub model: String,
}

impl ResponseMeta {
    fn base(&self, object: &str) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        m.insert("id".into(), self.id.clone().into());
        m.insert("object".into(), object.into());
        m.insert("created".into(), self.created.into());
        m.insert("model".into(), self.model.clone().into());
        m
    }

    /// The complete (non-streaming) response. `reasoning` and `calls` only apply to chat.
    pub fn full(&self, text: &str, reasoning: &str, calls: &[ToolCall], finish: &str, usage: Usage) -> Value {
        let (object, choice) = match self.endpoint {
            Endpoint::Chat => {
                let mut message = serde_json::Map::new();
                message.insert("role".into(), "assistant".into());
                // As in the OpenAI API, a message that only calls tools has no content.
                let content = if text.is_empty() && !calls.is_empty() { Value::Null } else { text.into() };
                message.insert("content".into(), content);
                if !reasoning.is_empty() {
                    message.insert("reasoning_content".into(), reasoning.into());
                }
                if !calls.is_empty() {
                    message.insert("tool_calls".into(), response_tool_calls(calls, false));
                }
                (
                    "chat.completion",
                    serde_json::json!({
                        "index": 0,
                        "message": message,
                        "logprobs": null,
                        "finish_reason": finish,
                    }),
                )
            }
            Endpoint::Completion => (
                "text_completion",
                serde_json::json!({ "index": 0, "text": text, "logprobs": null, "finish_reason": finish }),
            ),
        };
        let mut m = self.base(object);
        m.insert("choices".into(), Value::Array(vec![choice]));
        m.insert("usage".into(), serde_json::to_value(usage).expect("usage serializes"));
        Value::Object(m)
    }

    fn chunk(&self, choices: Vec<Value>, usage: Option<Usage>) -> Value {
        let mut m = self.base(match self.endpoint {
            Endpoint::Chat => "chat.completion.chunk",
            Endpoint::Completion => "text_completion",
        });
        m.insert("choices".into(), Value::Array(choices));
        if let Some(u) = usage {
            m.insert("usage".into(), serde_json::to_value(u).expect("usage serializes"));
        }
        Value::Object(m)
    }

    /// First chunk of a chat stream: announces the assistant role.
    pub fn role_chunk(&self) -> Option<Value> {
        (self.endpoint == Endpoint::Chat).then(|| {
            self.chunk(
                vec![serde_json::json!({
                    "index": 0,
                    "delta": { "role": "assistant", "content": "" },
                    "finish_reason": null,
                })],
                None,
            )
        })
    }

    pub fn text_chunk(&self, text: &str) -> Value {
        let choice = match self.endpoint {
            Endpoint::Chat => serde_json::json!({ "index": 0, "delta": { "content": text }, "finish_reason": null }),
            Endpoint::Completion => serde_json::json!({ "index": 0, "text": text, "finish_reason": null }),
        };
        self.chunk(vec![choice], None)
    }

    /// A piece of the model's reasoning (chat only).
    pub fn reasoning_chunk(&self, text: &str) -> Value {
        let choice = serde_json::json!({ "index": 0, "delta": { "reasoning_content": text }, "finish_reason": null });
        self.chunk(vec![choice], None)
    }

    /// Chunk announcing tool calls, each complete with its arguments.
    pub fn tool_calls_chunk(&self, calls: &[ToolCall]) -> Value {
        self.chunk(
            vec![serde_json::json!({
                "index": 0,
                "delta": { "tool_calls": response_tool_calls(calls, true) },
                "finish_reason": null,
            })],
            None,
        )
    }

    /// Chunk with pieces of tool calls as they are written, as OpenAI streams them: a
    /// call's first piece carries its `id` (from `id`, by the call's index) and name, and
    /// the `arguments` of its pieces join up to the call's arguments.
    pub fn call_deltas_chunk(&self, deltas: &[CallDelta], id: impl Fn(usize) -> String) -> Value {
        let calls = deltas
            .iter()
            .map(|d| {
                let mut call = serde_json::Map::new();
                call.insert("index".into(), d.index.into());
                let mut function = serde_json::Map::new();
                if let Some(name) = &d.name {
                    call.insert("id".into(), id(d.index).into());
                    call.insert("type".into(), "function".into());
                    function.insert("name".into(), name.clone().into());
                }
                function.insert("arguments".into(), d.arguments.clone().into());
                call.insert("function".into(), Value::Object(function));
                Value::Object(call)
            })
            .collect();
        self.chunk(
            vec![serde_json::json!({ "index": 0, "delta": { "tool_calls": Value::Array(calls) }, "finish_reason": null })],
            None,
        )
    }

    pub fn finish_chunk(&self, finish: &str) -> Value {
        let choice = match self.endpoint {
            Endpoint::Chat => serde_json::json!({ "index": 0, "delta": {}, "finish_reason": finish }),
            Endpoint::Completion => serde_json::json!({ "index": 0, "text": "", "finish_reason": finish }),
        };
        self.chunk(vec![choice], None)
    }

    /// Final chunk carrying only usage (sent when `stream_options.include_usage` is set).
    pub fn usage_chunk(&self, usage: Usage) -> Value {
        self.chunk(Vec::new(), Some(usage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(json: &str) -> ChatRequest {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn parses_a_typical_chat_request() {
        let r = chat(
            r#"{"model":"x","messages":[{"role":"system","content":"s"},
                {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],
                "temperature":0,"max_tokens":7,"stop":"END","stream":true,
                "stream_options":{"include_usage":true},"user":"ignored","seed":5}"#,
        );
        assert_eq!(
            r.messages().unwrap(),
            [ChatMessage::new("system", "s"), ChatMessage::new("user", "ab")]
        );
        let p = r.options.generate_params(100, 9).unwrap();
        assert_eq!((p.max_tokens, p.sampler.temperature, p.sampler.seed), (7, 0.0, 5));
        assert_eq!(p.stop, ["END"]);
        assert!(r.options.stream && r.options.include_usage());
    }

    #[test]
    fn reasoning_switches_become_template_variables() {
        let vars = |extra: &str| {
            chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#)).template_variables(None)
        };
        assert!(vars("").unwrap().is_empty());
        let high = vars(r#","reasoning_effort":"high","chat_template_kwargs":{"preserve_thinking":false}"#).unwrap();
        assert_eq!(Value::Object(high), serde_json::json!({"enable_thinking": true, "reasoning_effort": "high", "preserve_thinking": false}));
        for off in [r#","reasoning_effort":"none""#, r#","reasoning_effort":"off","enable_thinking":false"#, r#","enable_thinking":false"#] {
            assert_eq!(Value::Object(vars(off).unwrap()), serde_json::json!({"enable_thinking": false}), "{off}");
        }
        assert!(vars(r#","reasoning_effort":"none","enable_thinking":true"#).is_err());
        assert!(vars(r#","reasoning_effort":"""#).is_err());

        // The server's default applies where the request leaves reasoning open.
        let with = |extra: &str, default: &str| {
            let r = chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#));
            Value::Object(r.template_variables(Some(default)).unwrap())
        };
        let low = serde_json::json!({"enable_thinking": true, "reasoning_effort": "low"});
        assert_eq!(with("", "low"), low);
        assert_eq!(with(r#","enable_thinking":true"#, "low"), low);
        assert_eq!(with("", "none"), serde_json::json!({"enable_thinking": false}));
        assert_eq!(with(r#","enable_thinking":true"#, "off"), serde_json::json!({"enable_thinking": true}));
        assert_eq!(with(r#","enable_thinking":false"#, "low"), serde_json::json!({"enable_thinking": false}));
        assert_eq!(with(r#","reasoning_effort":"high""#, "low"), serde_json::json!({"enable_thinking": true, "reasoning_effort": "high"}));
        assert_eq!(with(r#","reasoning_effort":"none""#, "low"), serde_json::json!({"enable_thinking": false}));
        assert_eq!(with(r#","chat_template_kwargs":{"enable_thinking":false}"#, "low"), serde_json::json!({"enable_thinking": false}));

        let r = chat(r#"{"messages":[{"role":"assistant","content":"4","reasoning_content":"2+2"}]}"#);
        assert_eq!(r.messages().unwrap()[0].reasoning.as_deref(), Some("2+2"));
    }

    #[test]
    fn defaults_and_limits() {
        let r = chat(r#"{"messages":[{"role":"user","content":"x"}]}"#);
        let p = r.options.generate_params(50, 9).unwrap();
        assert_eq!((p.max_tokens, p.sampler.seed), (50, 9));
        assert!(!r.options.stream && !r.options.include_usage());

        // max_completion_tokens wins over max_tokens and is capped by the context.
        let r = chat(r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":5,"max_completion_tokens":9000,"seed":-1,"stop":["a","b"]}"#);
        let p = r.options.generate_params(50, 9).unwrap();
        assert_eq!((p.max_tokens, p.sampler.seed, p.stop.len()), (50, 9, 2));
    }

    #[test]
    fn unsupported_features_are_refused_not_ignored() {
        for extra in [
            r#""n":2"#,
            r#""logprobs":true"#,
            r#""presence_penalty":0.5"#,
            r#""temperature":-1"#,
            r#""top_p":1.5"#,
        ] {
            let r = chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{extra}}}"#));
            let err = r.options.generate_params(10, 0).unwrap_err();
            assert_eq!(err.status, 400, "{extra}");
        }
        // Harmless spellings of "off" are accepted.
        for extra in [r#""tools":[]"#, r#""n":1"#, r#""logprobs":false"#, r#""response_format":{"type":"text"}"#, r#""tool_choice":"none""#, r#""presence_penalty":0"#] {
            let r = chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{extra}}}"#));
            assert!(r.options.generate_params(10, 0).is_ok(), "{extra}");
        }
    }

    #[test]
    fn bad_messages_are_rejected() {
        assert!(chat(r#"{"messages":[]}"#).messages().is_err());
        let r = chat(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#);
        assert!(r.messages().unwrap_err().message.contains("image_url"));
        assert!(serde_json::from_str::<ChatRequest>(r#"{"messages":"hi"}"#).is_err());
        // A missing content (e.g. an assistant turn) is an empty string.
        assert_eq!(chat(r#"{"messages":[{"role":"assistant"}]}"#).messages().unwrap()[0].content, "");
    }

    #[test]
    fn tools_and_tool_choice() {
        let with = |extra: &str| chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{extra}}}"#));
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{}}}"#;
        let tools = |extra: &str| with(extra).options.tools();
        assert_eq!(tools(&format!(r#""tools":[{tool}]"#)).unwrap().1, ToolChoice::Auto);
        assert_eq!(tools(&format!(r#""tools":[{tool}],"tool_choice":"auto""#)).unwrap().0.len(), 1);
        assert!(tools(&format!(r#""tools":[{tool}],"tool_choice":"none""#)).unwrap().0.is_empty());
        assert!(tools(r#""tools":[]"#).unwrap().0.is_empty());
        assert!(tools(r#""n":1"#).unwrap().0.is_empty());
        assert_eq!(tools(&format!(r#""tools":[{tool}],"tool_choice":"required""#)).unwrap().1, ToolChoice::Required);
        assert_eq!(
            tools(&format!(r#""tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"f"}}}}"#)).unwrap().1,
            ToolChoice::Function("f".into())
        );
        for bad in [
            format!(r#""tools":[{tool}],"tool_choice":"always""#),
            format!(r#""tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"g"}}}}"#),
            format!(r#""tools":[{tool}],"tool_choice":{{"name":"f"}}"#),
            r#""tool_choice":"required""#.to_string(),
            format!(r#""tools":[{tool},{tool}]"#),
            r#""tools":[{"type":"function"}]"#.to_string(),
            r#""tools":[{"type":"web_search"}]"#.to_string(),
            r#""tools":"f""#.to_string(),
        ] {
            assert_eq!(tools(&bad).unwrap_err().status, 400, "{bad}");
        }
    }

    #[test]
    fn response_formats() {
        let with = |format: &str| {
            chat(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"response_format":{format}}}"#))
                .options
                .response_grammar()
        };
        assert!(with(r#"{"type":"text"}"#).unwrap().is_none());
        assert!(with("null").unwrap().is_none());
        assert!(with(r#"{"type":"json_object"}"#).unwrap().is_some());
        assert!(with(r#"{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object"}}}"#).unwrap().is_some());
        for bad in [r#"{"type":"json_schema"}"#, r#"{"type":"json_schema","json_schema":{"name":"n"}}"#, r#"{"type":"xml"}"#, r#"{}"#] {
            assert_eq!(with(bad).unwrap_err().status, 400, "{bad}");
        }
    }

    #[test]
    fn tool_messages_round_trip() {
        let r = chat(
            r#"{"messages":[{"role":"user","content":"x"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
                  "function":{"name":"f","arguments":"{\"a\": 1}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"42"}]}"#,
        );
        let m = r.messages().unwrap();
        assert_eq!(m[1].content, "");
        assert_eq!(
            m[1].tool_calls,
            [ToolCall { id: "call_1".into(), name: "f".into(), arguments: serde_json::json!({"a": 1}) }]
        );
        assert_eq!((m[2].role.as_str(), m[2].tool_call_id.as_deref()), ("tool", Some("call_1")));

        for bad in [
            r#"{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{not json"}}]}"#,
            r#"{"role":"assistant","tool_calls":[{"function":{"arguments":"{}"}}]}"#,
            r#"{"role":"user","content":"x","tool_calls":[{"function":{"name":"f"}}]}"#,
        ] {
            assert!(chat(&format!(r#"{{"messages":[{bad}]}}"#)).messages().is_err(), "{bad}");
        }

        let meta = ResponseMeta { endpoint: Endpoint::Chat, id: "c".into(), created: 1, model: "m".into() };
        let calls = [ToolCall { id: "call_9".into(), name: "f".into(), arguments: serde_json::json!({"a": 1}) }];
        let full = meta.full("", "", &calls, "tool_calls", Usage::new(1, 1, 0));
        let message = &full["choices"][0]["message"];
        assert!(message["content"].is_null());
        assert_eq!(message["tool_calls"][0]["id"], "call_9");
        assert_eq!(message["tool_calls"][0]["function"]["arguments"], r#"{"a":1}"#);
        assert!(message["tool_calls"][0].get("index").is_none());
        let chunk = meta.tool_calls_chunk(&calls);
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "f");

        // Pieces: the first of a call has its id and name, later ones only arguments.
        let deltas = [
            CallDelta { index: 0, name: None, arguments: "1}".into() },
            CallDelta { index: 1, name: Some("g".into()), arguments: "{".into() },
        ];
        let chunk = meta.call_deltas_chunk(&deltas, |i| format!("call_{i}"));
        let calls = &chunk["choices"][0]["delta"]["tool_calls"];
        assert_eq!(calls[0], serde_json::json!({"index": 0, "function": {"arguments": "1}"}}));
        assert_eq!(
            calls[1],
            serde_json::json!({"index": 1, "id": "call_1", "type": "function", "function": {"name": "g", "arguments": "{"}})
        );
    }

    #[test]
    fn completion_prompt_forms() {
        let one: CompletionRequest = serde_json::from_str(r#"{"prompt":"a"}"#).unwrap();
        assert_eq!(one.prompt().unwrap(), "a");
        let list: CompletionRequest = serde_json::from_str(r#"{"prompt":["a"]}"#).unwrap();
        assert_eq!(list.prompt().unwrap(), "a");
        let many: CompletionRequest = serde_json::from_str(r#"{"prompt":["a","b"]}"#).unwrap();
        assert!(many.prompt().is_err());
    }

    #[test]
    fn response_shapes() {
        let meta = ResponseMeta {
            endpoint: Endpoint::Chat,
            id: "chatcmpl-1".into(),
            created: 5,
            model: "m".into(),
        };
        let full = meta.full("hi", "", &[], "stop", Usage::new(3, 2, 1));
        assert!(full["choices"][0]["message"].get("reasoning_content").is_none());
        let thought = meta.full("hi", "hm", &[], "stop", Usage::new(3, 2, 1));
        assert_eq!(thought["choices"][0]["message"]["reasoning_content"], "hm");
        assert_eq!(meta.reasoning_chunk("x")["choices"][0]["delta"]["reasoning_content"], "x");
        assert_eq!(full["object"], "chat.completion");
        assert_eq!(full["choices"][0]["message"]["content"], "hi");
        assert_eq!(full["usage"]["total_tokens"], 5);
        assert_eq!(full["usage"]["prompt_tokens_details"]["cached_tokens"], 1);
        assert_eq!(meta.role_chunk().unwrap()["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(meta.text_chunk("x")["choices"][0]["delta"]["content"], "x");
        assert_eq!(meta.finish_chunk("length")["choices"][0]["finish_reason"], "length");
        let usage = meta.usage_chunk(Usage::new(1, 1, 0));
        assert_eq!(usage["choices"].as_array().unwrap().len(), 0);
        assert_eq!(usage["object"], "chat.completion.chunk");

        let timings = Timings::new(
            Usage::new(10, 20, 4),
            Duration::from_millis(30),
            Duration::from_millis(500),
        );
        let last = timings.attach(meta.finish_chunk("stop"));
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            last["timings"],
            serde_json::json!({
                "cache_n": 4, "prompt_n": 6, "prompt_ms": 30.0, "prompt_per_token_ms": 5.0, "prompt_per_second": 200.0,
                "predicted_n": 20, "predicted_ms": 500.0, "predicted_per_token_ms": 25.0, "predicted_per_second": 40.0,
            })
        );
        // Nothing evaluated, nothing written: the rates are 0, not NaN.
        let idle = Timings::new(Usage::new(4, 0, 4), Duration::ZERO, Duration::ZERO);
        assert_eq!(
            (
                idle.prompt_per_second,
                idle.predicted_per_second,
                idle.predicted_per_token_ms
            ),
            (0.0, 0.0, 0.0)
        );

        let meta = ResponseMeta {
            endpoint: Endpoint::Completion,
            ..meta
        };
        assert!(meta.role_chunk().is_none());
        assert_eq!(meta.full("t", "", &[], "stop", Usage::new(1, 1, 0))["choices"][0]["text"], "t");
        assert_eq!(meta.text_chunk("x")["choices"][0]["text"], "x");
    }
}

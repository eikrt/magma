//! OpenAI-compatible request and response types.

use magma::sampler::SamplerParams;
use magma::session::{GenerateParams, StopReason};
use magma::template::ChatMessage;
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
    #[serde(flatten)]
    pub options: CommonOptions,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RequestMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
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
            ("tools", is_set(&self.tools)),
            ("tool_choice", matches!(&self.tool_choice, Some(Value::String(s)) if s != "none" && s != "auto") || matches!(&self.tool_choice, Some(Value::Object(_)))),
            ("functions", is_set(&self.functions)),
            ("logprobs", is_set(&self.logprobs)),
            ("top_logprobs", is_set(&self.top_logprobs)),
            ("logit_bias", is_set(&self.logit_bias)),
            ("n > 1", self.n.is_some_and(|n| n != 1)),
            ("frequency_penalty", self.frequency_penalty.is_some_and(|p| p != 0.0)),
            ("presence_penalty", self.presence_penalty.is_some_and(|p| p != 0.0)),
            (
                "response_format other than text",
                self.response_format
                    .as_ref()
                    .and_then(|f| f.get("type"))
                    .is_some_and(|t| t != "text"),
            ),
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
        })
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options.as_ref().is_some_and(|o| o.include_usage)
    }
}

impl ChatRequest {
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
                Ok(ChatMessage::new(m.role.clone(), content))
            })
            .collect()
    }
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

    /// The complete (non-streaming) response.
    pub fn full(&self, text: &str, finish: &str, usage: Usage) -> Value {
        let (object, choice) = match self.endpoint {
            Endpoint::Chat => (
                "chat.completion",
                serde_json::json!({
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "logprobs": null,
                    "finish_reason": finish,
                }),
            ),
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
            r#""tools":[{"type":"function"}]"#,
            r#""n":2"#,
            r#""logprobs":true"#,
            r#""response_format":{"type":"json_object"}"#,
            r#""presence_penalty":0.5"#,
            r#""temperature":-1"#,
            r#""top_p":1.5"#,
            r#""tool_choice":"required""#,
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
        let full = meta.full("hi", "stop", Usage::new(3, 2, 1));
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

        let meta = ResponseMeta {
            endpoint: Endpoint::Completion,
            ..meta
        };
        assert!(meta.role_chunk().is_none());
        assert_eq!(meta.full("t", "stop", Usage::new(1, 1, 0))["choices"][0]["text"], "t");
        assert_eq!(meta.text_chunk("x")["choices"][0]["text"], "x");
    }
}

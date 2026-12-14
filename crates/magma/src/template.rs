//! Chat prompt construction from the model's Jinja chat template.

use minijinja::Environment;
use serde_json::{Map, Value, json};

use crate::error::{Error, Result};
use crate::tokenizer::{TokenId, Tokenizer};
use crate::tools::{CallStyle, ToolCall};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Tool calls made by the assistant in this message.
    pub tool_calls: Vec<ToolCall>,
    /// For a tool's result: the call it answers.
    pub tool_call_id: Option<String>,
    /// For a tool's result: the tool's name, if the client gave it.
    pub name: Option<String>,
    /// The assistant's reasoning before this message, if the client sent it back.
    pub reasoning: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }

    fn involves_tools(&self) -> bool {
        !self.tool_calls.is_empty() || self.role == "tool"
    }
}

/// How a chat template takes tool definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSupport {
    /// The template has no notion of tools.
    None,
    /// The template reads a `tools` variable and renders tool calls and results itself
    /// (Qwen, Llama 3, most recent models).
    Native,
    /// The template reads the definitions, as a JSON string, from a `tools` field of the
    /// system message, and treats all messages alike (Phi-4). Calls are written into the
    /// assistant's content in the model's `<|tool_call|>` notation.
    SystemField,
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    tools: ToolSupport,
    call_style: Option<CallStyle>,
}

const NAME: &str = "chat";

/// Hugging Face templates may wrap what the assistant writes in `{% generation %}` ...
/// `{% endgeneration %}`, a statement of its own that only marks the text for training
/// masks. Turn the pair into a block that always renders, keeping the tags' whitespace
/// control.
fn without_generation_blocks(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        let (before, tag) = rest.split_at(at + 2);
        out.push_str(before);
        let body = tag.trim_start_matches(['-', '+']);
        let word = body.trim_start();
        let name_len = word.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(word.len());
        let replacement = match &word[..name_len] {
            "generation" => "if true",
            "endgeneration" => "endif",
            _ => {
                rest = tag;
                continue;
            }
        };
        // Up to the statement's name, then its replacement.
        out.push_str(&tag[..tag.len() - word.len()]);
        out.push_str(replacement);
        rest = &word[name_len..];
    }
    out.push_str(rest);
    out
}
/// System prompt used with [`ToolSupport::SystemField`] when the conversation has none.
const DEFAULT_TOOL_SYSTEM_PROMPT: &str = "You are a helpful assistant with some tools.";

impl ChatTemplate {
    /// Compile `source`. `bos` and `eos` are the texts the template sees as `bos_token` and
    /// `eos_token`.
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self> {
        let mut env = Environment::new();
        // Hugging Face renders chat templates with these whitespace settings.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        // Templates are written for Python's Jinja and call str/list/dict methods.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
        });
        // Like Python's json.dumps, which the models saw during training.
        env.add_filter(
            "tojson",
            |value: minijinja::Value, kwargs: minijinja::value::Kwargs| -> std::result::Result<String, minijinja::Error> {
                let indent: Option<usize> = kwargs.get("indent")?;
                kwargs.assert_all_used()?;
                let value = serde_json::to_value(&value).map_err(|e| {
                    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, format!("tojson: {e}"))
                })?;
                Ok(python_json(&value, indent))
            },
        );
        let source = &without_generation_blocks(source);
        env.add_template_owned(NAME, source.to_string())
            .map_err(|e| Error::Tokenizer(format!("the model's chat template does not compile: {e}")))?;
        let tools = if source.contains("message['tools']") || source.contains("message.tools") {
            ToolSupport::SystemField
        } else if source.contains("tools") {
            ToolSupport::Native
        } else {
            ToolSupport::None
        };
        // The notation the template teaches the model, recognised by its tell-tale text.
        let call_style = match tools {
            ToolSupport::None => None,
            ToolSupport::SystemField => Some(CallStyle::PHI),
            // Calls written with tags instead of JSON (Qwen 3.5, Qwen 4): recognised when
            // they are made, but there is no grammar for them.
            ToolSupport::Native if source.contains("<function=") => None,
            ToolSupport::Native if source.contains("<tool_call>") => Some(CallStyle::HERMES),
            ToolSupport::Native if source.contains("python_tag") || source.contains("\"parameters\"") => {
                Some(CallStyle::LLAMA3)
            }
            ToolSupport::Native => None,
        };
        Ok(Self {
            env,
            bos: bos.to_string(),
            eos: eos.to_string(),
            tools,
            call_style,
        })
    }

    /// The template stored in the model, if it has one.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Option<Self>> {
        let Some(source) = tokenizer.chat_template() else {
            return Ok(None);
        };
        let text = |id: Option<TokenId>| id.and_then(|id| tokenizer.token_text(id)).unwrap_or("");
        Self::new(source, text(tokenizer.bos()), text(tokenizer.eos())).map(Some)
    }

    pub fn tool_support(&self) -> ToolSupport {
        self.tools
    }

    /// How the model writes tool calls, if the template uses a notation known here. Without
    /// it calls are still recognised, but cannot be constrained or forced.
    pub fn call_style(&self) -> Option<CallStyle> {
        self.call_style
    }

    /// Render a conversation. With `add_generation_prompt` the result ends where the
    /// assistant's reply begins.
    ///
    /// `tools` are the tool definitions on offer, in OpenAI form
    /// (`{"type": "function", "function": {"name", "description", "parameters"}}`).
    ///
    /// The rendered text is meant to be tokenized with special-token parsing enabled, as the
    /// template writes control tokens out as text. That also means control tokens spelled out
    /// inside message contents are honoured, which is how other GGUF runtimes behave too.
    pub fn render(&self, messages: &[ChatMessage], tools: &[Value], add_generation_prompt: bool) -> Result<String> {
        self.render_with(messages, tools, add_generation_prompt, &Map::new())
    }

    /// [`ChatTemplate::render`] with additional template variables, such as the switches
    /// some templates have for reasoning (`enable_thinking`, `reasoning_effort`).
    pub fn render_with(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        add_generation_prompt: bool,
        variables: &Map<String, Value>,
    ) -> Result<String> {
        let uses_tools = !tools.is_empty() || messages.iter().any(ChatMessage::involves_tools);
        let mut context = variables.clone();
        let rendered: Vec<Value> = match (self.tools, uses_tools) {
            (ToolSupport::None, true) => {
                return Err(Error::InvalidInput(
                    "this model's chat template does not support tools".into(),
                ));
            }
            (ToolSupport::SystemField, true) => system_field_messages(messages, tools),
            _ => {
                // Only defined when there are tools: templates distinguish "no tools" by
                // the variable being undefined or none.
                if !tools.is_empty() {
                    context.insert("tools".into(), Value::Array(tools.to_vec()));
                }
                messages.iter().map(native_message).collect()
            }
        };
        context.insert("messages".into(), Value::Array(rendered));
        context.insert("add_generation_prompt".into(), add_generation_prompt.into());
        context.insert("bos_token".into(), self.bos.clone().into());
        context.insert("eos_token".into(), self.eos.clone().into());

        let template = self.env.get_template(NAME).expect("template was added in `new`");
        template.render(Value::Object(context)).map_err(|e| {
            // Template-raised errors (unsupported roles, wrong alternation, ...) are the
            // caller's input problem.
            let detail = e.detail().map(str::to_string).unwrap_or_else(|| e.to_string());
            Error::InvalidInput(format!("chat template: {detail}"))
        })
    }
}

/// `value` as Python's `json.dumps(value, indent=indent, ensure_ascii=False)` writes it:
/// `", "` and `": "` separators on one line, or one item per line with `indent`.
pub fn python_json(value: &Value, indent: Option<usize>) -> String {
    fn write(v: &Value, indent: Option<usize>, depth: usize, out: &mut String) {
        let (open, close, len) = match v {
            Value::Array(a) => ('[', ']', a.len()),
            Value::Object(o) => ('{', '}', o.len()),
            scalar => return out.push_str(&scalar.to_string()),
        };
        out.push(open);
        let line = |out: &mut String, depth: usize| {
            if let Some(n) = indent {
                out.push('\n');
                out.extend(std::iter::repeat_n(' ', n * depth));
            }
        };
        let item = |i: usize, key: Option<&String>, v: &Value, out: &mut String| {
            if i > 0 {
                out.push_str(if indent.is_some() { "," } else { ", " });
            }
            line(out, depth + 1);
            if let Some(key) = key {
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
            }
            write(v, indent, depth + 1, out);
        };
        match v {
            Value::Array(a) => a.iter().enumerate().for_each(|(i, v)| item(i, None, v, out)),
            Value::Object(o) => o.iter().enumerate().for_each(|(i, (k, v))| item(i, Some(k), v, out)),
            _ => unreachable!(),
        }
        if len > 0 {
            line(out, depth);
        }
        out.push(close);
    }
    let mut out = String::new();
    write(value, indent, 0, &mut out);
    out
}

/// A message as templates with their own tool handling expect it (the OpenAI shape, but with
/// call arguments as an object rather than a JSON string).
fn native_message(m: &ChatMessage) -> Value {
    let mut out = Map::new();
    out.insert("role".into(), m.role.clone().into());
    out.insert("content".into(), m.content.clone().into());
    if !m.tool_calls.is_empty() {
        let calls = m
            .tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments },
                })
            })
            .collect();
        out.insert("tool_calls".into(), Value::Array(calls));
    }
    if let Some(id) = &m.tool_call_id {
        out.insert("tool_call_id".into(), id.clone().into());
    }
    if let Some(name) = &m.name {
        out.insert("name".into(), name.clone().into());
    }
    if let Some(reasoning) = &m.reasoning {
        out.insert("reasoning_content".into(), reasoning.clone().into());
    }
    Value::Object(out)
}

/// Messages for [`ToolSupport::SystemField`] templates.
fn system_field_messages(messages: &[ChatMessage], tools: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = messages
        .iter()
        .map(|m| {
            let mut content = m.content.clone();
            if !m.tool_calls.is_empty() {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|c| json!({ "name": c.name, "arguments": c.arguments }))
                    .collect();
                content.push_str(&format!("<|tool_call|>{}<|/tool_call|>", python_json(&Value::Array(calls), None)));
            }
            json!({ "role": m.role, "content": content })
        })
        .collect();
    if !tools.is_empty() {
        // The bare function descriptions, without the OpenAI wrapper.
        let functions: Vec<Value> = tools.iter().map(|t| t.get("function").unwrap_or(t).clone()).collect();
        let listed = python_json(&Value::Array(functions), None);
        if messages.first().is_none_or(|m| m.role != "system") {
            out.insert(0, json!({ "role": "system", "content": DEFAULT_TOOL_SYSTEM_PROMPT }));
        }
        out[0]["tools"] = listed.into();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHI4: &str = "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}";

    #[test]
    fn generation_blocks_render_their_body() {
        let source = "{% for m in messages %}<{{ m.role }}>\n  {%- generation -%}\n  {{ m.content }}\n  {%- endgeneration %}\n{% endfor %}{# generation #}";
        let t = ChatTemplate::new(source, "", "").unwrap();
        let messages = [ChatMessage::new("assistant", "Hi"), ChatMessage::new("user", "generation")];
        assert_eq!(t.render(&messages, &[], false).unwrap(), "<assistant>Hi<user>generation");
        // Other statements, and text that merely mentions the word, are untouched.
        let plain = "{% if add_generation_prompt %}generation{% endif %}{%";
        assert_eq!(without_generation_blocks(plain), plain);
    }

    #[test]
    fn renders_phi4_template() {
        let t = ChatTemplate::new(PHI4, "<|endoftext|>", "<|end|>").unwrap();
        let messages = [ChatMessage::new("system", "Be brief."), ChatMessage::new("user", "Hi")];
        assert_eq!(
            t.render(&messages, &[], true).unwrap(),
            "<|system|>Be brief.<|end|><|user|>Hi<|end|><|assistant|>"
        );
        assert_eq!(t.render(&messages[1..], &[], false).unwrap(), "<|user|>Hi<|end|><|end|>");
    }

    #[test]
    fn python_methods_and_block_trimming_work() {
        let src = "{% for m in messages %}\n  {% if m.role.startswith('u') %}\nU: {{ m.content.strip() }}\n  {% endif %}\n{% endfor %}\n{{ bos_token }}";
        let t = ChatTemplate::new(src, "<s>", "</s>").unwrap();
        let out = t.render(&[ChatMessage::new("user", "  hi  ")], &[], true).unwrap();
        assert_eq!(out, "U: hi\n<s>");
    }

    fn weather_tool() -> Value {
        json!({ "type": "function", "function": {
            "name": "get_weather", "description": "Weather for a city",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } })
    }

    fn tool_conversation() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new("user", "Weather in Oslo?"),
            ChatMessage {
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "get_weather".into(),
                    arguments: json!({ "city": "Oslo" }),
                }],
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage {
                tool_call_id: Some("call_1".into()),
                ..ChatMessage::new("tool", "{\"temp\": 3}")
            },
        ]
    }

    #[test]
    fn phi4_tools_go_into_the_system_message() {
        let t = ChatTemplate::new(PHI4, "<|endoftext|>", "<|end|>").unwrap();
        assert_eq!(t.tool_support(), ToolSupport::SystemField);
        assert_eq!(t.call_style(), Some(CallStyle::PHI));
        let hermes = ChatTemplate::new("{% if tools %}<tool_call>{% endif %}", "", "").unwrap();
        assert_eq!(hermes.call_style(), Some(CallStyle::HERMES));
        let llama = ChatTemplate::new("{% if tools %}{\"name\": x, \"parameters\": y}{% endif %}", "", "").unwrap();
        assert_eq!(llama.call_style(), Some(CallStyle::LLAMA3));
        let out = t.render(&tool_conversation(), &[weather_tool()], true).unwrap();
        assert_eq!(
            out,
            "<|system|>You are a helpful assistant with some tools.<|tool|>[{\"name\": \"get_weather\", \
             \"description\": \"Weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": \
             {\"city\": {\"type\": \"string\"}}}}]<|/tool|><|end|><|user|>Weather in Oslo?<|end|>\
             <|assistant|><|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}]\
             <|/tool_call|><|end|><|tool|>{\"temp\": 3}<|end|><|assistant|>"
        );
        // An existing system message is kept and extended.
        let messages = [ChatMessage::new("system", "Be brief."), ChatMessage::new("user", "Hi")];
        let out = t.render(&messages, &[weather_tool()], true).unwrap();
        assert!(out.starts_with("<|system|>Be brief.<|tool|>[{\"name\": \"get_weather\""), "{out}");
    }

    #[test]
    fn native_templates_get_tools_and_structured_calls() {
        let src = "{% if tools %}TOOLS:{% for t in tools %}{{ t.function.name }};{% endfor %}\n{% endif %}\
                   {% for m in messages %}{{ m.role }}:{{ m.content }}\
                   {% if m.tool_calls %}{% for c in m.tool_calls %}CALL {{ c.function.name }} {{ c.function.arguments | tojson }}{% endfor %}{% endif %}\
                   {% if m.tool_call_id is defined %}(for {{ m.tool_call_id }}){% endif %}|{% endfor %}";
        let t = ChatTemplate::new(src, "", "").unwrap();
        assert_eq!(t.tool_support(), ToolSupport::Native);
        assert_eq!(t.call_style(), None);
        let out = t.render(&tool_conversation(), &[weather_tool()], true).unwrap();
        assert_eq!(
            out,
            "TOOLS:get_weather;user:Weather in Oslo?|assistant:CALL get_weather {\"city\": \"Oslo\"}|tool:{\"temp\": 3}(for call_1)|"
        );
        // Without tools the variable is undefined rather than empty.
        let t = ChatTemplate::new("{% if tools is defined %}yes{% else %}no{% endif %}", "", "").unwrap();
        assert_eq!(t.render(&[], &[], true).unwrap(), "no");
    }

    #[test]
    fn json_is_written_like_python() {
        let v = json!({ "a": [1, "x\"y", null], "b": {}, "c": { "d": true, "é": 1.5 } });
        assert_eq!(python_json(&v, None), r#"{"a": [1, "x\"y", null], "b": {}, "c": {"d": true, "é": 1.5}}"#);
        assert_eq!(
            python_json(&v, Some(2)),
            "{\n  \"a\": [\n    1,\n    \"x\\\"y\",\n    null\n  ],\n  \"b\": {},\n  \"c\": {\n    \"d\": true,\n    \"é\": 1.5\n  }\n}"
        );
        let t = ChatTemplate::new("{{ tools | tojson(indent=1) }}|{{ tools[0] | tojson }}", "", "").unwrap();
        let out = t.render(&[], &[json!({ "z": 1, "a": 2 })], true).unwrap();
        assert_eq!(out, "[\n {\n  \"z\": 1,\n  \"a\": 2\n }\n]|{\"z\": 1, \"a\": 2}");
    }

    #[test]
    fn templates_without_tool_support_refuse_tools() {
        let t = ChatTemplate::new("{% for m in messages %}{{ m.content }}{% endfor %}", "", "").unwrap();
        assert_eq!(t.tool_support(), ToolSupport::None);
        assert!(t.render(&[ChatMessage::new("user", "x")], &[weather_tool()], true).is_err());
        assert!(t.render(&tool_conversation(), &[], true).is_err());
        assert_eq!(t.render(&[ChatMessage::new("user", "x")], &[], true).unwrap(), "x");
    }

    #[test]
    fn template_errors_are_reported() {
        assert!(ChatTemplate::new("{% for %}", "", "").is_err());
        let t = ChatTemplate::new("{{ raise_exception('roles must alternate') }}", "", "").unwrap();
        let err = t.render(&[], &[], true).unwrap_err().to_string();
        assert!(err.contains("roles must alternate"), "{err}");
    }
}

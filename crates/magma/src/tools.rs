//! Tool (function) calls: recognising them in model output.
//!
//! Models announce a call in their own notation. The ones understood here:
//!
//! * `<|tool_call|>[{"name": ..., "arguments": {...}}]<|/tool_call|>` (Phi-4)
//! * `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, possibly repeated (Hermes,
//!   Qwen)
//! * `<tool_call><function=NAME><parameter=KEY>value</parameter>...</function></tool_call>`
//!   (Qwen 3.5, Qwen 4); recognised, but not constrained
//! * `<|python_tag|>{...}` or a reply that is nothing but a JSON object or array with
//!   `name` and `parameters`/`arguments` (Llama 3)
//!
//! Recognition is strict: output that does not parse, or that names a tool the caller did
//! not offer, is treated as ordinary text. Where the model's notation is known (see
//! [`CallStyle`]), [`call_constraint`] makes the model write calls that always parse and
//! match the tool's parameter schema.

use serde_json::Value;

use crate::grammar::{Constraint, GrammarBuilder, Trigger};

/// How a model writes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallStyle {
    /// Text that precedes the JSON of a call, if the notation has one.
    pub opener: Option<&'static str>,
    /// Text the model may write before a call that has no opener.
    pub optional_prefix: Option<&'static str>,
    /// Whether the JSON is a list of calls rather than a single call.
    pub list: bool,
    /// Name of the member holding the arguments.
    pub arguments_key: &'static str,
}

impl CallStyle {
    /// `<|tool_call|>[{"name": ..., "arguments": {...}}]<|/tool_call|>`
    pub const PHI: Self = Self {
        opener: Some("<|tool_call|>"),
        optional_prefix: None,
        list: true,
        arguments_key: "arguments",
    };
    /// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
    pub const HERMES: Self = Self {
        opener: Some("<tool_call>"),
        optional_prefix: None,
        list: false,
        arguments_key: "arguments",
    };
    /// A reply that is just `{"name": ..., "parameters": {...}}`, possibly after
    /// `<|python_tag|>`. One call per reply.
    pub const LLAMA3: Self = Self {
        opener: None,
        optional_prefix: Some("<|python_tag|>"),
        list: false,
        arguments_key: "parameters",
    };
}

/// A constraint under which tool calls are well-formed: a call names one of `tools` (in
/// OpenAI form) and its arguments fit that tool's parameter schema.
///
/// With `forced`, the output is exactly one call document, starting right away (the caller
/// is expected to have put the style's opener at the end of the prompt). Otherwise the model
/// is free to answer in prose; the constraint takes hold when it starts a call.
pub fn call_constraint(style: CallStyle, tools: &[Value], forced: bool) -> Constraint {
    let mut g = GrammarBuilder::new();
    let mut calls = Vec::new();
    for tool in tools {
        let function = tool.get("function").unwrap_or(tool);
        let Some(name) = function.get("name").filter(|n| n.is_string()) else {
            continue;
        };
        let name = g.literal(std::slice::from_ref(name));
        let arguments = match function.get("parameters") {
            Some(schema @ Value::Object(_)) => g.schema(schema),
            _ => g.any_object(),
        };
        calls.push(g.object(vec![("name", name), (style.arguments_key, arguments)]));
    }
    let call = g.any_of(calls);
    let root = if style.list { g.array(call, 1, None) } else { call };
    let grammar = g.finish(root);
    match (forced, style.opener) {
        (true, _) => Constraint::whole_output(grammar),
        (false, Some(opener)) => Constraint::new(grammar, Trigger::Text(opener.to_string()), true),
        // This notation has no way to mark where a call ends, so the reply ends with it.
        (false, None) => {
            let skip = style.optional_prefix.map(str::to_string);
            Constraint::new(grammar, Trigger::LeadingBracket { skip }, false)
        }
    }
}

/// One call of a tool by the assistant.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Caller-assigned identifier that the tool's result refers to; empty when freshly parsed.
    pub id: String,
    pub name: String,
    /// The arguments, normally a JSON object.
    pub arguments: Value,
}

/// Texts that open a tool call.
pub const OPENERS: &[&str] = &["<|tool_call|>", "<tool_call>", "<|python_tag|>"];
/// Texts that close one.
pub const CLOSERS: &[&str] = &["<|/tool_call|>", "</tool_call>"];

fn first_opener(text: &str) -> Option<usize> {
    OPENERS.iter().filter_map(|m| text.find(m)).min()
}

/// The calls described by one JSON value, or `None` if it is not a call (or a list of calls)
/// of a known tool.
fn calls_in(value: Value, known: &[String], out: &mut Vec<ToolCall>) -> Option<()> {
    match value {
        Value::Array(items) => {
            if items.is_empty() {
                return None;
            }
            for item in items {
                calls_in(item, known, out)?;
            }
            Some(())
        }
        Value::Object(mut map) => {
            // {"type": "function", "function": {...}} wraps the same thing.
            if let Some(Value::Object(inner)) = map.remove("function") {
                map = inner;
            }
            let Some(Value::String(name)) = map.remove("name") else {
                return None;
            };
            if !known.contains(&name) {
                return None;
            }
            let arguments = match map.remove("arguments").or_else(|| map.remove("parameters")) {
                None | Some(Value::Null) => Value::Object(Default::default()),
                // Some models write the arguments as a JSON string, like the OpenAI API does.
                Some(Value::String(s)) => match serde_json::from_str::<Value>(&s) {
                    Ok(v @ Value::Object(_)) => v,
                    _ => return None,
                },
                Some(v @ Value::Object(_)) => v,
                Some(_) => return None,
            };
            out.push(ToolCall {
                id: String::new(),
                name,
                arguments,
            });
            Some(())
        }
        _ => None,
    }
}

/// `(tool, parameter)` pairs whose schema type is `string`, from OpenAI tool definitions.
pub fn string_parameters(tools: &[Value]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for tool in tools {
        let function = tool.get("function").unwrap_or(tool);
        let (Some(name), Some(properties)) = (
            function.get("name").and_then(Value::as_str),
            function.pointer("/parameters/properties").and_then(Value::as_object),
        ) else {
            continue;
        };
        for (key, schema) in properties {
            if schema.get("type").and_then(Value::as_str) == Some("string") {
                out.push((name.to_string(), key.clone()));
            }
        }
    }
    out
}

/// One call in function-tag notation, starting after `<function=`:
/// `NAME><parameter=KEY>value</parameter>...</function>`. Returns the call and the text
/// after it.
///
/// Values are written bare, so their type is not marked: a parameter declared as a string
/// (see [`string_parameters`]) is taken literally, any other is read as JSON where it is
/// JSON and as a string where it is not.
fn function_tag_call<'a>(
    text: &'a str,
    known: &[String],
    strings: &[(String, String)],
) -> Option<(ToolCall, &'a str)> {
    let (name, mut rest) = text.split_once('>')?;
    let name = name.trim();
    if !known.iter().any(|k| k == name) {
        return None;
    }
    let mut arguments = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</function>") {
            let call = ToolCall {
                id: String::new(),
                name: name.to_string(),
                arguments: Value::Object(arguments),
            };
            return Some((call, after));
        }
        let (key, value) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = value.split_once("</parameter>")?;
        // The value sits on lines of its own.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let key = key.trim();
        let literal = strings.iter().any(|(tool, param)| tool == name && param == key);
        let value = match serde_json::from_str::<Value>(value) {
            Ok(json) if !literal => json,
            _ => Value::String(value.to_string()),
        };
        arguments.insert(key.to_string(), value);
        rest = after;
    }
}

/// Split a complete reply into its text and its tool calls. `known` lists the tool names
/// that were offered. Returns `None` if the reply contains no valid call.
pub fn parse(text: &str, known: &[String]) -> Option<(String, Vec<ToolCall>)> {
    parse_typed(text, known, &[])
}

/// [`parse`], knowing which parameters are strings (see [`string_parameters`]).
pub fn parse_typed(text: &str, known: &[String], strings: &[(String, String)]) -> Option<(String, Vec<ToolCall>)> {
    let (content, mut rest) = match first_opener(text) {
        Some(at) => (text[..at].trim_end(), &text[at..]),
        None => {
            let trimmed = text.trim_start();
            if !trimmed.starts_with(['{', '[']) {
                return None;
            }
            ("", trimmed)
        }
    };

    let mut calls = Vec::new();
    loop {
        // Skip whitespace and markers between payloads.
        loop {
            let before = rest.len();
            rest = rest.trim_start();
            for marker in OPENERS.iter().chain(CLOSERS) {
                rest = rest.strip_prefix(marker).unwrap_or(rest);
            }
            if rest.len() == before {
                break;
            }
        }
        if rest.is_empty() {
            break;
        }
        if let Some(after) = rest.strip_prefix("<function=") {
            let (call, after) = function_tag_call(after, known, strings)?;
            calls.push(call);
            rest = after;
            continue;
        }
        // Small models sometimes double the opening brace, with or without a matching extra
        // closing one ("{{...}}" or "{{...}"), echoing template syntax.
        let doubled = rest.starts_with("{{");
        let json = if doubled { &rest[1..] } else { rest };
        let mut values = serde_json::Deserializer::from_str(json).into_iter::<Value>();
        let value = values.next()?.ok()?;
        rest = &json[values.byte_offset()..];
        if doubled {
            rest = rest.trim_start().strip_prefix('}').unwrap_or(rest);
        }
        calls_in(value, known, &mut calls)?;
    }
    (!calls.is_empty()).then(|| (content.to_string(), calls))
}

/// Separates text from tool calls while a reply is being generated: text is passed on as it
/// arrives, except for anything that is, or could still become, a tool call.
pub struct ToolStream {
    known: Vec<String>,
    /// `(tool, parameter)` pairs declared as strings.
    strings: Vec<(String, String)>,
    /// Text not yet passed on.
    pending: String,
    /// Set once the start of a possible call was seen; everything after it is held.
    capturing: bool,
    passed_any: bool,
}

impl ToolStream {
    pub fn new(known: Vec<String>) -> Self {
        Self {
            known,
            strings: Vec::new(),
            pending: String::new(),
            capturing: false,
            passed_any: false,
        }
    }

    /// Tell the stream the tools' parameter types, for notations that do not mark them.
    pub fn with_definitions(mut self, tools: &[Value]) -> Self {
        self.strings = string_parameters(tools);
        self
    }

    /// As [`ToolStream::with_definitions`], from the result of [`string_parameters`].
    pub fn set_string_parameters(&mut self, strings: Vec<(String, String)>) {
        self.strings = strings;
    }

    /// Add generated text; returns the text that is certainly not part of a call.
    pub fn push(&mut self, text: &str) -> String {
        self.pending.push_str(text);
        if self.capturing {
            return String::new();
        }
        if !self.passed_any {
            // A reply that starts with JSON may be a bare call; it is decided at the end.
            let start = self.pending.trim_start();
            if start.is_empty() {
                return String::new();
            }
            if start.starts_with(['{', '[']) {
                self.capturing = true;
                return String::new();
            }
        }
        let keep_from = match first_opener(&self.pending) {
            Some(at) => {
                self.capturing = true;
                at
            }
            // Hold back a tail that could be the beginning of an opener.
            None => (0..self.pending.len())
                .filter(|&i| self.pending.is_char_boundary(i))
                .find(|&i| OPENERS.iter().any(|m| m.starts_with(&self.pending[i..])))
                .unwrap_or(self.pending.len()),
        };
        let out: String = self.pending.drain(..keep_from).collect();
        self.passed_any |= !out.is_empty();
        out
    }

    /// The reply is complete: returns the remaining text and the calls that were made.
    pub fn finish(self) -> (String, Vec<ToolCall>) {
        if self.capturing {
            if let Some(found) = parse_typed(&self.pending, &self.known, &self.strings) {
                return found;
            }
        }
        (self.pending, Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn known() -> Vec<String> {
        vec!["get_weather".to_string(), "add".to_string()]
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: String::new(),
            name: name.to_string(),
            arguments,
        }
    }

    #[test]
    fn parses_function_tag_notation() {
        let text = "I'll check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=zip>\n0150\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=add>\n</function>\n</tool_call>";
        let tools = [json!({"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}, "days": {"type": "integer"}}}}})];
        let strings = string_parameters(&tools);
        assert_eq!(strings.len(), 2);
        let weather = |zip: Value| call("get_weather", json!({"city": "Oslo", "days": 3, "zip": zip, "tags": ["a", "b"]}));
        // Declared strings are taken literally; the rest is JSON where it can be.
        assert_eq!(
            parse_typed(text, &known(), &strings),
            Some(("I'll check.".to_string(), vec![weather(json!("0150")), call("add", json!({}))]))
        );
        // Without the declarations, "0150" is still not JSON and stays a string.
        assert_eq!(parse(text, &known()).unwrap().1[0], weather(json!("0150")));

        // Multi-line values keep their inner line breaks.
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nline one\nline two\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(parse(text, &known()).unwrap().1, [call("get_weather", json!({"city": "line one\nline two"}))]);

        // Unknown tools and unfinished calls are text.
        for bad in [
            "<tool_call>\n<function=nope>\n</function>\n</tool_call>",
            "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>",
            "<tool_call>\n<function=add>\n<parameter=a>\n1\n",
        ] {
            assert_eq!(parse(bad, &known()), None, "{bad}");
        }

        let mut stream = ToolStream::new(known()).with_definitions(&tools);
        assert_eq!(stream.push("Sure. <tool_call>\n<function=get_weather>\n<parameter=zip>\n12"), "Sure. ");
        assert_eq!(stream.push("\n</parameter>\n</function>\n</tool_call>"), "");
        assert_eq!(stream.finish(), (String::new(), vec![call("get_weather", json!({"zip": "12"}))]));
    }

    #[test]
    fn parses_each_notation() {
        let weather = call("get_weather", json!({"city": "Oslo"}));
        let cases = [
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Oslo"}}]<|/tool_call|>"#,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
            r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "Oslo"}}"#,
            r#"{"name": "get_weather", "parameters": {"city": "Oslo"}}"#,
            r#"  [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]"#,
            "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}}\n</tool_call>",
            // As produced by Qwen2.5-1.5B: doubled opening brace only.
            "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
        ];
        for text in cases {
            assert_eq!(parse(text, &known()), Some((String::new(), vec![weather.clone()])), "{text}");
        }
    }

    #[test]
    fn constraint_admits_only_valid_calls() {
        let tools = [
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}),
            json!({"type": "function", "function": {"name": "add", "parameters": {
                "type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}),
            json!({"type": "function", "function": {"name": "now"}}),
        ];
        let accepts = |c: &Constraint, text: &str| {
            let mut c = c.clone();
            let ok = c.accepts(text.as_bytes());
            c.advance(text.as_bytes());
            (ok, c)
        };

        // Forced, Phi notation: a list of calls and nothing else.
        let forced = call_constraint(CallStyle::PHI, &tools, true);
        let (ok, after) = accepts(&forced, r#"[{"name": "add", "arguments": {"a": 1, "b": 2.5}}, {"arguments": {}, "name": "now"}]"#);
        assert!(ok && after.is_complete());
        for bad in [
            "Sure!",
            r#"{"name": "add""#,
            r#"[{"name": "sub""#,
            r#"[{"name": "add", "arguments": {"a": "1""#,
            r#"[{"name": "add", "arguments": {"a": 1}"#,
            r#"[{"name": "get_weather", "arguments": {"a""#,
            r#"[{{"#,
            "[]",
        ] {
            assert!(!accepts(&forced, bad).0, "{bad}");
        }

        // Optional, Hermes notation: prose is free, a call must be valid, several may follow.
        let auto = call_constraint(CallStyle::HERMES, &tools, false);
        assert!(accepts(&auto, "The weather is {nice}.").0);
        let (ok, after) = accepts(&auto, "Checking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}");
        assert!(ok && !after.is_active() && !after.is_complete());
        assert!(accepts(&after, "\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>").0);
        assert!(!accepts(&auto, "<tool_call>\n{{").0);
        assert!(!accepts(&auto, "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"town\"").0);

        // Optional, Llama 3 notation: a reply that starts with a brace is a call.
        let auto = call_constraint(CallStyle::LLAMA3, &tools, false);
        assert!(accepts(&auto, "Hello {\"x\"").0);
        assert!(accepts(&auto, r#"{"name": "add", "parameters": {"b": 1, "a": 2}}"#).0);
        assert!(!accepts(&auto, r#"{"name": "add", "parameters": {"b": "1""#).0);
        assert!(!accepts(&auto, r#"{"name": "add", "arguments""#).0);
        let (ok, after) = accepts(&auto, r#"<|python_tag|>{"name": "now", "parameters": {}}"#);
        assert!(ok && after.is_complete());
        assert!(!accepts(&auto, r#"<|python_tag|>{"name": "add", "parameters": {"a": "1""#).0);

        // What the constraint admits, the parser understands.
        let text = r#"<|tool_call|>[{"name": "add", "arguments": {"a": 1, "b": 2}}]"#;
        assert_eq!(parse(text, &known()).unwrap().1, [call("add", json!({"a": 1, "b": 2}))]);
    }

    #[test]
    fn keeps_text_before_and_finds_several_calls() {
        let text = "Let me check.\n<tool_call>{\"name\":\"add\",\"arguments\":{\"a\":1}}</tool_call>\n<tool_call>{\"name\":\"add\"}</tool_call>";
        let (content, calls) = parse(text, &known()).unwrap();
        assert_eq!(content, "Let me check.");
        assert_eq!(calls, [call("add", json!({"a": 1})), call("add", json!({}))]);
    }

    #[test]
    fn rejects_what_is_not_a_valid_call() {
        for text in [
            "plain text",
            r#"{"city": "Oslo"}"#,
            r#"{"name": "unknown_tool", "arguments": {}}"#,
            r#"<tool_call>{"name": "add", "arguments": {"a": 1}"#,
            r#"<tool_call>{"name": "add", "arguments": [1]}</tool_call>"#,
            r#"<tool_call>{"name": "add"}</tool_call> and then prose"#,
            "<|tool_call|>[]<|/tool_call|>",
            "The answer is {\"name\": \"add\"}",
        ] {
            assert_eq!(parse(text, &known()), None, "{text}");
        }
    }

    /// Feed `text` in pieces of `step` bytes; returns (streamed text, final text, calls).
    fn stream(text: &str, step: usize) -> (String, String, Vec<ToolCall>) {
        let mut s = ToolStream::new(known());
        let mut streamed = String::new();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(step) {
            streamed.push_str(&s.push(&piece.iter().collect::<String>()));
        }
        let (rest, calls) = s.finish();
        (streamed, rest, calls)
    }

    #[test]
    fn stream_passes_text_and_holds_calls() {
        for step in [1, 3, 7, 1000] {
            let (streamed, rest, calls) = stream("Hello <b>world</b>, 1 < 2.", step);
            assert_eq!(streamed + &rest, "Hello <b>world</b>, 1 < 2.", "step {step}");
            assert!(calls.is_empty());

            let (streamed, rest, calls) =
                stream("Sure. <tool_call>{\"name\":\"add\",\"arguments\":{\"a\":2}}</tool_call>", step);
            assert_eq!((streamed.as_str(), rest.as_str()), ("Sure. ", ""), "step {step}");
            assert_eq!(calls, [call("add", json!({"a": 2}))]);

            let (streamed, rest, calls) = stream(" {\"name\": \"add\", \"parameters\": {}}", step);
            assert_eq!((streamed.as_str(), rest.as_str()), ("", ""), "step {step}");
            assert_eq!(calls.len(), 1);
        }
    }

    #[test]
    fn stream_releases_text_that_only_looked_like_a_call() {
        for step in [1, 4, 1000] {
            // Ordinary text passes straight through, apart from a held-back tail.
            let (streamed, rest, calls) = stream("a <tool_cal", step);
            assert_eq!((streamed.as_str(), rest.as_str()), ("a ", "<tool_cal"), "step {step}");
            assert!(calls.is_empty());

            // A JSON-looking reply that is not a call comes out whole at the end.
            let (streamed, rest, calls) = stream("{\"answer\": 42}", step);
            assert_eq!((streamed.as_str(), rest.as_str()), ("", "{\"answer\": 42}"), "step {step}");
            assert!(calls.is_empty());

            // An invalid call is text, markers included.
            let text = "x <tool_call>{\"name\":\"nope\"}</tool_call>";
            let (streamed, rest, calls) = stream(text, step);
            assert_eq!(streamed + &rest, text, "step {step}");
            assert!(calls.is_empty());
        }
    }
}

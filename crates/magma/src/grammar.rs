//! Constrained generation: restricting what the model may write to JSON of a given shape.
//!
//! A [`Grammar`] describes a set of JSON documents (compiled from a JSON Schema, or built
//! directly). A [`Matcher`] walks it byte by byte and says which bytes may come next. A
//! [`Constraint`] wraps a matcher with the rule for *when* it applies (from the first byte,
//! or once the model has written some trigger text) and is what the generation loop asks
//! before accepting a token.
//!
//! Supported schema keywords: `type` (also as a list), `properties`, `required`,
//! `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`,
//! `oneOf`, single-element `allOf`, and local `$ref`. Anything else (`pattern`, `format`,
//! numeric ranges, string lengths, ...) is not enforced. As in OpenAI's structured outputs,
//! an object with `properties` only admits those properties unless `additionalProperties`
//! says otherwise. Property order is free.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

/// Most consecutive whitespace bytes accepted between JSON tokens; keeps a model from
/// padding forever.
const MAX_WHITESPACE: u8 = 20;
/// Deepest nesting of values.
const MAX_DEPTH: usize = 64;
/// Longest number, in bytes.
const MAX_NUMBER_LEN: u8 = 40;
/// Alternatives followed at once before the least likely are dropped.
const MAX_STATES: usize = 512;
/// Options per `enum` and properties per object that can be tracked exactly.
const MAX_OPTIONS: usize = 64;

type NodeId = u32;

#[derive(Debug, Clone)]
enum Node {
    /// Any JSON value.
    Any,
    Number { integer: bool },
    /// Any string.
    String,
    /// One of these exact texts (serialized JSON values).
    Literals(Vec<Vec<u8>>),
    Object {
        /// Property names (as written between the quotes) and their value nodes.
        props: Vec<(Vec<u8>, NodeId)>,
        /// Bit `i` set: property `i` must be present.
        required: u64,
        /// Value node for properties not listed, if those are allowed.
        additional: Option<NodeId>,
    },
    Array { items: NodeId, min: u32, max: Option<u32> },
    AnyOf(Vec<NodeId>),
}

/// A set of JSON documents.
#[derive(Debug)]
pub struct Grammar {
    nodes: Vec<Node>,
    root: NodeId,
}

// Nodes every grammar starts with.
const ANY: NodeId = 0;
const ANY_OBJECT: NodeId = 1;
const ANY_ARRAY: NodeId = 2;
const KEYWORDS: NodeId = 3;
const STRING: NodeId = 4;

/// Builds a [`Grammar`] node by node.
pub struct GrammarBuilder {
    nodes: Vec<Node>,
}

impl Default for GrammarBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GrammarBuilder {
    pub fn new() -> Self {
        let keywords = ["true", "false", "null"].map(|k| k.as_bytes().to_vec()).to_vec();
        Self {
            nodes: vec![
                Node::Any,
                Node::Object {
                    props: Vec::new(),
                    required: 0,
                    additional: Some(ANY),
                },
                Node::Array {
                    items: ANY,
                    min: 0,
                    max: None,
                },
                Node::Literals(keywords),
                Node::String,
            ],
        }
    }

    fn add(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        (self.nodes.len() - 1) as NodeId
    }

    /// Any JSON value.
    pub fn any(&self) -> NodeId {
        ANY
    }

    /// Any JSON object.
    pub fn any_object(&self) -> NodeId {
        ANY_OBJECT
    }

    /// Exactly one of `values`.
    pub fn literal(&mut self, values: &[Value]) -> NodeId {
        let mut texts: Vec<Vec<u8>> = values.iter().map(|v| v.to_string().into_bytes()).collect();
        texts.sort();
        texts.dedup();
        self.add(Node::Literals(texts))
    }

    /// An object with exactly these properties, all required. At most 64.
    pub fn object(&mut self, props: Vec<(&str, NodeId)>) -> NodeId {
        assert!(props.len() <= MAX_OPTIONS);
        let required = mask(props.len());
        let props = props.into_iter().map(|(k, n)| (key_bytes(k), n)).collect();
        self.add(Node::Object {
            props,
            required,
            additional: None,
        })
    }

    pub fn array(&mut self, items: NodeId, min: u32, max: Option<u32>) -> NodeId {
        self.add(Node::Array { items, min, max })
    }

    pub fn any_of(&mut self, alternatives: Vec<NodeId>) -> NodeId {
        match alternatives.as_slice() {
            [] => ANY,
            [one] => *one,
            _ => self.add(Node::AnyOf(alternatives)),
        }
    }

    /// The values a JSON Schema admits (see the module documentation for what is enforced).
    /// Never fails: parts that cannot be expressed are left unconstrained.
    pub fn schema(&mut self, schema: &Value) -> NodeId {
        self.compile(schema, schema, &mut HashMap::new())
    }

    fn compile(&mut self, schema: &Value, root: &Value, refs: &mut HashMap<String, NodeId>) -> NodeId {
        let Value::Object(s) = schema else {
            return ANY;
        };
        if let Some(Value::String(reference)) = s.get("$ref") {
            if let Some(&known) = refs.get(reference) {
                return known;
            }
            let Some(target) = reference.strip_prefix('#').and_then(|pointer| root.pointer(pointer)) else {
                return ANY;
            };
            // Reserve the node first so that recursive schemas refer back to it.
            let id = self.add(Node::Any);
            refs.insert(reference.clone(), id);
            let compiled = self.compile(target, root, refs);
            self.nodes[id as usize] = Node::AnyOf(vec![compiled]);
            return id;
        }
        if let Some(value) = s.get("const") {
            return self.literal(std::slice::from_ref(value));
        }
        if let Some(Value::Array(values)) = s.get("enum") {
            if !values.is_empty() && values.len() <= MAX_OPTIONS {
                return self.literal(values);
            }
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(alternatives)) = s.get(key) {
                let nodes = alternatives.iter().map(|a| self.compile(a, root, refs)).collect();
                return self.any_of(nodes);
            }
        }
        if let Some(Value::Array(all)) = s.get("allOf") {
            return match all.as_slice() {
                [only] => self.compile(only, root, refs),
                _ => ANY,
            };
        }

        let ty = match s.get("type") {
            Some(Value::String(ty)) => ty.as_str(),
            Some(Value::Array(types)) => {
                let nodes = types
                    .iter()
                    .map(|ty| {
                        let mut single = s.clone();
                        single.insert("type".into(), ty.clone());
                        self.compile(&Value::Object(single), root, refs)
                    })
                    .collect();
                return self.any_of(nodes);
            }
            _ if s.contains_key("properties") => "object",
            _ if s.contains_key("items") => "array",
            _ => return ANY,
        };
        match ty {
            "string" => STRING,
            "number" => self.add(Node::Number { integer: false }),
            "integer" => self.add(Node::Number { integer: true }),
            "boolean" => self.literal(&[Value::Bool(true), Value::Bool(false)]),
            "null" => self.literal(&[Value::Null]),
            "array" => {
                let items = s.get("items").map_or(ANY, |items| self.compile(items, root, refs));
                let bound = |key: &str| s.get(key).and_then(Value::as_u64).map(|n| n.min(u32::MAX as u64) as u32);
                self.add(Node::Array {
                    items,
                    min: bound("minItems").unwrap_or(0),
                    max: bound("maxItems"),
                })
            }
            "object" => {
                let declared = s.get("properties").and_then(Value::as_object);
                let mut props: Vec<(Vec<u8>, NodeId)> = Vec::new();
                for (name, sub) in declared.into_iter().flatten() {
                    props.push((key_bytes(name), self.compile(sub, root, refs)));
                }
                let mut required = 0u64;
                for name in s.get("required").and_then(Value::as_array).into_iter().flatten() {
                    let Some(name) = name.as_str() else { continue };
                    let key = key_bytes(name);
                    let at = props.iter().position(|(k, _)| *k == key).unwrap_or_else(|| {
                        props.push((key, ANY));
                        props.len() - 1
                    });
                    if at < MAX_OPTIONS {
                        required |= 1 << at;
                    }
                }
                if props.len() > MAX_OPTIONS {
                    return ANY_OBJECT;
                }
                let additional = match s.get("additionalProperties") {
                    Some(Value::Bool(false)) => None,
                    Some(Value::Bool(true)) => Some(ANY),
                    Some(sub @ Value::Object(_)) => Some(self.compile(sub, root, refs)),
                    // Unspecified: open if nothing is declared, closed otherwise.
                    _ if declared.is_none() => Some(ANY),
                    _ => None,
                };
                self.add(Node::Object {
                    props,
                    required,
                    additional,
                })
            }
            _ => ANY,
        }
    }

    pub fn finish(self, root: NodeId) -> Arc<Grammar> {
        Arc::new(Grammar {
            nodes: self.nodes,
            root,
        })
    }
}

impl Grammar {
    /// The grammar of a JSON Schema.
    pub fn from_schema(schema: &Value) -> Arc<Self> {
        let mut builder = GrammarBuilder::new();
        let root = builder.schema(schema);
        builder.finish(root)
    }

    /// Any JSON object.
    pub fn any_object() -> Arc<Self> {
        GrammarBuilder::new().finish(ANY_OBJECT)
    }
}

/// A property name as it appears between the quotes of serialized JSON.
fn key_bytes(name: &str) -> Vec<u8> {
    let quoted = Value::String(name.to_string()).to_string();
    quoted.as_bytes()[1..quoted.len() - 1].to_vec()
}

fn mask(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    FracStart,
    Frac,
    ExpStart,
    ExpSign,
    Exp,
}

impl Num {
    /// Whether the digits so far are a complete number.
    fn complete(self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::Exp)
    }
}

/// What is expected next at one level of nesting. The innermost level is last on the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    /// A value of this node, after optional whitespace.
    Value(NodeId),
    /// Inside one of a node's literals; `alive` are the options that match so far.
    Lit { node: NodeId, alive: u64, pos: u32 },
    /// Inside a string. `esc`: 0 plain, 1 after a backslash, 2..=5 hex digits of \u left + 1.
    Str { esc: u8 },
    Num { state: Num, integer: bool, len: u8 },
    /// After `{`.
    ObjOpen { node: NodeId },
    /// After `,` in an object.
    ObjKey { node: NodeId, seen: u64 },
    /// Inside a property name. `alive`: unseen declared properties matching so far; `dup`:
    /// already-seen ones matching so far; `other`: may still be an undeclared property.
    Key { node: NodeId, seen: u64, alive: u64, dup: u64, other: bool, pos: u32, esc: u8 },
    /// After a property name: `:` then a value.
    Colon { node: NodeId, seen: u64, value: NodeId },
    /// After a property value.
    ObjNext { node: NodeId, seen: u64 },
    /// After `[`.
    ArrOpen { node: NodeId },
    /// After the `count`-th element.
    ArrNext { node: NodeId, count: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Stack {
    frames: Vec<Frame>,
    /// Whitespace bytes since the last other byte.
    ws: u8,
}

/// The effect of a byte on the inside of a string: the new escape state, or `None` if the
/// byte ends the string. `Err` if the byte cannot appear there.
fn string_byte(esc: u8, b: u8) -> Result<Option<u8>, ()> {
    match esc {
        0 => match b {
            b'"' => Ok(None),
            b'\\' => Ok(Some(1)),
            0..=0x1f => Err(()),
            _ => Ok(Some(0)),
        },
        1 => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Ok(Some(0)),
            b'u' => Ok(Some(5)),
            _ => Err(()),
        },
        _ if b.is_ascii_hexdigit() => Ok(Some(if esc == 2 { 0 } else { esc - 1 })),
        _ => Err(()),
    }
}

impl Grammar {
    /// Push every state that `stack` can be in after reading `b` onto `out`.
    fn step(&self, mut stack: Stack, b: u8, out: &mut Vec<Stack>) {
        let Some(top) = stack.frames.pop() else {
            return; // the document is complete; nothing may follow
        };
        let is_ws = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
        // Frames between JSON tokens take whitespace.
        let structural = !matches!(top, Frame::Lit { .. } | Frame::Str { .. } | Frame::Num { .. } | Frame::Key { .. });
        if structural {
            if is_ws {
                if stack.ws < MAX_WHITESPACE {
                    stack.ws += 1;
                    stack.frames.push(top);
                    out.push(stack);
                }
                return;
            }
            stack.ws = 0;
        }
        let mut keep = |mut stack: Stack, frames: &[Frame]| {
            if stack.frames.len() + frames.len() <= MAX_DEPTH {
                stack.frames.extend_from_slice(frames);
                out.push(stack);
            }
        };

        match top {
            Frame::Value(node) => self.begin(stack, node, b, 0, out),
            Frame::Lit { node, alive, pos } => self.literal(stack, node, alive, pos, b, out),
            Frame::Str { esc } => match string_byte(esc, b) {
                Ok(Some(esc)) => keep(stack, &[Frame::Str { esc }]),
                Ok(None) => keep(stack, &[]),
                Err(()) => {}
            },
            Frame::Num { state, integer, len } => {
                let digit = b.is_ascii_digit();
                let next = match (state, b) {
                    (Num::Minus, b'0') => Some(Num::Zero),
                    (Num::Minus, b'1'..=b'9') => Some(Num::Int),
                    (Num::Int, _) if digit => Some(Num::Int),
                    (Num::Zero | Num::Int, b'.') if !integer => Some(Num::FracStart),
                    (Num::FracStart | Num::Frac, _) if digit => Some(Num::Frac),
                    (Num::Zero | Num::Int | Num::Frac, b'e' | b'E') if !integer => Some(Num::ExpStart),
                    (Num::ExpStart, b'+' | b'-') => Some(Num::ExpSign),
                    (Num::ExpStart | Num::ExpSign | Num::Exp, _) if digit => Some(Num::Exp),
                    _ => None,
                };
                match next {
                    Some(state) if len < MAX_NUMBER_LEN => keep(stack, &[Frame::Num { state, integer, len: len + 1 }]),
                    Some(_) => {}
                    // A number ends at the first byte that cannot continue it; that byte
                    // belongs to whatever encloses the number.
                    None if state.complete() => self.step(stack, b, out),
                    None => {}
                }
            }
            Frame::ObjOpen { node } => {
                let Node::Object { required, .. } = &self.nodes[node as usize] else { return };
                match b {
                    b'}' if *required == 0 => keep(stack, &[]),
                    b'"' => self.begin_key(stack, node, 0, out),
                    _ => {}
                }
            }
            Frame::ObjKey { node, seen } => {
                if b == b'"' {
                    self.begin_key(stack, node, seen, out);
                }
            }
            Frame::Key { node, seen, alive, dup, other, pos, esc } => {
                let Node::Object { props, additional, .. } = &self.nodes[node as usize] else { return };
                let matching = |set: u64, f: &dyn Fn(&[u8]) -> bool| -> u64 {
                    (0..props.len()).filter(|&i| set & (1 << i) != 0 && f(&props[i].0)).fold(0, |m, i| m | (1 << i))
                };
                match string_byte(esc, b) {
                    Err(()) => {}
                    Ok(None) => {
                        // The name is complete: a declared property, or an undeclared one
                        // unless it repeats a property already written.
                        let done = |key: &[u8]| key.len() == pos as usize;
                        let declared = matching(alive, &done);
                        for i in (0..props.len()).filter(|&i| declared & (1 << i) != 0) {
                            let colon = Frame::Colon { node, seen: seen | (1 << i), value: props[i].1 };
                            keep(stack.clone(), &[colon]);
                        }
                        if let (true, 0, 0, Some(value)) = (other, declared, matching(dup, &done), additional) {
                            keep(stack, &[Frame::Colon { node, seen, value: *value }]);
                        }
                    }
                    Ok(Some(esc)) => {
                        let next = |key: &[u8]| key.get(pos as usize) == Some(&b);
                        let (alive, dup) = (matching(alive, &next), matching(dup, &next));
                        if alive != 0 || other {
                            keep(stack, &[Frame::Key { node, seen, alive, dup, other, pos: pos + 1, esc }]);
                        }
                    }
                }
            }
            Frame::Colon { node, seen, value } => {
                if b == b':' {
                    keep(stack, &[Frame::ObjNext { node, seen }, Frame::Value(value)]);
                }
            }
            Frame::ObjNext { node, seen } => {
                let Node::Object { props, required, additional } = &self.nodes[node as usize] else { return };
                match b {
                    b'}' if required & !seen == 0 => keep(stack, &[]),
                    b',' if additional.is_some() || mask(props.len()) & !seen != 0 => {
                        keep(stack, &[Frame::ObjKey { node, seen }])
                    }
                    _ => {}
                }
            }
            Frame::ArrOpen { node } => {
                let Node::Array { items, min, max } = &self.nodes[node as usize] else { return };
                if b == b']' {
                    if *min == 0 {
                        keep(stack, &[]);
                    }
                } else if *max != Some(0) && stack.frames.len() + 2 <= MAX_DEPTH {
                    stack.frames.push(Frame::ArrNext { node, count: 1 });
                    self.begin(stack, *items, b, 0, out);
                }
            }
            Frame::ArrNext { node, count } => {
                let Node::Array { items, min, max } = &self.nodes[node as usize] else { return };
                match b {
                    b']' if count >= *min => keep(stack, &[]),
                    b',' if max.is_none_or(|max| count < max) => {
                        keep(stack, &[Frame::ArrNext { node, count: count + 1 }, Frame::Value(*items)])
                    }
                    _ => {}
                }
            }
        }
    }

    /// `b` (not whitespace) is the first byte of a value of `node`.
    fn begin(&self, mut stack: Stack, node: NodeId, b: u8, depth: usize, out: &mut Vec<Stack>) {
        if stack.frames.len() >= MAX_DEPTH {
            return;
        }
        let number = |integer: bool| match b {
            b'-' => Some(Frame::Num { state: Num::Minus, integer, len: 1 }),
            b'0' => Some(Frame::Num { state: Num::Zero, integer, len: 1 }),
            b'1'..=b'9' => Some(Frame::Num { state: Num::Int, integer, len: 1 }),
            _ => None,
        };
        let frame = match &self.nodes[node as usize] {
            Node::Any => match b {
                b'"' => Some(Frame::Str { esc: 0 }),
                b'{' => Some(Frame::ObjOpen { node: ANY_OBJECT }),
                b'[' => Some(Frame::ArrOpen { node: ANY_ARRAY }),
                b't' | b'f' | b'n' => return self.literal(stack, KEYWORDS, u64::MAX, 0, b, out),
                _ => number(false),
            },
            Node::Number { integer } => number(*integer),
            Node::String => (b == b'"').then_some(Frame::Str { esc: 0 }),
            Node::Literals(_) => return self.literal(stack, node, u64::MAX, 0, b, out),
            Node::Object { .. } => (b == b'{').then_some(Frame::ObjOpen { node }),
            Node::Array { .. } => (b == b'[').then_some(Frame::ArrOpen { node }),
            Node::AnyOf(alternatives) => {
                // Guards against schemas whose references loop without consuming input.
                if depth < 16 {
                    for &alternative in alternatives {
                        self.begin(stack.clone(), alternative, b, depth + 1, out);
                    }
                }
                return;
            }
        };
        if let Some(frame) = frame {
            stack.frames.push(frame);
            out.push(stack);
        }
    }

    fn begin_key(&self, mut stack: Stack, node: NodeId, seen: u64, out: &mut Vec<Stack>) {
        let Node::Object { props, additional, .. } = &self.nodes[node as usize] else { return };
        let all = mask(props.len());
        let (alive, other) = (all & !seen, additional.is_some());
        if (alive != 0 || other) && stack.frames.len() < MAX_DEPTH {
            stack.frames.push(Frame::Key { node, seen, alive, dup: all & seen, other, pos: 0, esc: 0 });
            out.push(stack);
        }
    }

    /// Byte `b` at position `pos` of one of the literals of `node` still in `alive`.
    fn literal(&self, stack: Stack, node: NodeId, alive: u64, pos: u32, b: u8, out: &mut Vec<Stack>) {
        let Node::Literals(options) = &self.nodes[node as usize] else { return };
        let (mut longer, mut complete) = (0u64, false);
        for (i, option) in options.iter().enumerate().take(MAX_OPTIONS) {
            if alive & (1 << i) != 0 && option.get(pos as usize) == Some(&b) {
                if option.len() == pos as usize + 1 {
                    complete = true;
                } else {
                    longer |= 1 << i;
                }
            }
        }
        if longer != 0 && stack.frames.len() < MAX_DEPTH {
            let mut more = stack.clone();
            more.frames.push(Frame::Lit { node, alive: longer, pos: pos + 1 });
            out.push(more);
        }
        if complete {
            out.push(stack);
        }
    }
}

/// Follows a [`Grammar`] through a document, one byte at a time.
#[derive(Debug, Clone)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    /// Every reading of the input so far that is still possible.
    states: Vec<Stack>,
}

impl Matcher {
    pub fn new(grammar: Arc<Grammar>) -> Self {
        let start = Stack {
            frames: vec![Frame::Value(grammar.root)],
            ws: 0,
        };
        Self {
            grammar,
            states: vec![start],
        }
    }

    /// Accept `b` as the next byte. Returns `false`, leaving the matcher as it was, if no
    /// document of the grammar continues that way.
    pub fn push(&mut self, b: u8) -> bool {
        let mut next = Vec::with_capacity(self.states.len());
        for state in &self.states {
            self.grammar.step(state.clone(), b, &mut next);
        }
        if next.is_empty() {
            return false;
        }
        if next.len() > 1 {
            let mut unique: Vec<Stack> = Vec::with_capacity(next.len());
            for state in next {
                if unique.len() < MAX_STATES && !unique.contains(&state) {
                    unique.push(state);
                }
            }
            next = unique;
        }
        self.states = next;
        true
    }

    /// Accept all of `bytes`, or none of them.
    pub fn push_all(&mut self, bytes: &[u8]) -> bool {
        let before = self.states.clone();
        if bytes.iter().all(|&b| self.push(b)) {
            return true;
        }
        self.states = before;
        false
    }

    /// The document so far is whole and nothing can follow it.
    pub fn is_complete(&self) -> bool {
        self.states.iter().all(|s| s.frames.is_empty())
    }

    /// The document so far could stand as it is.
    pub fn can_end(&self) -> bool {
        self.states.iter().any(|s| match s.frames.as_slice() {
            [] => true,
            [Frame::Num { state, .. }] => state.complete(),
            _ => false,
        })
    }
}

/// When a [`Constraint`]'s grammar starts to apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trigger {
    /// From the first byte: the whole output is one document.
    Start,
    /// After this text has been written; until then the output is free.
    Text(String),
    /// If the output begins with `{` or `[` (after optional whitespace and, if given, the
    /// optional text `skip`), which then begins the document; otherwise never.
    LeadingBracket { skip: Option<String> },
}

#[derive(Debug, Clone)]
enum State {
    /// Free text, watching for the trigger. `tail` holds the last bytes seen (for `Text`) or
    /// the part of `skip` read so far (for `LeadingBracket`); `at_start`: nothing but
    /// whitespace and `skip` so far.
    Waiting { tail: Vec<u8>, at_start: bool },
    Active(Matcher),
    /// Free text; the grammar will not apply (again).
    Idle,
    /// The document is complete and nothing may follow.
    Done,
}

/// Restricts generation to a [`Grammar`], from a [`Trigger`] on.
#[derive(Debug, Clone)]
pub struct Constraint {
    grammar: Arc<Grammar>,
    trigger: Trigger,
    /// After a document: `true` goes back to free text (and, for [`Trigger::Text`], to
    /// watching for the trigger); `false` ends the output.
    resume: bool,
    state: State,
}

impl Constraint {
    /// The whole output must be one document of `grammar`.
    pub fn whole_output(grammar: Arc<Grammar>) -> Self {
        Self::new(grammar, Trigger::Start, false)
    }

    pub fn new(grammar: Arc<Grammar>, trigger: Trigger, resume: bool) -> Self {
        let state = match trigger {
            Trigger::Start => State::Active(Matcher::new(grammar.clone())),
            _ => State::Waiting {
                tail: Vec::new(),
                at_start: true,
            },
        };
        Self {
            grammar,
            trigger,
            resume,
            state,
        }
    }

    /// The state after writing `piece`, or `None` if it may not be written.
    fn after(&self, piece: &[u8]) -> Option<State> {
        let mut state = self.state.clone();
        for &b in piece {
            state = match state {
                State::Idle => return Some(State::Idle),
                State::Done => return None,
                State::Active(mut matcher) => {
                    if !matcher.push(b) {
                        return None;
                    }
                    if !matcher.is_complete() {
                        State::Active(matcher)
                    } else if !self.resume {
                        State::Done
                    } else if matches!(self.trigger, Trigger::Text(_)) {
                        State::Waiting {
                            tail: Vec::new(),
                            at_start: false,
                        }
                    } else {
                        State::Idle
                    }
                }
                State::Waiting { mut tail, at_start } => match &self.trigger {
                    Trigger::Text(text) => {
                        tail.push(b);
                        if tail.ends_with(text.as_bytes()) {
                            State::Active(Matcher::new(self.grammar.clone()))
                        } else {
                            let excess = tail.len().saturating_sub(text.len().saturating_sub(1));
                            tail.drain(..excess);
                            State::Waiting { tail, at_start }
                        }
                    }
                    Trigger::LeadingBracket { .. } if !at_start => State::Idle,
                    Trigger::LeadingBracket { skip } => {
                        let skip = skip.as_deref().unwrap_or("").as_bytes();
                        if skip.get(tail.len()) == Some(&b) {
                            tail.push(b);
                            if tail.len() == skip.len() {
                                tail.clear();
                            }
                            State::Waiting { tail, at_start }
                        } else if !tail.is_empty() {
                            State::Idle
                        } else {
                            match b {
                                b' ' | b'\n' | b'\t' | b'\r' => State::Waiting { tail, at_start },
                                b'{' | b'[' => {
                                    let mut matcher = Matcher::new(self.grammar.clone());
                                    if !matcher.push(b) {
                                        return None;
                                    }
                                    State::Active(matcher)
                                }
                                _ => State::Idle,
                            }
                        }
                    }
                    Trigger::Start => State::Idle,
                },
            };
        }
        Some(state)
    }

    /// Whether `piece` (the bytes of a token) may be written next.
    pub fn accepts(&self, piece: &[u8]) -> bool {
        match &self.state {
            State::Idle => true,
            State::Done => piece.is_empty(),
            _ => self.after(piece).is_some(),
        }
    }

    /// Record that `piece` was written. Pieces that are not acceptable are ignored.
    pub fn advance(&mut self, piece: &[u8]) {
        if let Some(state) = self.after(piece) {
            self.state = state;
        }
    }

    /// Whether the output may end here.
    pub fn can_end(&self) -> bool {
        match &self.state {
            State::Active(matcher) => matcher.can_end(),
            _ => true,
        }
    }

    /// Whether tokens that write nothing (hidden control tokens) may be generated now.
    pub fn allows_silent(&self) -> bool {
        matches!(self.state, State::Waiting { .. } | State::Idle)
    }

    /// The output is complete; generation should stop.
    pub fn is_complete(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Whether the grammar currently restricts the output.
    pub fn is_active(&self) -> bool {
        matches!(self.state, State::Active(_))
    }

    /// For each possible first byte, whether some acceptable piece could start with it.
    /// A cheap pre-filter when testing a whole vocabulary.
    pub fn first_bytes(&self) -> [bool; 256] {
        let mut ok = [true; 256];
        if let State::Active(_) | State::Done = self.state {
            for (b, ok) in ok.iter_mut().enumerate() {
                *ok = self.after(&[b as u8]).is_some();
            }
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Whether `text` is a complete document of the schema.
    fn matches(schema: &Value, text: &str) -> bool {
        let mut m = Matcher::new(Grammar::from_schema(schema));
        m.push_all(text.as_bytes()) && m.can_end()
    }

    /// Whether `text` could be the beginning of a document.
    fn prefix(schema: &Value, text: &str) -> bool {
        Matcher::new(Grammar::from_schema(schema)).push_all(text.as_bytes())
    }

    #[track_caller]
    fn check(schema: &Value, good: &[&str], bad: &[&str]) {
        for text in good {
            assert!(matches(schema, text), "should match: {text}");
            // Sanity: everything accepted is JSON.
            assert!(serde_json::from_str::<Value>(text).is_ok(), "test case is not JSON: {text}");
        }
        for text in bad {
            assert!(!matches(schema, text), "should not match: {text}");
        }
    }

    #[test]
    fn scalars() {
        check(&json!({"type": "string"}), &[r#""""#, r#""a b""#, r#""q\"\\\/\néé""#], &["a", r#""a"#, "\"a\nb\"", r#""\x""#, r#""\u12g4""#, "1"]);
        check(
            &json!({"type": "number"}),
            &["0", "-0", "12", "-3.25", "1e5", "1.5E-10", "0.5"],
            &["01", "-", "1.", ".5", "1e", "+1", "1e+", "--1", "0x10", "\"1\""],
        );
        check(&json!({"type": "integer"}), &["0", "-7", "1234567890"], &["1.0", "1e3", "01", "a"]);
        check(&json!({"type": "boolean"}), &["true", "false"], &["True", "null", "tru", "truee", "1"]);
        check(&json!({"type": "null"}), &["null"], &["nul", "false", "\"null\""]);
        check(&json!({"type": ["integer", "null"]}), &["5", "null"], &["5.5", "true"]);
    }

    #[test]
    fn enums_and_constants() {
        let s = json!({"enum": ["red", "green", "re", 1, 10, null]});
        check(&s, &[r#""red""#, r#""re""#, r#""green""#, "1", "10", "null"], &[r#""blue""#, r#""r""#, "100", "2", r#""redd""#]);
        check(&json!({"const": "x\"y"}), &[r#""x\"y""#], &[r#""xy""#, r#""x""#]);
        assert!(prefix(&s, "\"gre") && !prefix(&s, "\"gra"));
    }

    #[test]
    fn objects() {
        let s = json!({"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"enum": ["c", "f"]}},
            "required": ["city", "days"]});
        check(
            &s,
            &[
                r#"{"city": "Oslo", "days": 3}"#,
                r#"{"days":3,"city":"Oslo"}"#,
                "{\n  \"city\": \"Oslo\",\n  \"unit\": \"c\",\n  \"days\": 0\n}",
                r#"{ "unit" : "f" , "city" : "" , "days" : -1 }"#,
            ],
            &[
                r#"{}"#,
                r#"{"city": "Oslo"}"#,
                r#"{"city": "Oslo", "days": 3,}"#,
                r#"{"city": "Oslo", "days": 3, "extra": 1}"#,
                r#"{"city": "Oslo", "days": 3, "city": "x"}"#,
                r#"{"city": "Oslo", "days": "3"}"#,
                r#"{"city": "Oslo", "days": 3, "unit": "k"}"#,
                r#"{"city": "Oslo" "days": 3}"#,
                r#"{{"city": "Oslo", "days": 3}}"#,
                r#"{"city": "Oslo", "days": 3} "#,
                r#"["city"]"#,
            ],
        );
        // Wrong keys are refused as soon as they diverge, not at the closing quote.
        assert!(prefix(&s, r#"{"ci"#) && !prefix(&s, r#"{"co"#) && !prefix(&s, r#"{"city": "x", "c"#));
        // With every property written, only the closing brace remains.
        assert!(!prefix(&s, r#"{"city": "x", "days": 1, "unit": "c","#));
    }

    #[test]
    fn open_objects_and_additional_properties() {
        check(&json!({"type": "object"}), &["{}", r#"{"a": 1, "b": [true, {"c": null}]}"#], &["[]", r#"{"a"}"#, r#"{a: 1}"#]);
        let s = json!({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"],
                       "additionalProperties": {"type": "string"}});
        check(
            &s,
            &[r#"{"id": 1}"#, r#"{"note": "x", "id": 1, "idx": "y", "i": "z"}"#],
            &[r#"{"id": 1, "note": 2}"#, r#"{"note": "x"}"#, r#"{"id": 1, "id": 2}"#, r#"{"id": "1"}"#],
        );
        // A required property that is not declared takes any value.
        check(&json!({"type": "object", "required": ["a"]}), &[r#"{"a": [1]}"#, r#"{"b": 1, "a": 2}"#], &[r#"{"b": 1}"#]);
    }

    #[test]
    fn arrays() {
        let s = json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3});
        check(&s, &["[1]", "[1, 2]", "[ 1 ,2,3 ]"], &["[]", "[1,2,3,4]", "[1,]", "[1 2]", "[\"a\"]", "[1"]);
        check(&json!({"type": "array"}), &["[]", "[1, \"a\", [], {}]"], &["[,]", "{}"]);
        check(&json!({"type": "array", "maxItems": 0}), &["[]", "[ ]"], &["[1]"]);
    }

    #[test]
    fn alternatives_references_and_free_form() {
        let s = json!({
            "$defs": {"point": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]}},
            "anyOf": [
                {"$ref": "#/$defs/point"},
                {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
                {"type": "array", "items": {"$ref": "#/$defs/point"}}
            ]});
        check(
            &s,
            &[r#"{"x": 1, "y": 2.5}"#, r#"{"x": "left"}"#, r#"[{"y": 0, "x": 0}]"#, "[]"],
            &[r#"{"x": 1}"#, r#"{"x": "left", "y": 1}"#, r#"[{"x": "left"}]"#, "3"],
        );
        // Recursive schema.
        let tree = json!({"$ref": "#/definitions/node", "definitions": {"node": {"type": "object",
            "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/definitions/node"}}},
            "required": ["v"]}}});
        check(&tree, &[r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#], &[r#"{"v": 1, "kids": [{"w": 2}]}"#]);
        // No schema: any JSON.
        check(&json!({}), &["1", "\"x\"", "[{\"a\": [null, true, -1.5e3]}]"], &["[1", "tru", "{\"a\" 1}", "nan"]);
        // Unknown keywords are not enforced.
        check(&json!({"type": "string", "pattern": "^a+$"}), &[r#""bbb""#], &[]);
    }

    #[test]
    fn limits() {
        let any = json!({});
        assert!(prefix(&any, &" ".repeat(MAX_WHITESPACE as usize)));
        assert!(!prefix(&any, &" ".repeat(MAX_WHITESPACE as usize + 1)));
        assert!(prefix(&any, &"[".repeat(MAX_DEPTH - 1)));
        assert!(!prefix(&any, &"[".repeat(MAX_DEPTH + 1)));
        assert!(!prefix(&any, &"1".repeat(MAX_NUMBER_LEN as usize + 1)));
        // A rejected byte leaves the matcher usable.
        let mut m = Matcher::new(Grammar::from_schema(&json!({"type": "integer"})));
        assert!(m.push(b'4') && !m.push(b'x') && m.push(b'2') && m.can_end() && !m.is_complete());
        assert!(!m.push_all(b"3.") && m.push_all(b"3"));
    }

    fn feed(c: &mut Constraint, pieces: &[&str]) -> bool {
        pieces.iter().all(|p| {
            let ok = c.accepts(p.as_bytes());
            c.advance(p.as_bytes());
            ok
        })
    }

    #[test]
    fn whole_output_constraint() {
        let grammar = Grammar::from_schema(&json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}));
        let mut c = Constraint::whole_output(grammar);
        assert!(c.is_active() && !c.can_end() && !c.allows_silent());
        assert!(!c.accepts(b"hello") && !c.accepts(b"{\"b") && c.accepts(b"{\"a\"") && c.accepts(b""));
        let first = c.first_bytes();
        assert!(first[b'{' as usize] && first[b' ' as usize] && !first[b'a' as usize] && !first[b'}' as usize]);
        assert!(feed(&mut c, &[" {", "\"a\":", " 12"]));
        assert!(!c.can_end() && !c.is_complete());
        // A token may not run past the end of the document.
        assert!(!c.accepts(b"} ") && c.accepts(b"}"));
        c.advance(b"}");
        assert!(c.is_complete() && c.can_end() && !c.accepts(b"x") && c.accepts(b""));
        assert!(c.first_bytes().iter().all(|ok| !ok));
    }

    #[test]
    fn text_trigger_applies_after_the_marker_and_resumes() {
        let grammar = Grammar::from_schema(&json!({"type": "array", "items": {"type": "integer"}}));
        let mut c = Constraint::new(grammar, Trigger::Text("<call>".into()), true);
        assert!(c.can_end() && c.allows_silent() && !c.is_active());
        assert!(feed(&mut c, &["Anything {goes} <ca", "ll"]));
        // The piece that completes the marker must continue with a valid document.
        assert!(!c.accepts(b">oops") && c.accepts(b">[1") && c.accepts(b"> ["));
        assert!(feed(&mut c, &[">"]));
        assert!(c.is_active() && !c.can_end() && !c.allows_silent());
        assert!(!c.accepts(b"x") && feed(&mut c, &["[1,", " 2]"]));
        // Back to free text, and the marker works again.
        assert!(!c.is_active() && !c.is_complete() && c.can_end());
        assert!(feed(&mut c, &["</call> text <call>[", "]"]) && !c.is_active());
        assert!(feed(&mut c, &["<call>"]) && !c.accepts(b"{"));
    }

    #[test]
    fn leading_bracket_trigger() {
        let grammar = Grammar::from_schema(&json!({"type": "object", "properties": {"n": {"const": "f"}}, "required": ["n"]}));
        let make = || Constraint::new(grammar.clone(), Trigger::LeadingBracket { skip: Some("<tag>".into()) }, true);

        // Prose: never constrained, even if it contains JSON later.
        let mut c = make();
        assert!(feed(&mut c, &["  Sure", ": {\"x\": 1}"]) && !c.is_active() && c.can_end());

        // A leading brace starts the document, whitespace before it aside.
        let mut c = make();
        assert!(c.accepts(b" \n{\"n\"") && !c.accepts(b"{\"x\"") && !c.accepts(b"["));
        assert!(feed(&mut c, &["\n", "{\"n\": ", "\"f\""]) && c.is_active() && !c.can_end());
        assert!(feed(&mut c, &["}"]) && !c.is_active());
        // Afterwards the output is free.
        assert!(feed(&mut c, &["; {\"anything\""]) && c.can_end());

        // The skippable text may come first, in pieces; anything else like it is prose.
        let mut c = make();
        assert!(feed(&mut c, &[" <ta", "g>\n"]) && !c.is_active() && !c.accepts(b"{\"x") && c.accepts(b"{\"n"));
        let mut c = make();
        assert!(feed(&mut c, &["<tab", "le> {\"x\""]) && !c.is_active());

        // Without `resume` the output ends with the document.
        let mut c = Constraint::new(grammar.clone(), Trigger::LeadingBracket { skip: None }, false);
        assert!(feed(&mut c, &["{\"n\":\"f\"}"]) && c.is_complete() && !c.accepts(b";"));
    }
}

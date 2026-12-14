//! Separating a model's reasoning from its answer.
//!
//! Reasoning models think inside `<think>` ... `</think>` before they answer. Some chat
//! templates open the block at the end of the prompt, others leave that to the model.

/// Text that opens a reasoning block.
pub const OPEN: &str = "<think>";
/// Text that closes it.
pub const CLOSE: &str = "</think>";

/// Whether a rendered prompt leaves the model inside a reasoning block.
pub fn prompt_opens_reasoning(prompt: &str) -> bool {
    prompt.trim_end().ends_with(OPEN)
}

/// Newly generated text, sorted into what is reasoning and what is answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Split {
    pub reasoning: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing but whitespace or the beginning of [`OPEN`] so far.
    Start,
    /// Inside the block; `begun` once its first visible character was passed on.
    Reasoning { begun: bool },
    Answer { begun: bool },
}

/// Splits a reply into reasoning and answer while it is being generated. Whitespace around
/// the reasoning and in front of the answer is dropped.
#[derive(Debug, Clone)]
pub struct ThinkStream {
    state: State,
    /// Text not yet passed on.
    pending: String,
}

impl ThinkStream {
    /// `open`: the prompt already opened the reasoning block.
    pub fn new(open: bool) -> Self {
        Self {
            state: if open { State::Reasoning { begun: false } } else { State::Start },
            pending: String::new(),
        }
    }

    /// Add generated text; returns what can be passed on now.
    pub fn push(&mut self, text: &str) -> Split {
        self.pending.push_str(text);
        let mut out = Split::default();
        loop {
            match self.state {
                State::Start => {
                    let start = self.pending.trim_start();
                    if let Some(rest) = start.strip_prefix(OPEN) {
                        self.pending = rest.to_string();
                        self.state = State::Reasoning { begun: false };
                    } else if OPEN.starts_with(start) {
                        break; // could still become the opening tag
                    } else {
                        self.state = State::Answer { begun: true };
                    }
                }
                State::Reasoning { begun } => {
                    if !begun {
                        self.pending = self.pending.trim_start().to_string();
                        if self.pending.is_empty() {
                            break;
                        }
                        self.state = State::Reasoning { begun: true };
                    }
                    if let Some(at) = self.pending.find(CLOSE) {
                        out.reasoning.push_str(self.pending[..at].trim_end());
                        self.pending.drain(..at + CLOSE.len());
                        self.state = State::Answer { begun: false };
                        continue;
                    }
                    // Hold back what could be the beginning of the closing tag, and
                    // whitespace that may turn out to be trailing.
                    let hold = (0..self.pending.len())
                        .filter(|&i| self.pending.is_char_boundary(i))
                        .find(|&i| CLOSE.starts_with(&self.pending[i..]))
                        .unwrap_or(self.pending.len());
                    let end = self.pending[..hold].trim_end().len();
                    out.reasoning.extend(self.pending.drain(..end));
                    break;
                }
                State::Answer { begun } => {
                    if !begun {
                        self.pending = self.pending.trim_start().to_string();
                        if self.pending.is_empty() {
                            break;
                        }
                        self.state = State::Answer { begun: true };
                    }
                    out.content.push_str(&std::mem::take(&mut self.pending));
                    break;
                }
            }
        }
        out
    }

    /// The reply is complete: returns what was still held back.
    pub fn finish(&mut self) -> Split {
        let rest = std::mem::take(&mut self.pending);
        match self.state {
            State::Reasoning { .. } => Split {
                reasoning: rest.trim_end().to_string(),
                content: String::new(),
            },
            State::Start | State::Answer { .. } => Split {
                reasoning: String::new(),
                content: rest,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `pieces` one by one; returns the reasoning and the answer as a whole.
    fn run(open: bool, pieces: &[&str]) -> (String, String) {
        let mut stream = ThinkStream::new(open);
        let mut all = Split::default();
        let mut add = |s: Split| {
            all.reasoning.push_str(&s.reasoning);
            all.content.push_str(&s.content);
        };
        for piece in pieces {
            add(stream.push(piece));
        }
        add(stream.finish());
        (all.reasoning, all.content)
    }

    fn pair(reasoning: &str, content: &str) -> (String, String) {
        (reasoning.to_string(), content.to_string())
    }

    #[test]
    fn splits_a_block_opened_by_the_prompt() {
        let want = pair("Let me see.\n\n2 + 2 = 4", "Four.");
        assert_eq!(run(true, &["\nLet me see.\n\n2 + 2 = 4\n</think>\n\nFour."]), want);
        // The same text in small pieces, cutting through the tag and the whitespace.
        let pieces = ["\n", "Let me see.", "\n", "\n2 + 2", " = 4", "\n", "</th", "ink>", "\n\n", "Fo", "ur."];
        assert_eq!(run(true, &pieces), want);
        // Text that only looks like the closing tag stays reasoning.
        assert_eq!(run(true, &["a </thin", "g> b", "</think>c"]), pair("a </thing> b", "c"));
    }

    #[test]
    fn splits_a_block_opened_by_the_model() {
        assert_eq!(run(false, &["<thi", "nk>\nhm\n</think>\n\nyes"]), pair("hm", "yes"));
        assert_eq!(run(false, &["\n<think></think>yes"]), pair("", "yes"));
    }

    #[test]
    fn replies_without_reasoning_pass_through() {
        assert_eq!(run(false, &[" plain", " text <think>"]), pair("", " plain text <think>"));
        assert_eq!(run(false, &["<", "thing>"]), pair("", "<thing>"));
        assert_eq!(run(false, &["<thi"]), pair("", "<thi"));
    }

    #[test]
    fn a_reply_cut_off_while_reasoning_has_no_answer() {
        assert_eq!(run(true, &["still thinking \n"]), pair("still thinking", ""));
    }

    #[test]
    fn prompts_ending_in_the_opening_tag_open_reasoning() {
        assert!(prompt_opens_reasoning("<|im_start|>assistant\n<think>\n"));
        assert!(!prompt_opens_reasoning("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(!prompt_opens_reasoning("<|im_start|>assistant\n"));
    }
}

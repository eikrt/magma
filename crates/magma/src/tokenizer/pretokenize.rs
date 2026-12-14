//! Pre-tokenization: splitting text into the words BPE runs on.

use fancy_regex::Regex;

use crate::error::{Error, Result};

/// GPT-2 / default.
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// `o200k`-style splitting used by GPT-4o derived vocabularies (Phi-4, Llama 4).
/// This is the pattern from the upstream `tokenizer.json`.
const GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama 3 family. Pattern from the upstream `tokenizer.json`.
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen 2 family: like Llama 3 but every digit is its own word.
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen 3.5 and Qwen 4: Qwen 2 with combining marks attached to letters.
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct PreTokenizer {
    regex: Regex,
    /// Set for the Llama 3 family, which also starts prompts with BOS unless told otherwise.
    ignore_merges: bool,
}

impl PreTokenizer {
    /// Look up the splitter for a `tokenizer.ggml.pre` value.
    pub fn by_name(name: &str) -> Result<Self> {
        // (pattern, whether a word that is itself a token skips BPE merging)
        let (pattern, ignore_merges) = match name {
            "default" | "gpt-2" => (GPT2, false),
            "gpt-4o" | "llama4" => (GPT4O, false),
            "llama3" | "llama-v3" | "llama-bpe" => (LLAMA3, true),
            "qwen2" | "deepseek-r1-qwen" => (QWEN2, false),
            "qwen35" | "qwen4" => (QWEN35, false),
            other => {
                return Err(Error::Unsupported(format!(
                    "pre-tokenizer `{other}` (supported: default, gpt-2, gpt-4o, llama4, llama3, \
                     llama-v3, llama-bpe, qwen2, deepseek-r1-qwen, qwen35, qwen4)"
                )));
            }
        };
        let regex = Regex::new(pattern)
            .map_err(|e| Error::Tokenizer(format!("pre-tokenizer pattern for `{name}`: {e}")))?;
        Ok(Self {
            regex,
            ignore_merges,
        })
    }

    /// Whether prompts get a BOS token when the model file does not say.
    pub fn add_bos_default(&self) -> bool {
        self.ignore_merges
    }

    /// Whether a word that is a vocabulary entry as a whole becomes that token directly.
    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    /// Split `text` into consecutive words covering all of it.
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut words = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            // A regex engine error (e.g. backtracking limit) is treated like "no match": the
            // rest of the text becomes a single word, so no input is ever dropped.
            let m = self.regex.find_from_pos(text, pos).ok().flatten();
            match m {
                Some(m) if m.end() > m.start() => {
                    if m.start() > pos {
                        words.push(&text[pos..m.start()]);
                    }
                    words.push(m.as_str());
                    pos = m.end();
                }
                _ => {
                    words.push(&text[pos..]);
                    break;
                }
            }
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_splits() {
        let p = PreTokenizer::by_name("gpt-2").unwrap();
        assert_eq!(
            p.split("Hello world's  end 123!"),
            ["Hello", " world", "'s", " ", " end", " 123", "!"]
        );
    }

    #[test]
    fn gpt4o_splits() {
        let p = PreTokenizer::by_name("gpt-4o").unwrap();
        assert_eq!(
            p.split("Hello World's 12345\n\nfoo  bar"),
            ["Hello", " World's", " ", "123", "45", "\n\n", "foo", " ", " bar"]
        );
        // Everything is covered, including scripts without case.
        let text = "naïve 日本語 🙂\t x";
        assert_eq!(p.split(text).concat(), text);
    }

    #[test]
    fn llama3_and_qwen2_differ_in_digit_grouping() {
        let text = "I'M at 12345 Main St.\n\nok";
        let l = PreTokenizer::by_name("llama-bpe").unwrap();
        assert_eq!(l.split(text), ["I", "'M", " at", " ", "123", "45", " Main", " St", ".\n\n", "ok"]);
        assert!(l.ignore_merges());
        let q = PreTokenizer::by_name("qwen2").unwrap();
        assert_eq!(
            q.split(text),
            ["I", "'M", " at", " ", "1", "2", "3", "4", "5", " Main", " St", ".\n\n", "ok"]
        );
        assert!(!q.ignore_merges());
    }

    #[test]
    fn unknown_name_is_an_error() {
        assert!(PreTokenizer::by_name("nope").is_err());
    }
}

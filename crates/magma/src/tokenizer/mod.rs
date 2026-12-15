//! Byte-level BPE tokenizer driven by the `tokenizer.ggml.*` metadata (`gpt2` model type).
//!
//! Token texts in the vocabulary use the GPT-2 byte encoding: every byte of the original text
//! is represented by one printable code point (see [`byte_to_char`]).

mod pretokenize;

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

pub use pretokenize::PreTokenizer;

pub type TokenId = u32;

/// `tokenizer.ggml.token_type` values.
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

/// Texts that end a model's turn in common chat formats. A token with one of these texts,
/// if it is a special token, stops generation in addition to the declared EOS/EOT ids.
const END_OF_TURN_TEXTS: &[&str] = &[
    "<|endoftext|>",
    "<|end|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<end_of_turn>",
    "<|end_of_text|>",
    "<|end▁of▁sentence|>",
];

/// The GPT-2 byte-to-unicode table: printable Latin-1 bytes map to themselves, everything
/// else to consecutive code points from U+0100.
pub(crate) fn byte_to_char() -> [char; 256] {
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut table = ['\0'; 256];
    let mut n = 0;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).expect("latin-1")
        } else {
            n += 1;
            char::from_u32(256 + n - 1).expect("BMP")
        };
    }
    table
}

/// Raw vocabulary data, as found in `tokenizer.ggml.*` metadata.
#[derive(Debug, Clone, Default)]
pub struct Vocab {
    /// Token texts in byte-encoded form.
    pub texts: Vec<String>,
    /// `tokenizer.ggml.token_type` per token (1 normal, 3 control, 4 user-defined, ...).
    pub types: Vec<i64>,
    /// BPE merges as `"left right"`, highest priority first.
    pub merges: Vec<String>,
    /// Pre-tokenizer name (`tokenizer.ggml.pre`).
    pub pre: String,
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub eot: Option<TokenId>,
    pub unknown: Option<TokenId>,
    /// Whether prompts start with the BOS token; `None` uses the pre-tokenizer's default.
    pub add_bos: Option<bool>,
    pub chat_template: Option<String>,
}

pub struct Tokenizer {
    /// Token text as stored in the file (byte-encoded for ordinary tokens).
    texts: Vec<String>,
    /// Raw bytes each token decodes to.
    pieces: Vec<Vec<u8>>,
    special: Vec<bool>,
    text_to_id: HashMap<String, TokenId>,
    /// `"left right"` -> merge priority (lower merges first).
    merge_rank: HashMap<String, u32>,
    /// Special tokens to recognise in input text, longest first.
    special_by_len: Vec<TokenId>,
    byte_chars: [char; 256],
    pre: PreTokenizer,
    bos: Option<TokenId>,
    eos: Option<TokenId>,
    unknown: Option<TokenId>,
    add_bos: bool,
    end_tokens: Vec<TokenId>,
    chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let model = gguf.str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::Unsupported(format!(
                "tokenizer model `{model}` (supported: gpt2 byte-level BPE)"
            )));
        }
        let texts = gguf.strings("tokenizer.ggml.tokens")?.to_vec();
        let types = match gguf.get("tokenizer.ggml.token_type") {
            Some(_) => gguf.array("tokenizer.ggml.token_type")?.to_i64().ok_or_else(|| {
                Error::InvalidModel("tokenizer.ggml.token_type is not an integer array".into())
            })?,
            None => vec![1; texts.len()],
        };
        let token_key = |key: &str| -> Result<Option<TokenId>> {
            match gguf.get(key) {
                None => Ok(None),
                Some(_) => Ok(Some(gguf.u32(key)?)),
            }
        };
        Self::from_parts(Vocab {
            texts,
            types,
            merges: gguf.strings("tokenizer.ggml.merges")?.to_vec(),
            pre: gguf
                .get("tokenizer.ggml.pre")
                .and_then(|v| v.as_str())
                .unwrap_or("default")
                .to_string(),
            bos: token_key("tokenizer.ggml.bos_token_id")?,
            eos: token_key("tokenizer.ggml.eos_token_id")?,
            eot: token_key("tokenizer.ggml.eot_token_id")?,
            unknown: token_key("tokenizer.ggml.unknown_token_id")?,
            add_bos: match gguf.get("tokenizer.ggml.add_bos_token") {
                Some(_) => Some(gguf.bool("tokenizer.ggml.add_bos_token")?),
                None => None,
            },
            chat_template: gguf
                .get("tokenizer.chat_template")
                .and_then(|v| v.as_str())
                .map(str::to_string),
        })
    }

    /// Build a tokenizer from vocabulary data, validating it.
    pub fn from_parts(vocab: Vocab) -> Result<Self> {
        let Vocab {
            texts,
            types,
            merges,
            pre,
            bos,
            eos,
            eot,
            unknown,
            add_bos,
            chat_template,
        } = vocab;
        let pre = PreTokenizer::by_name(&pre)?;
        let add_bos = add_bos.unwrap_or(pre.add_bos_default());
        let n = texts.len();
        if n == 0 || n > u32::MAX as usize {
            return Err(Error::InvalidModel(format!("vocabulary has {n} tokens")));
        }
        if types.len() != n {
            return Err(Error::InvalidModel(format!(
                "{} token types for {n} tokens",
                types.len()
            )));
        }
        for (name, id) in [("bos", bos), ("eos", eos), ("eot", eot), ("unknown", unknown)] {
            if let Some(id) = id.filter(|&id| id as usize >= n) {
                return Err(Error::InvalidModel(format!(
                    "{name} token id {id} is outside the vocabulary of {n} tokens"
                )));
            }
        }
        let special: Vec<bool> = types
            .iter()
            .map(|&t| t == TYPE_CONTROL || t == TYPE_USER_DEFINED)
            .collect();

        let byte_chars = byte_to_char();
        let char_to_byte: HashMap<char, u8> = byte_chars
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();

        let mut pieces = Vec::with_capacity(n);
        let mut text_to_id = HashMap::with_capacity(n);
        for (id, text) in texts.iter().enumerate() {
            let piece = if special[id] {
                text.as_bytes().to_vec()
            } else {
                let mut bytes = Vec::with_capacity(text.len());
                for c in text.chars() {
                    match char_to_byte.get(&c) {
                        Some(&b) => bytes.push(b),
                        // Not a byte-encoded character; keep it verbatim.
                        None => bytes.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
                    }
                }
                bytes
            };
            pieces.push(piece);
            // On duplicate texts the first id wins, like a forward scan would.
            text_to_id.entry(text.clone()).or_insert(id as TokenId);
        }

        let mut merge_rank = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.into_iter().enumerate() {
            merge_rank.entry(m).or_insert(rank as u32);
        }

        let mut special_by_len: Vec<TokenId> = (0..n)
            .filter(|&i| special[i] && !texts[i].is_empty())
            .map(|i| i as TokenId)
            .collect();
        special_by_len.sort_by_key(|&id| (std::cmp::Reverse(texts[id as usize].len()), id));

        let mut end_tokens: Vec<TokenId> = eos.into_iter().chain(eot).collect();
        for text in END_OF_TURN_TEXTS {
            if let Some(&id) = text_to_id.get(*text) {
                if special[id as usize] {
                    end_tokens.push(id);
                }
            }
        }
        end_tokens.sort_unstable();
        end_tokens.dedup();

        if add_bos && bos.is_none() {
            return Err(Error::InvalidModel(
                "add_bos_token is set but there is no bos_token_id".into(),
            ));
        }

        Ok(Self {
            texts,
            pieces,
            special,
            text_to_id,
            merge_rank,
            special_by_len,
            byte_chars,
            pre,
            bos,
            eos,
            unknown,
            add_bos,
            end_tokens,
            chat_template,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    pub fn bos(&self) -> Option<TokenId> {
        self.bos
    }

    pub fn eos(&self) -> Option<TokenId> {
        self.eos
    }

    /// Whether the model expects a BOS token at the start of a prompt.
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    /// Tokens that end generation.
    pub fn end_tokens(&self) -> &[TokenId] {
        &self.end_tokens
    }

    pub fn is_end(&self, id: TokenId) -> bool {
        self.end_tokens.binary_search(&id).is_ok()
    }

    pub fn is_special(&self, id: TokenId) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// The vocabulary text of a token (byte-encoded form), for diagnostics.
    pub fn token_text(&self, id: TokenId) -> Option<&str> {
        self.texts.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, text: &str) -> Option<TokenId> {
        self.text_to_id.get(text).copied()
    }

    /// Raw bytes a token contributes to the output. Empty for out-of-range ids.
    pub fn piece(&self, id: TokenId) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// Tokenize `text`.
    ///
    /// * `add_special`: prepend BOS if the model asks for it.
    /// * `parse_special`: recognise special tokens (e.g. `<|user|>`) written out in the text.
    ///   Leave this off for untrusted text that must not be able to inject control tokens.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        if add_special && self.add_bos {
            out.extend(self.bos);
        }
        if parse_special {
            for fragment in self.split_special(text) {
                match fragment {
                    Fragment::Text(t) => self.encode_plain(t, &mut out),
                    Fragment::Token(id) => out.push(id),
                }
            }
        } else {
            self.encode_plain(text, &mut out);
        }
        out
    }

    /// Decode tokens to text, replacing invalid UTF-8 with U+FFFD.
    pub fn decode(&self, tokens: &[TokenId], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if skip_special && self.is_special(t) {
                continue;
            }
            bytes.extend_from_slice(self.piece(t));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn split_special<'a>(&self, text: &'a str) -> Vec<Fragment<'a>> {
        let mut fragments = vec![Fragment::Text(text)];
        if !text.contains('<') && self.special_by_len.len() > 16 {
            // Fast path: virtually every special token starts with '<'. Only taken when it
            // is certain to be right.
            if self
                .special_by_len
                .iter()
                .all(|&id| self.texts[id as usize].contains('<'))
            {
                return fragments;
            }
        }
        for &id in &self.special_by_len {
            let needle = self.texts[id as usize].as_str();
            if !text.contains(needle) {
                continue;
            }
            let mut next = Vec::with_capacity(fragments.len() + 2);
            for f in fragments {
                let Fragment::Text(mut rest) = f else {
                    next.push(f);
                    continue;
                };
                while let Some(pos) = rest.find(needle) {
                    if pos > 0 {
                        next.push(Fragment::Text(&rest[..pos]));
                    }
                    next.push(Fragment::Token(id));
                    rest = &rest[pos + needle.len()..];
                }
                if !rest.is_empty() {
                    next.push(Fragment::Text(rest));
                }
            }
            fragments = next;
        }
        fragments
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut symbols: Vec<String> = Vec::new();
        let mut key = String::new();
        for word in self.pre.split(text) {
            symbols.clear();
            symbols.extend(
                word.bytes()
                    .map(|b| self.byte_chars[b as usize].to_string()),
            );
            if self.pre.ignore_merges() {
                let whole: String = symbols.concat();
                if let Some(&id) = self.text_to_id.get(&whole) {
                    out.push(id);
                    continue;
                }
            }
            self.merge(&mut symbols, &mut key);
            for sym in &symbols {
                match self.text_to_id.get(sym) {
                    Some(&id) => out.push(id),
                    None => {
                        // No token for the merged symbol: fall back to its single characters.
                        for c in sym.chars() {
                            let id = self
                                .text_to_id
                                .get(c.encode_utf8(&mut [0; 4]) as &str)
                                .copied()
                                .or(self.unknown);
                            out.extend(id);
                        }
                    }
                }
            }
        }
    }

    /// Apply BPE merges in rank order (lowest rank first, leftmost on ties).
    fn merge(&self, symbols: &mut Vec<String>, key: &mut String) {
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len() - 1 {
                key.clear();
                key.push_str(&symbols[i]);
                key.push(' ');
                key.push_str(&symbols[i + 1]);
                if let Some(&rank) = self.merge_rank.get(key.as_str()) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let right = symbols.remove(i + 1);
            symbols[i].push_str(&right);
        }
    }
}

enum Fragment<'a> {
    Text(&'a str),
    Token(TokenId),
}

/// Incremental detokenizer for streaming: yields text as soon as it is complete UTF-8, holding
/// back the bytes of a character that is still split across tokens.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one token's bytes; returns the text that became available.
    pub fn push(&mut self, piece: &[u8]) -> String {
        self.pending.extend_from_slice(piece);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).expect("validated prefix"));
                    match e.error_len() {
                        // A definitely-invalid sequence: replace it and keep going.
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                        // An incomplete character at the end: wait for more bytes.
                        None => {
                            self.pending.drain(..valid);
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// Flush whatever is left at end of stream.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_matches_gpt2() {
        let t = byte_to_char();
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b' ' as usize], '\u{120}'); // Ġ
        assert_eq!(t[b'\n' as usize], '\u{10A}'); // Ċ
        assert_eq!(t[0], '\u{100}');
        assert_eq!(t[0xAD], '\u{143}');
        let mut seen = std::collections::HashSet::new();
        assert!(t.iter().all(|c| seen.insert(*c)), "mapping must be injective");
    }

    /// Bytes a-z and space as single tokens, a few merges, and special tokens.
    fn tiny() -> Tokenizer {
        let mut texts: Vec<String> = ('a'..='z').map(String::from).collect();
        texts.push("\u{120}".into()); // 26: space
        texts.extend(["ab", "abc", "\u{120}ab", "<|end|>", "<s>", "<|user|>"].map(String::from)); // 27..=32
        let mut types = vec![1; texts.len()];
        types[30] = 3;
        types[31] = 3;
        types[32] = 4;
        Tokenizer::from_parts(Vocab {
            texts,
            types,
            merges: ["a b", "ab c", "\u{120} ab"].map(String::from).to_vec(),
            pre: "gpt-2".into(),
            bos: Some(31),
            eos: Some(30),
            add_bos: Some(true),
            ..Vocab::default()
        })
        .unwrap()
    }

    #[test]
    fn bpe_merges_in_rank_order() {
        let t = tiny();
        // "abc" -> a b c -> ab c -> abc; " ab" -> Ġ a b -> Ġ ab -> Ġab; " abd" -> Ġab d
        assert_eq!(t.encode("abc ab abd", false, false), [28, 29, 29, 3]);
        assert_eq!(t.decode(&[28, 29, 29, 3], false), "abc ab abd");
        // No merge applies across "b a": single tokens remain.
        assert_eq!(t.encode("ba", false, false), [1, 0]);
    }

    #[test]
    fn special_tokens_and_bos() {
        let t = tiny();
        assert_eq!(t.encode("<|user|>ab<|end|>", true, true), [31, 32, 27, 30]);
        // Without special parsing the markers are ordinary text (unknown bytes are dropped
        // because this vocabulary has no tokens for them).
        let plain = t.encode("<|end|>ab", false, false);
        assert!(!plain.contains(&30) && plain.ends_with(&[27]), "{plain:?}");
        assert!(t.is_end(30) && !t.is_end(27));
        assert!(t.is_special(32) && !t.is_special(0));
        assert_eq!(t.decode(&[31, 27, 30], true), "ab");
        assert_eq!(t.piece(9999), b"");
    }

    #[test]
    fn invalid_vocabularies_are_rejected() {
        let base = || Vocab {
            texts: vec!["a".into()],
            types: vec![1],
            pre: "gpt-2".into(),
            ..Vocab::default()
        };
        assert!(Tokenizer::from_parts(base()).is_ok());
        assert!(Tokenizer::from_parts(Vocab { eos: Some(1), ..base() }).is_err());
        assert!(Tokenizer::from_parts(Vocab { types: vec![], ..base() }).is_err());
        assert!(Tokenizer::from_parts(Vocab { add_bos: Some(true), ..base() }).is_err());
        assert!(Tokenizer::from_parts(Vocab { pre: "?".into(), ..base() }).is_err());
        assert!(Tokenizer::from_parts(Vocab { texts: vec![], types: vec![], ..base() }).is_err());
    }

    #[test]
    fn stream_decoder_holds_split_characters() {
        let mut d = StreamDecoder::new();
        let bytes = "aé€".as_bytes(); // 1 + 2 + 3 bytes
        assert_eq!(d.push(&bytes[..2]), "a");
        assert_eq!(d.push(&bytes[2..4]), "é");
        assert_eq!(d.push(&bytes[4..]), "€");
        assert_eq!(d.push(&[0xFF, b'x']), "\u{FFFD}x");
        assert_eq!(d.push(&[0xE2]), "");
        assert_eq!(d.finish(), "\u{FFFD}");
    }
}

//! A generation session: one sequence, its KV cache, and the decode loop.

use std::time::{Duration, Instant};

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::sampler::{Sampler, SamplerParams};
use crate::tokenizer::{StreamDecoder, TokenId, Tokenizer};

#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Upper bound on generated tokens; generation also stops when the context is full.
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    /// Generation stops before any of these strings would be emitted.
    pub stop: Vec<String>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampler: SamplerParams::default(),
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced an end-of-turn token.
    EndToken,
    /// A stop string was generated.
    StopString,
    /// `max_tokens` was reached.
    MaxTokens,
    /// The context window is full.
    ContextFull,
    /// The callback asked to stop.
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct GenerateOutput {
    pub text: String,
    pub tokens: Vec<TokenId>,
    pub stop_reason: StopReason,
    pub prompt_tokens: usize,
    /// Prompt tokens that were already in the KV cache and not re-evaluated.
    pub cached_tokens: usize,
    pub prompt_time: Duration,
    pub generate_time: Duration,
}

pub struct Session {
    backend: Box<dyn Backend>,
    /// Tokens currently held in the backend's cache, in order.
    tokens: Vec<TokenId>,
}

impl Session {
    pub fn new(backend: Box<dyn Backend>) -> Self {
        Self {
            backend,
            tokens: Vec::new(),
        }
    }

    pub fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    pub fn clear(&mut self) {
        self.backend.truncate(0);
        self.tokens.clear();
    }

    /// Make the cache hold exactly `prompt` and return the logits after its last token.
    /// Returns the logits and how many leading tokens were reused from the cache.
    pub fn prime(&mut self, prompt: &[TokenId]) -> Result<(Vec<f32>, usize)> {
        match self.prime_with(prompt, || true)? {
            Some(result) => Ok(result),
            None => unreachable!("the callback never cancels"),
        }
    }

    /// [`Session::prime`] with a callback that is polled between batches; returning `false`
    /// stops early and yields `None` (the cache then holds a prefix of `prompt`).
    pub fn prime_with(
        &mut self,
        prompt: &[TokenId],
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<Option<(Vec<f32>, usize)>> {
        if prompt.is_empty() {
            return Err(Error::InvalidInput("the prompt is empty".into()));
        }
        if prompt.len() > self.backend.n_ctx() {
            return Err(Error::InvalidInput(format!(
                "the prompt has {} tokens but the context size is {}",
                prompt.len(),
                self.backend.n_ctx()
            )));
        }
        let common = self
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        // At least the last token must be evaluated to obtain logits.
        let keep = common.min(prompt.len() - 1);
        self.truncate(keep);

        let mut logits = Vec::new();
        for chunk in prompt[keep..].chunks(self.backend.max_batch().max(1)) {
            if !keep_going() {
                return Ok(None);
            }
            logits = self.eval(chunk)?;
        }
        Ok(Some((logits, keep)))
    }

    fn truncate(&mut self, n: usize) {
        self.backend.truncate(n);
        self.tokens.truncate(n);
    }

    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        match self.backend.eval(tokens) {
            Ok(logits) => {
                self.tokens.extend_from_slice(tokens);
                Ok(logits)
            }
            Err(e) => {
                // Keep the bookkeeping aligned with whatever the backend still holds.
                self.tokens.truncate(self.backend.n_past());
                Err(e)
            }
        }
    }

    /// Evaluate `prompt` (reusing any cached prefix) and generate a continuation.
    ///
    /// `on_text` is called between prompt batches and after every generated token with the
    /// text that became final (often empty: text is withheld while it could still turn out to
    /// be part of a stop string or an incomplete character). Returning `false` cancels.
    pub fn generate(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &[TokenId],
        params: &GenerateParams,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<GenerateOutput> {
        let start = Instant::now();
        let primed = self.prime_with(prompt, || on_text(""))?;
        let prompt_time = start.elapsed();
        let Some((mut logits, cached_tokens)) = primed else {
            return Ok(GenerateOutput {
                text: String::new(),
                tokens: Vec::new(),
                stop_reason: StopReason::Cancelled,
                prompt_tokens: prompt.len(),
                cached_tokens: 0,
                prompt_time,
                generate_time: Duration::ZERO,
            });
        };
        let gen_start = Instant::now();

        let mut sampler = Sampler::new(params.sampler.clone());
        let mut decoder = StreamDecoder::new();
        let mut stops = StopMatcher::new(&params.stop);
        let mut text = String::new();
        let mut generated = Vec::new();

        let stop_reason = 'decode: loop {
            if generated.len() >= params.max_tokens {
                break StopReason::MaxTokens;
            }
            let token = sampler.sample(&logits, &self.tokens);
            if tokenizer.is_end(token) {
                break StopReason::EndToken;
            }
            generated.push(token);

            // Special tokens other than end-of-turn carry no user-visible text.
            let (emit, stopped) = if tokenizer.is_special(token) {
                (String::new(), false)
            } else {
                stops.push(&decoder.push(tokenizer.piece(token)))
            };
            text.push_str(&emit);
            if !on_text(&emit) {
                break 'decode StopReason::Cancelled;
            }
            if stopped {
                break StopReason::StopString;
            }

            if self.backend.n_past() >= self.backend.n_ctx() {
                break StopReason::ContextFull;
            }
            logits = self.eval(&[token])?;
        };

        // Flush text that was held back, unless a stop string ended the run.
        if !matches!(stop_reason, StopReason::StopString | StopReason::Cancelled) {
            let (tail, stopped) = stops.push(&decoder.finish());
            let rest = if stopped { tail } else { tail + &stops.finish() };
            if !rest.is_empty() {
                text.push_str(&rest);
                on_text(&rest);
            }
        }

        Ok(GenerateOutput {
            text,
            tokens: generated,
            stop_reason,
            prompt_tokens: prompt.len(),
            cached_tokens,
            prompt_time,
            generate_time: gen_start.elapsed(),
        })
    }
}

/// Withholds text that might be the beginning of a stop string until it is known not to be.
struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            held: String::new(),
        }
    }

    /// Returns the text that can be emitted now and whether a stop string was hit.
    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.held.push_str(piece);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..at].to_string();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest suffix that is a proper prefix of some stop string.
        let mut hold_from = self.held.len();
        for (i, _) in self.held.char_indices() {
            let suffix = &self.held[i..];
            if self.stops.iter().any(|s| s.len() > suffix.len() && s.starts_with(suffix)) {
                hold_from = i;
                break;
            }
        }
        let out = self.held[..hold_from].to_string();
        self.held.drain(..hold_from);
        (out, false)
    }

    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_matcher_holds_partial_matches() {
        let mut m = StopMatcher::new(&["</s>".to_string(), "STOP".to_string()]);
        assert_eq!(m.push("hello <"), ("hello ".to_string(), false));
        assert_eq!(m.push("/"), (String::new(), false));
        assert_eq!(m.push("b> ST"), ("</b> ".to_string(), false));
        assert_eq!(m.push("OP tail"), (String::new(), true));

        let mut m = StopMatcher::new(&["\n\n".to_string()]);
        assert_eq!(m.push("a\n"), ("a".to_string(), false));
        assert_eq!(m.finish(), "\n");
    }

    #[test]
    fn stop_matcher_without_stops_passes_through() {
        let mut m = StopMatcher::new(&[String::new()]);
        assert_eq!(m.push("abc"), ("abc".to_string(), false));
    }

    /// A backend whose logits always favour `(last token + 1) % n_vocab`.
    struct Counting {
        n_vocab: usize,
        n_ctx: usize,
        n_past: usize,
        evals: Vec<usize>,
    }

    impl Backend for Counting {
        fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            crate::backend::check_eval_args(tokens, self.n_past, self.n_ctx, self.n_vocab)?;
            self.n_past += tokens.len();
            self.evals.push(tokens.len());
            let mut logits = vec![0.0; self.n_vocab];
            logits[(*tokens.last().unwrap() as usize + 1) % self.n_vocab] = 1.0;
            Ok(logits)
        }
        fn n_past(&self) -> usize {
            self.n_past
        }
        fn n_ctx(&self) -> usize {
            self.n_ctx
        }
        fn truncate(&mut self, n: usize) {
            self.n_past = self.n_past.min(n);
        }
        fn max_batch(&self) -> usize {
            4
        }
        fn name(&self) -> &'static str {
            "counting"
        }
    }

    /// Tokens 0..=25 are the letters a..z, 26 is the end-of-turn token.
    fn alphabet() -> Tokenizer {
        let mut texts: Vec<String> = ('a'..='z').map(String::from).collect();
        texts.push("<|end|>".into());
        let mut types = vec![1; 26];
        types.push(3);
        Tokenizer::from_parts(crate::tokenizer::Vocab {
            texts,
            types,
            pre: "gpt-2".into(),
            eos: Some(26),
            ..Default::default()
        })
        .unwrap()
    }

    fn counting(n_ctx: usize) -> Session {
        Session::new(Box::new(Counting {
            n_vocab: 27,
            n_ctx,
            n_past: 0,
            evals: Vec::new(),
        }))
    }

    fn greedy(max_tokens: usize, stop: &[&str]) -> GenerateParams {
        GenerateParams {
            max_tokens,
            sampler: SamplerParams::greedy(),
            stop: stop.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn generate_stops_for_each_reason() {
        let tok = alphabet();
        let run = |n_ctx, prompt: &[TokenId], params: &GenerateParams| {
            let mut streamed = String::new();
            let out = counting(n_ctx)
                .generate(&tok, prompt, params, |t| {
                    streamed.push_str(t);
                    true
                })
                .unwrap();
            assert_eq!(streamed, out.text, "streamed text must equal the returned text");
            out
        };

        // The backend counts upwards: after 'w' come x, y, z and then the end token.
        let out = run(64, &[22], &greedy(100, &[]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("xyz", StopReason::EndToken));
        assert_eq!((out.tokens.as_slice(), out.prompt_tokens), (&[23, 24, 25][..], 1));

        let out = run(64, &[0], &greedy(3, &[]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("bcd", StopReason::MaxTokens));

        let out = run(64, &[0], &greedy(0, &[]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("", StopReason::MaxTokens));

        // The stop string is not part of the output, and text before it is.
        let out = run(64, &[0], &greedy(100, &["ef", "zzz"]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("bcd", StopReason::StopString));

        // A partial stop match at the very end is released.
        let out = run(64, &[22], &greedy(100, &["zq"]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("xyz", StopReason::EndToken));

        // Context of 4: one prompt token plus three generated ones fit; the last generated
        // token is returned but cannot be evaluated.
        let out = run(4, &[0], &greedy(100, &[]));
        assert_eq!((out.text.as_str(), out.stop_reason), ("bcde", StopReason::ContextFull));
    }

    #[test]
    fn generate_can_be_cancelled() {
        let tok = alphabet();
        let mut session = counting(64);
        let mut calls = 0;
        let out = session
            .generate(&tok, &[0], &greedy(100, &[]), |_| {
                calls += 1;
                calls < 4 // one call for the prompt batch, then three tokens
            })
            .unwrap();
        assert_eq!(out.stop_reason, StopReason::Cancelled);
        assert_eq!(out.text, "bcd");
        assert_eq!(session.backend().n_past(), session.tokens().len());

        // Cancelling before the prompt is evaluated generates nothing.
        let out = session.generate(&tok, &[5, 6], &greedy(100, &[]), |_| false).unwrap();
        assert_eq!((out.stop_reason, out.tokens.len()), (StopReason::Cancelled, 0));
    }

    #[test]
    fn prime_reuses_the_common_prefix_and_batches() {
        let backend = Counting {
            n_vocab: 50,
            n_ctx: 32,
            n_past: 0,
            evals: Vec::new(),
        };
        let mut s = Session::new(Box::new(backend));
        let (logits, reused) = s.prime(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(logits[7], 1.0);
        assert_eq!(s.tokens(), [1, 2, 3, 4, 5, 6]);

        // Same prefix, different tail: only the tail is evaluated.
        let (_, reused) = s.prime(&[1, 2, 3, 9, 9]).unwrap();
        assert_eq!(reused, 3);
        assert_eq!(s.tokens(), [1, 2, 3, 9, 9]);

        // Identical prompt: the last token is still re-evaluated for its logits.
        let (logits, reused) = s.prime(&[1, 2, 3, 9, 9]).unwrap();
        assert_eq!(reused, 4);
        assert_eq!(logits[10], 1.0);

        assert!(s.prime(&[]).is_err());
        assert!(s.prime(&[0; 33]).is_err());
        assert!(s.prime(&[99]).is_err());
        assert_eq!(s.backend().n_past(), s.tokens().len());
    }
}

//! A generation session: one sequence, its KV cache, and the decode loop.

use std::time::{Duration, Instant};

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::sampler::{Sampler, SamplerParams};
use crate::grammar::Constraint;
use crate::tokenizer::{StreamDecoder, TokenId, Tokenizer};

#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Upper bound on generated tokens; generation also stops when the context is full.
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    /// Generation stops before any of these strings would be emitted.
    pub stop: Vec<String>,
    /// Special tokens whose text is part of the output (e.g. tool-call markers); all other
    /// special tokens are generated silently.
    pub visible_special: Vec<TokenId>,
    /// Restricts what may be generated (e.g. to JSON of some schema). When the constraint
    /// is fulfilled and nothing may follow, generation stops as with an end token.
    pub constraint: Option<Constraint>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampler: SamplerParams::default(),
            stop: Vec::new(),
            visible_special: Vec::new(),
            constraint: None,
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
        // The backend may have to go back further than asked.
        let keep = self.truncate(common.min(prompt.len() - 1));

        // A backend that can only go back to saved positions saves the one before the last
        // token: the next prompt usually repeats this one or continues it, and either way
        // evaluation resumes there.
        let rest = &prompt[keep..];
        let (head, last) = rest.split_at(rest.len() - usize::from(self.backend.keeps_checkpoints()));
        let mut logits = Vec::new();
        for chunk in head.chunks(self.backend.max_batch().max(1)) {
            if !keep_going() {
                return Ok(None);
            }
            logits = self.eval(chunk)?;
        }
        if !last.is_empty() {
            self.backend.checkpoint();
            logits = self.eval(last)?;
        }
        Ok(Some((logits, keep)))
    }

    /// Cut the cache back to at most `n` tokens; returns how many remain.
    fn truncate(&mut self, n: usize) -> usize {
        self.backend.truncate(n);
        let kept = self.backend.n_past().min(n);
        self.tokens.truncate(kept);
        kept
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
        let mut constraint = params.constraint.clone();
        // Special tokens other than end-of-turn carry no user-visible text.
        let is_hidden = |token: TokenId| tokenizer.is_special(token) && !params.visible_special.contains(&token);

        let stop_reason = 'decode: loop {
            if generated.len() >= params.max_tokens {
                break StopReason::MaxTokens;
            }
            let mut token = sampler.sample(&logits, &self.tokens);
            if let Some(c) = &constraint {
                if c.is_complete() {
                    break StopReason::EndToken;
                }
                let allowed = |token: TokenId| {
                    if tokenizer.is_end(token) {
                        c.can_end()
                    } else if is_hidden(token) {
                        c.allows_silent()
                    } else {
                        c.accepts(tokenizer.piece(token))
                    }
                };
                // Usually the model's own choice is fine. Only when it is not, the whole
                // vocabulary is filtered and the choice repeated among what is allowed.
                if !allowed(token) {
                    let first = c.first_bytes();
                    let likely = |token: TokenId| tokenizer.piece(token).first().is_none_or(|&b| first[b as usize]);
                    for (id, logit) in logits.iter_mut().enumerate() {
                        let id = id as TokenId;
                        if logit.is_finite() && !(likely(id) && allowed(id)) {
                            *logit = f32::NEG_INFINITY;
                        }
                    }
                    if !logits.iter().any(|l| l.is_finite()) {
                        // Nothing in the vocabulary can continue the output.
                        break StopReason::EndToken;
                    }
                    token = sampler.sample(&logits, &self.tokens);
                }
            }
            if tokenizer.is_end(token) {
                break StopReason::EndToken;
            }
            generated.push(token);

            let hidden = is_hidden(token);
            if let (Some(c), false) = (&mut constraint, hidden) {
                c.advance(tokenizer.piece(token));
            }
            let (emit, stopped) = if hidden {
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

    /// A backend that, like a model with recurrent layers, can only go back to positions
    /// it saved.
    #[derive(Default)]
    struct Saving {
        n_past: usize,
        saved: Vec<usize>,
        evals: Vec<usize>,
    }

    impl Backend for Saving {
        fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            self.n_past += tokens.len();
            self.evals.push(tokens.len());
            Ok(vec![0.0; 50])
        }
        fn n_past(&self) -> usize {
            self.n_past
        }
        fn n_ctx(&self) -> usize {
            100
        }
        fn truncate(&mut self, n: usize) {
            if n < self.n_past {
                self.saved.retain(|&at| at <= n);
                self.n_past = self.saved.last().copied().unwrap_or(0);
            }
        }
        fn checkpoint(&mut self) {
            self.saved.retain(|&at| at < self.n_past);
            self.saved.push(self.n_past);
        }
        fn keeps_checkpoints(&self) -> bool {
            true
        }
        fn max_batch(&self) -> usize {
            4
        }
        fn name(&self) -> &'static str {
            "saving"
        }
    }

    #[test]
    fn prime_resumes_from_saved_positions() {
        let mut s = Session::new(Box::<Saving>::default());
        let first: Vec<TokenId> = (1..=6).collect();
        assert_eq!(s.prime(&first).unwrap().1, 0);

        // The same prompt again: only its last token is evaluated.
        assert_eq!(s.prime(&first).unwrap().1, 5);
        // A longer one continues where the cache ends: nothing has to be taken back.
        let longer: Vec<TokenId> = (1..=9).collect();
        assert_eq!(s.prime(&longer).unwrap().1, 6);
        assert_eq!(s.tokens(), longer);
        // Diverging between two saved positions goes back to the earlier one...
        assert_eq!(s.prime(&[1, 2, 3, 4, 5, 6, 7, 40, 41]).unwrap().1, 5);
        // ...and before all of them, to the start.
        assert_eq!(s.prime(&[1, 2, 3, 30]).unwrap().1, 0);
        assert_eq!(s.tokens(), [1, 2, 3, 30]);
        assert_eq!(s.backend().n_past(), 4);
    }

    /// A backend with the same logits at every step: token `i` scores `-i`.
    struct Fixed {
        n_vocab: usize,
        n_past: usize,
    }

    impl Backend for Fixed {
        fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            self.n_past += tokens.len();
            Ok((0..self.n_vocab).map(|i| -(i as f32)).collect())
        }
        fn n_past(&self) -> usize {
            self.n_past
        }
        fn n_ctx(&self) -> usize {
            1000
        }
        fn truncate(&mut self, n: usize) {
            self.n_past = self.n_past.min(n);
        }
        fn max_batch(&self) -> usize {
            8
        }
        fn name(&self) -> &'static str {
            "fixed"
        }
    }

    #[test]
    fn constraint_steers_generation() {
        use crate::grammar::{Constraint, Grammar, Trigger};
        // In order of the model's (fixed) preference. Unconstrained it would write "x" forever.
        let texts = ["x", "<|hidden|>", "{", "\"a\"", ":", "}", "1", "<|end|>", "<go>"];
        let tokenizer = Tokenizer::from_parts(crate::tokenizer::Vocab {
            texts: texts.map(String::from).to_vec(),
            types: vec![1, 3, 1, 1, 1, 1, 1, 3, 1],
            pre: "gpt-2".into(),
            eos: Some(7),
            ..Default::default()
        })
        .unwrap();
        let session = || Session::new(Box::new(Fixed { n_vocab: 9, n_past: 0 }));
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
        let grammar = Grammar::from_schema(&schema);

        // Whole output: the best allowed token at each step; stops when the object closes.
        let mut params = greedy(50, &[]);
        params.constraint = Some(Constraint::whole_output(grammar.clone()));
        let out = session().generate(&tokenizer, &[0], &params, |_| true).unwrap();
        assert_eq!(out.text, "{\"a\":1}");
        assert_eq!(out.tokens, [2, 3, 4, 6, 5]);
        assert_eq!(out.stop_reason, StopReason::EndToken);

        // Triggered: free until the marker (prompt tokens do not count), constrained after it,
        // free again afterwards.
        params.constraint = Some(Constraint::new(grammar.clone(), Trigger::Text("<go>".into()), true));
        params.max_tokens = 3;
        let out = session().generate(&tokenizer, &[8], &params, |_| true).unwrap();
        assert_eq!(out.text, "xxx");

        // Without a constraint nothing changes.
        params.constraint = None;
        let out = session().generate(&tokenizer, &[0], &params, |_| true).unwrap();
        assert_eq!((out.text.as_str(), out.stop_reason), ("xxx", StopReason::MaxTokens));

        // The output may not end before the document does, and a document that cannot be
        // continued within the budget is cut off.
        params.constraint = Some(Constraint::whole_output(grammar));
        let out = session().generate(&tokenizer, &[0], &params, |_| true).unwrap();
        assert_eq!((out.text.as_str(), out.stop_reason), ("{\"a\":", StopReason::MaxTokens));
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
            ..GenerateParams::default()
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

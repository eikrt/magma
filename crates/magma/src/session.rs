//! A generation session: one sequence, its KV cache, and the decode loop.

use std::time::{Duration, Instant};

use std::collections::VecDeque;

use crate::backend::Backend;
use crate::draft::{self, Pace};
use crate::error::{Error, Result};
use crate::sampler::{Sampler, SamplerParams};
use crate::grammar::Constraint;
use crate::plan::ParallelParams;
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
    /// Speculative decoding: guess at most this many tokens ahead (see [`crate::draft`])
    /// and check them together with each generated token. 0 turns it off. The output is
    /// the same either way; only the speed differs. Has no effect on backends that gain
    /// nothing from it.
    pub draft: usize,
    /// Planned parallel decoding (see [`crate::plan`]): write an outline first, then its
    /// parts side by side. Unlike `draft` it changes the output. Where it does not apply
    /// (the backend cannot do it, there is a constraint, the answer is short), generation
    /// proceeds as without it. `draft` has no effect on a planned answer.
    pub parallel: Option<ParallelParams>,
    /// With `parallel`: write the output up to the end of this text (the end of the model's
    /// reasoning) as usual, and plan only what follows it.
    pub plan_after: Option<String>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampler: SamplerParams::default(),
            stop: Vec::new(),
            visible_special: Vec::new(),
            constraint: None,
            draft: 0,
            parallel: None,
            plan_after: None,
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
    /// Tokens that were guessed ahead and evaluated, and how many of them were kept.
    pub drafted: usize,
    pub draft_kept: usize,
    /// Planned parallel decoding: the outline whose parts were written side by side (empty
    /// if the answer was not planned), its tokens, which are not part of the output, and
    /// the places between parts that were written again.
    pub outline: Vec<String>,
    pub plan_tokens: usize,
    pub seams_repaired: usize,
    /// The length in words that the model expected its answer to have, if it was asked
    /// (see [`ParallelParams::adaptive`]) and said so.
    pub estimated_words: Option<usize>,
    /// Planned parallel decoding: the tokens of the parts, and the time spent writing them
    /// side by side (the outline, the joining of the parts and the time to the first part
    /// not counted).
    pub parallel_tokens: usize,
    pub parallel_time: Duration,
}

/// Tokens of a prompt between the positions a backend that keeps checkpoints is asked to
/// save while it reads the prompt (`Session::prime_with`).
const CHECKPOINT_EVERY: usize = 256;

pub struct Session {
    pub(crate) backend: Box<dyn Backend>,
    /// Tokens currently held in the backend's cache, in order.
    pub(crate) tokens: Vec<TokenId>,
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
        // ... and positions along the way: a next prompt that differs somewhere in the
        // middle (a chat template may render earlier turns differently once a message is
        // added) is then read again from near there, not from the start.
        let saves = self.backend.keeps_checkpoints();
        let mut since = 0;
        let mut logits = Vec::new();
        for chunk in head.chunks(self.backend.max_batch().max(1)) {
            if !keep_going() {
                return Ok(None);
            }
            if saves && since >= CHECKPOINT_EVERY {
                self.backend.checkpoint();
                since = 0;
            }
            logits = self.eval(chunk)?;
            since += chunk.len();
        }
        if !last.is_empty() {
            self.backend.checkpoint();
            logits = self.eval(last)?;
        }
        Ok(Some((logits, keep)))
    }

    /// Cut the cache back to at most `n` tokens; returns how many remain.
    pub(crate) fn truncate(&mut self, n: usize) -> usize {
        self.backend.truncate(n);
        let kept = self.backend.n_past().min(n);
        self.tokens.truncate(kept);
        kept
    }

    pub(crate) fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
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

    /// As [`Session::eval`], with the logits after every token.
    pub(crate) fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        match self.backend.eval_each(tokens) {
            Ok(rows) => {
                self.tokens.extend_from_slice(tokens);
                Ok(rows)
            }
            Err(e) => {
                self.tokens.truncate(self.backend.n_past());
                Err(e)
            }
        }
    }

    /// Generate as usual up to `marker` (the end of the model's reasoning), and then the
    /// rest with a plan (see [`crate::plan`]), or as usual where a plan does not apply.
    fn generate_then_plan(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &[TokenId],
        params: &GenerateParams,
        parallel: &ParallelParams,
        marker: &str,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerateOutput> {
        let start = Instant::now();
        let mut first = params.clone();
        first.parallel = None;
        first.plan_after = None;
        first.stop.push(marker.to_string());
        let before = self.generate(tokenizer, prompt, &first, &mut *on_text)?;
        // Whether the marker ended it, and not one of the request's own stop strings: the
        // marker is among the last tokens, which a stop string leaves out of the text.
        let tail = &before.tokens[before.tokens.len().saturating_sub(16)..];
        let tail: Vec<u8> = tail.iter().flat_map(|&t| tokenizer.piece(t).to_vec()).collect();
        let reached = before.stop_reason == StopReason::StopString
            && String::from_utf8_lossy(&tail).contains(marker)
            && !params.stop.iter().any(|s| !s.is_empty() && String::from_utf8_lossy(&tail).contains(s.as_str()));
        if !reached {
            return Ok(before);
        }
        if !on_text(marker) {
            return Ok(GenerateOutput {
                stop_reason: StopReason::Cancelled,
                ..before
            });
        }
        // The answer follows the marker after a blank line, as chat templates write it.
        let mut next = [prompt, &before.tokens].concat();
        next.extend(tokenizer.encode("\n\n", false, false));
        let mut rest = params.clone();
        rest.plan_after = None;
        rest.max_tokens = params.max_tokens.saturating_sub(before.tokens.len());
        let after = if rest.max_tokens == 0 {
            None
        } else {
            match self.generate_planned(tokenizer, &next, &rest, parallel, &mut *on_text)? {
                Some(out) => Some(out),
                None => {
                    rest.parallel = None;
                    Some(self.generate(tokenizer, &next, &rest, &mut *on_text)?)
                }
            }
        };
        let Some(after) = after else {
            return Ok(GenerateOutput {
                text: before.text + marker,
                stop_reason: StopReason::MaxTokens,
                ..before
            });
        };
        let prompt_time = before.prompt_time;
        Ok(GenerateOutput {
            text: format!("{}{marker}{}", before.text, after.text),
            tokens: [before.tokens, after.tokens].concat(),
            stop_reason: after.stop_reason,
            prompt_tokens: prompt.len(),
            cached_tokens: before.cached_tokens,
            prompt_time,
            generate_time: start.elapsed().saturating_sub(prompt_time),
            drafted: before.drafted + after.drafted,
            draft_kept: before.draft_kept + after.draft_kept,
            ..after
        })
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
        // A plan cannot follow a constraint, which has to see all of the output.
        if let (Some(parallel), None) = (&params.parallel, &params.constraint) {
            if let Some(marker) = params.plan_after.as_deref().filter(|m| !m.is_empty()) {
                return self.generate_then_plan(tokenizer, prompt, params, parallel, marker, &mut on_text);
            }
            if let Some(out) = self.generate_planned(tokenizer, prompt, params, parallel, &mut on_text)? {
                return Ok(out);
            }
        }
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
                drafted: 0,
                draft_kept: 0,
                outline: Vec::new(),
                plan_tokens: 0,
                seams_repaired: 0,
                estimated_words: None,
                parallel_tokens: 0,
                parallel_time: Duration::ZERO,
            });
        };
        let gen_start = Instant::now();

        let mut sampler = Sampler::new(params.sampler.clone());
        let mut decoder = StreamDecoder::new();
        let mut stops = StopMatcher::new(&params.stop);
        let mut text = String::new();
        let mut generated = Vec::new();
        let mut constraint = params.constraint.clone();
        // The sequence so far: the prompt and what was generated. The cache holds it up to
        // its last token, or, while guesses are being checked, all of it and the guesses
        // that are left, whose logits wait in `rows`.
        let mut seq = self.tokens.clone();
        let mut guesses: VecDeque<TokenId> = VecDeque::new();
        let mut rows: VecDeque<Vec<f32>> = VecDeque::new();
        let max_draft = params.draft.min(self.backend.max_draft());
        let mut pace = Pace::new(max_draft);
        // Guesses of the current step that were kept so far.
        let mut step_kept = 0;
        let (mut drafted, mut draft_kept) = (0, 0);
        // Special tokens other than end-of-turn carry no user-visible text.
        let is_hidden = |token: TokenId| tokenizer.is_special(token) && !params.visible_special.contains(&token);

        let stop_reason = 'decode: loop {
            if generated.len() >= params.max_tokens {
                break StopReason::MaxTokens;
            }
            let mut token = sampler.sample(&logits, &seq);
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
                    token = sampler.sample(&logits, &seq);
                }
            }
            if tokenizer.is_end(token) {
                break StopReason::EndToken;
            }
            generated.push(token);
            seq.push(token);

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

            if seq.len() > self.backend.n_ctx() {
                break StopReason::ContextFull;
            }

            // A right guess: the logits after this token are there already.
            if guesses.front() == Some(&token) {
                guesses.pop_front();
                logits = rows.pop_front().expect("one row of logits per guess");
                draft_kept += 1;
                step_kept += 1;
                if guesses.is_empty() {
                    pace.kept();
                }
                continue;
            }
            // A wrong one: the cache goes back to before it, or further if it must.
            if !guesses.is_empty() {
                guesses.clear();
                rows.clear();
                pace.failed(step_kept);
                self.truncate(seq.len() - 1);
            }

            // Evaluate what the cache lacks: this token, after any that had to be taken
            // back with a wrong guess, and new guesses along with them.
            let n_missing = seq.len() - self.tokens.len();
            let left = params.max_tokens - generated.len();
            let room = self.backend.n_ctx() - seq.len();
            let guessed = match pace.take().min(left).min(room) {
                0 => Vec::new(),
                n => draft::lookup(&seq, n),
            };
            let from = self.tokens.len();
            let max_batch = self.backend.max_batch().max(1);
            if guessed.is_empty() {
                for chunk in seq[from..].to_vec().chunks(max_batch) {
                    logits = self.eval(chunk)?;
                }
                continue;
            }
            // One call can give the logits of a few tokens only; more are evaluated ahead.
            let each = (self.backend.max_draft() + 1).saturating_sub(guessed.len()).max(1);
            let ahead = n_missing.saturating_sub(each);
            for chunk in seq[from..from + ahead].to_vec().chunks(max_batch) {
                self.eval(chunk)?;
            }
            // Where the cache returns to if a guess is wrong.
            self.backend.checkpoint();
            let mut batch = seq[from + ahead..].to_vec();
            let n_certain = batch.len();
            batch.extend_from_slice(&guessed);
            let mut each: VecDeque<_> = self.eval_each(&batch)?.into();
            each.drain(..n_certain - 1);
            logits = each.pop_front().expect("one row of logits per token");
            rows = each;
            drafted += guessed.len();
            guesses = guessed.into();
            step_kept = 0;
        };

        // Guesses that were not reached leave the cache, which then holds the output.
        if self.tokens.len() > seq.len() {
            self.truncate(seq.len());
        }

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
            drafted,
            draft_kept,
            outline: Vec::new(),
            plan_tokens: 0,
            seams_repaired: 0,
            estimated_words: None,
            parallel_tokens: 0,
            parallel_time: Duration::ZERO,
        })
    }
}

/// Withholds text that might be the beginning of a stop string until it is known not to be.
pub(crate) struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub(crate) fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            held: String::new(),
        }
    }

    /// Returns the text that can be emitted now and whether a stop string was hit.
    pub(crate) fn push(&mut self, piece: &str) -> (String, bool) {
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

    pub(crate) fn finish(&mut self) -> String {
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
            1000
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

    /// A backend that tells a fixed story: after `n` tokens, whatever they are, it favours
    /// `story[n]`. It checks guesses eight tokens at a time, and can be made to go back
    /// only to saved positions.
    struct Story {
        story: Vec<TokenId>,
        n_past: usize,
        saving: bool,
        saved: Vec<usize>,
        /// Tokens per call.
        evals: Vec<usize>,
    }

    impl Story {
        fn logits(&self, n: usize) -> Vec<f32> {
            let mut logits = vec![0.0; 27];
            logits[self.story[n] as usize] = 1.0;
            logits
        }
    }

    impl Backend for Story {
        fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            Ok(self.eval_each(tokens)?.pop().unwrap())
        }
        fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
            crate::backend::check_eval_args(tokens, self.n_past, self.story.len() - 1, 27)?;
            self.evals.push(tokens.len());
            let rows = (1..=tokens.len()).map(|i| self.logits(self.n_past + i)).collect();
            self.n_past += tokens.len();
            Ok(rows)
        }
        fn max_draft(&self) -> usize {
            7
        }
        fn n_past(&self) -> usize {
            self.n_past
        }
        fn n_ctx(&self) -> usize {
            self.story.len() - 1
        }
        fn truncate(&mut self, n: usize) {
            if n >= self.n_past {
                return;
            }
            if self.saving {
                self.saved.retain(|&at| at <= n);
                self.n_past = self.saved.last().copied().unwrap_or(0);
            } else {
                self.n_past = n;
            }
        }
        fn checkpoint(&mut self) {
            self.saved.retain(|&at| at < self.n_past);
            self.saved.push(self.n_past);
        }
        fn keeps_checkpoints(&self) -> bool {
            self.saving
        }
        fn max_batch(&self) -> usize {
            4
        }
        fn name(&self) -> &'static str {
            "story"
        }
    }

    #[test]
    fn guessing_ahead_changes_the_speed_but_not_the_output() {
        let tok = alphabet();
        // The prompt (nine tokens) repeats itself, and so does the continuation for a
        // while; then it departs from the pattern, returns to it and ends in a run.
        let story: Vec<TokenId> = vec![
            0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 9, 3, 4, 5, 0, 7, 7, 7, 7, 7, 7, 8, 26, 26,
        ];
        let prompt = &story[..9];
        for saving in [false, true] {
            let run = |draft: usize, max_tokens: usize, stop: &[&str]| {
                let mut s = Session::new(Box::new(Story {
                    story: story.clone(),
                    n_past: 0,
                    saving,
                    saved: Vec::new(),
                    evals: Vec::new(),
                }));
                let params = GenerateParams {
                    draft,
                    ..greedy(max_tokens, stop)
                };
                let mut streamed = String::new();
                let out = s
                    .generate(&tok, prompt, &params, |t| {
                        streamed.push_str(t);
                        true
                    })
                    .unwrap();
                assert_eq!(streamed, out.text);
                // The cache holds a prefix of the prompt and the output, and no guesses.
                let all = [prompt, &out.tokens[..]].concat();
                assert!(all.starts_with(s.tokens()), "saving {saving}, draft {draft}: {:?}", s.tokens());
                assert_eq!(s.backend().n_past(), s.tokens().len());
                out
            };
            for (max_tokens, stop) in [(100, &[][..]), (5, &[]), (11, &[]), (100, &["jd"]), (100, &["hhhh"])] {
                let plain = run(0, max_tokens, stop);
                assert_eq!((plain.drafted, plain.draft_kept), (0, 0));
                for draft in [1, 3, 7] {
                    let fast = run(draft, max_tokens, stop);
                    let what = format!("saving {saving}, draft {draft}, max {max_tokens}, stop {stop:?}");
                    assert_eq!(fast.tokens, plain.tokens, "{what}");
                    assert_eq!(fast.text, plain.text, "{what}");
                    assert_eq!(fast.stop_reason, plain.stop_reason, "{what}");
                    assert!(fast.draft_kept <= fast.drafted, "{what}");
                }
            }
            let (plain, fast) = (run(0, 100, &[]), run(7, 100, &[]));
            assert_eq!(plain.text, "defabcjdefahhhhhhi");
            assert_eq!(plain.stop_reason, StopReason::EndToken);
            assert!(fast.draft_kept >= 5, "saving {saving}: kept {} of {}", fast.draft_kept, fast.drafted);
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

        // A long prompt is saved along the way too, so that one which differs in the
        // middle is read again from near there.
        let mut s = Session::new(Box::<Saving>::default());
        let long: Vec<TokenId> = (0..600).map(|i| i % 40).collect();
        assert_eq!(s.prime(&long).unwrap().1, 0);
        let mut other = long.clone();
        other[300] = 45;
        assert_eq!(s.prime(&other).unwrap().1, CHECKPOINT_EVERY);
        other[580] = 45;
        assert_eq!(s.prime(&other).unwrap().1, 2 * CHECKPOINT_EVERY);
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

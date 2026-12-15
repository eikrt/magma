//! Planned parallel decoding: the model first writes a short outline of its answer, one
//! line per part, and the parts are then written side by side, one token of each per step.
//! A step that advances several parts costs little more than one that advances a single
//! sequence, since the weights are read once either way, so a long answer takes about as
//! many steps as its outline and its longest part do.
//!
//! In the model's context the outline is followed by the parts as sections, each under its
//! line as a heading; the answer is their text without the headings.
//!
//! A line of the outline stands for what a trained planner would hand to a decoder as a
//! vector: it fixes what its part says and leaves the wording open. Every part sees the
//! whole outline, and so what its neighbours are about, but not their text. Where two parts
//! meet, the earlier one is therefore continued with the opening of the later one (see
//! [`SEAM_MIN_PROB`]): an opening that the model finds very unlikely after the text before
//! it is written again there. A part that reaches its length limit is brought to the end of
//! its sentence.
//!
//! Unlike speculative decoding this changes the output, and it suits long answers to prompts
//! that end where an answer begins. It needs a backend that can evaluate branches for its
//! model (see [`crate::backend::Backend::eval_branches`]); otherwise, or when the outline
//! has a single line, generation proceeds as usual.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::backend::BranchToken;
use crate::draft::{self, Pace};
use crate::error::Result;
use crate::sampler::{Sampler, SamplerParams};
use crate::session::{GenerateOutput, GenerateParams, Session, StopMatcher, StopReason};
use crate::tokenizer::{StreamDecoder, TokenId, Tokenizer};

#[derive(Debug, Clone, PartialEq)]
pub struct ParallelParams {
    /// The most parts written side by side; the backend may allow fewer.
    pub max_chunks: usize,
    /// The most tokens of one part.
    pub chunk_tokens: usize,
    /// The most tokens of the outline.
    pub plan_tokens: usize,
    /// Check the places where parts meet and write again what does not fit.
    pub repair: bool,
    /// Let the model say first how long its answer will be, and fit the plan to that: the
    /// number of parts, the length of the outline and of a part (see [`Sizing`]). An answer
    /// too short to gain from a plan is then written as usual, without an outline.
    pub adaptive: bool,
}

impl Default for ParallelParams {
    fn default() -> Self {
        Self {
            max_chunks: 8,
            chunk_tokens: 192,
            plan_tokens: 160,
            repair: true,
            adaptive: false,
        }
    }
}

/// Parts shorter than this are not worth planning for.
const MIN_CHUNK: usize = 16;
/// Tokens of a part's opening that are checked against the part before it.
const SEAM_WINDOW: usize = 5;
/// A part's opening is written again if the model gives one of its first tokens less than
/// this probability after the part before it.
pub const SEAM_MIN_PROB: f32 = 1e-4;
/// The most tokens written to mend one seam.
const REPAIR_TOKENS: usize = 32;
/// The outline of an answer that is too short to have parts, as the request words it.
const DIRECT: &str = "Direct answer";
/// What is put after the prompt to make the model say how long its answer will be; the
/// beginning of [`outline_request`] for an answer of a known length.
const ESTIMATE_REQUEST: &str = "Word count of my answer:";
/// The most tokens read for the length of the answer.
const ESTIMATE_TOKENS: usize = 8;
/// Tokens that a word takes, as a fraction.
const TOKENS_PER_WORD: (usize, usize) = (4, 3);
/// Models say fewer words than they go on to write, the more so the shorter the answer: an
/// estimate is taken to mean this many times as much, but no more than this many words on
/// top of it.
const ESTIMATE_FACTOR: usize = 6;
const ESTIMATE_EXTRA_MAX: usize = 800;
/// An answer estimated to be shorter than this many words is written without a plan: the
/// outline would take about as many steps as it saves.
const DIRECT_WORDS: usize = 150;
/// What a line of the outline of a sized plan is expected to take in tokens, and the most
/// it is given.
const LINE_TOKENS: usize = 10;
const LINE_TOKENS_MAX: usize = 20;
/// The most parts of a sized plan. A step for several parts is cheaper per token than one
/// of ordinary decoding only up to a point: on the Vulkan backend about half the cost from
/// four parts on and no less with more (`magma bench --branches` measures it), while every
/// further part costs a line of outline and makes the answer more fragmented.
const SIZED_PARTS_MAX: usize = 8;
/// A part of a sized plan may be this many times as long as planned before it is cut (a
/// fraction), and is given at least this many tokens.
const PART_SLACK: (usize, usize) = (3, 2);
const SIZED_CHUNK_MIN: usize = 48;
/// Once half the parts of a sized plan have ended, the others may be this many times as long
/// as the middle one of those (a fraction) before they are cut: a part that goes on alone
/// is written at the speed of ordinary decoding, and the lengths planned say little about
/// the lengths written.
const STRAGGLER_SLACK: (usize, usize) = (3, 2);
/// The most tokens guessed ahead while the outline is written.
const OUTLINE_DRAFT: usize = 3;
/// What separates the parts in the answer.
const SEPARATOR: &str = "\n\n";
/// How a part's heading starts; a part ends where the model starts the next one.
const PART_MARK: &str = "\n## ";

/// A plan fitted to the length that the model expects its answer to have.
///
/// Writing an answer of `L` tokens in `n` parts takes about as many steps as the outline
/// and the longest part have tokens: `n * w + L / n` for outline lines of `w` tokens. That
/// is least for `n = sqrt(L / w)`, so a short answer gets few, short parts under a short
/// outline, and a long one more, up to [`SIZED_PARTS_MAX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Sizing {
    /// The length of the answer in words, as the model estimated it.
    words: usize,
    /// The most parts to outline.
    parts: usize,
    /// The words of one part.
    part_words: usize,
}

impl Sizing {
    /// The plan for an answer of `words` words in at most `max_parts` parts; `None` if the
    /// answer is too short for one.
    fn new(words: usize, max_parts: usize) -> Option<Self> {
        if words < DIRECT_WORDS || max_parts < 2 {
            return None;
        }
        let tokens = words.saturating_mul(TOKENS_PER_WORD.0) / TOKENS_PER_WORD.1;
        let parts = ((tokens as f64 / LINE_TOKENS as f64).sqrt().round() as usize).clamp(2, max_parts.min(SIZED_PARTS_MAX));
        // To the nearest ten, which reads like a length and not like a count.
        let part_words = ((words / parts + 5) / 10 * 10).max(20);
        Some(Self { words, parts, part_words })
    }

    /// The most tokens of the outline.
    fn plan_tokens(&self) -> usize {
        self.parts * LINE_TOKENS_MAX
    }

    /// The most tokens of one part.
    fn chunk_tokens(&self) -> usize {
        let planned = self.part_words.saturating_mul(TOKENS_PER_WORD.0) / TOKENS_PER_WORD.1;
        (planned.saturating_mul(PART_SLACK.0) / PART_SLACK.1).max(SIZED_CHUNK_MIN)
    }
}

/// The length in words to plan for when the model estimates `words` (see [`ESTIMATE_FACTOR`]).
fn calibrated(words: usize) -> usize {
    words.saturating_mul(ESTIMATE_FACTOR).min(words.saturating_add(ESTIMATE_EXTRA_MAX))
}

/// The number of words that `text`, the model's continuation of [`ESTIMATE_REQUEST`], starts
/// with: `None` while that is open, which it no longer is once the text has `ended`, and
/// `Some(None)` if the text does not start with a number.
fn parse_estimate(text: &str, ended: bool) -> Option<Option<usize>> {
    let text = text.trim_start();
    let len = text.bytes().take_while(|b| b.is_ascii_digit() || *b == b',').count();
    if len == text.len() && !ended {
        return None;
    }
    let digits: String = text[..len].chars().filter(char::is_ascii_digit).collect();
    // "1.5 thousand" and the like are not read as "1".
    let fraction = text[len..].starts_with('.') && text[len + 1..].starts_with(|c: char| c.is_ascii_digit());
    let thousands = text[len..].trim_start().starts_with(['k', 'K']);
    Some(match digits.parse::<usize>() {
        Ok(_) if fraction => None,
        Ok(n) if thousands => Some(n.saturating_mul(1000)),
        Ok(n) => Some(n),
        Err(_) => None,
    })
}

/// What is put after the prompt to make the model write an outline; ends with the number
/// of the first line.
fn outline_request(max_parts: usize, sizing: Option<&Sizing>) -> String {
    if let Some(s) = sizing {
        return format!(
            "{ESTIMATE_REQUEST} {}\nOutline of my answer: one line for each part of it, in the order the parts will \
             be written, at most {} lines. Each line is a heading of at most six words, not a sentence.\n1.",
            s.words, s.parts
        );
    }
    format!(
        "Outline of my answer: one short line for each part of it, in the order the parts will be written, \
         at most {max_parts} lines. An answer of a sentence or two has no parts: its outline is the single line \
         \"1. {DIRECT}\".\n1."
    )
}

/// Guess up to `max` tokens that follow the outline `text` (with `seq`, the whole sequence,
/// in tokens): after a line, the next line's number; else what followed the last tokens
/// where they occurred before (see [`draft::lookup`]).
fn outline_guess(tokenizer: &Tokenizer, text: &[u8], seq: &[TokenId], max: usize) -> Vec<TokenId> {
    let text = String::from_utf8_lossy(text);
    if text.ends_with('\n') && !text.ends_with("\n\n") {
        let lines = text.split('\n').filter(|line| outline_line(line).is_some()).count();
        let mut next = tokenizer.encode(&format!("{}.", lines + 1), false, false);
        next.truncate(max);
        return next;
    }
    draft::lookup(seq, max)
}

/// What follows the prompt once the outline is known and is shared by all parts.
fn shared_text(max_parts: usize, sizing: Option<&Sizing>, parts: &[String]) -> String {
    let mut text = outline_request(max_parts, sizing);
    text.truncate(text.len() - "1.".len());
    for (i, part) in parts.iter().enumerate() {
        text.push_str(&format!("{}. {part}\n", i + 1));
    }
    let length = match sizing {
        Some(s) => format!("about {} words", s.part_words),
        None => "a paragraph or two".to_string(),
    };
    text.push_str(&format!(
        "\nThe answer in full, in {} sections, one for each line of the outline. Every section develops only its \
         own line, in {length} of plain prose, and reads on from the section before it without repeating \
         it or the outline.",
        parts.len()
    ));
    text
}

/// What a part starts with, after the shared text.
fn part_header(index: usize, parts: &[String]) -> String {
    format!("\n{PART_MARK}{}. {}\n", index + 1, parts[index])
}

/// The text of one line of an outline, without its number; `None` if it is not such a line.
fn outline_line(line: &str) -> Option<String> {
    let line = line.trim();
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    let rest = line[digits..].strip_prefix(['.', ')'])?;
    let text: String = rest.trim().chars().take(200).collect();
    (digits > 0 && !text.is_empty()).then_some(text)
}

/// The parts that the outline `text` (from the number of its first line on) lists, at most
/// `max` of them, and whether it is complete: `ended` says that no more text will follow.
fn parse_outline(text: &str, ended: bool, max: usize) -> (Vec<String>, bool) {
    let mut parts = Vec::new();
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        if lines.peek().is_none() && !ended {
            return (parts, false); // still being written
        }
        match outline_line(line) {
            Some(part) => parts.push(part),
            None => return (parts, true),
        }
        if parts.len() == max {
            return (parts, true);
        }
    }
    (parts, ended)
}

/// Splits `text` after its first sentence: the sentence with its closing punctuation, and
/// the rest with the white space before it. `None` if the text is one sentence or less.
fn split_first_sentence(text: &str) -> Option<(&str, &str)> {
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let next = chars.peek().map(|&(_, n)| n);
        let ends = match c {
            '\n' => return (i > 0 && i < text.len()).then(|| text.split_at(i)),
            '.' | '!' | '?' => next.is_some_and(char::is_whitespace),
            _ => false,
        };
        if ends {
            return Some(text.split_at(i + c.len_utf8()));
        }
    }
    None
}

/// Whether `text` ends where a sentence does.
fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', ')', '*', '”']).ends_with(['.', '!', '?', ':'])
}

/// The probability of `token` under `logits`.
fn probability(logits: &[f32], token: TokenId) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
    (((logits[token as usize] - max) as f64).exp() / sum) as f32
}

/// How a part came to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// The model ended it.
    Finished,
    /// It reached its length limit.
    Capped,
    /// One of the request's stop strings was generated.
    Stopped,
}

/// One part while it is being written.
struct Branch {
    /// Its number for the backend.
    id: u32,
    /// Where its next token stands in its sequence.
    position: usize,
    /// The tokens generated and evaluated so far.
    fed: Vec<TokenId>,
    /// The token generated last, until it is evaluated. A part that has ended keeps it.
    pending: Option<TokenId>,
    n_generated: usize,
    sampler: Sampler,
    decoder: StreamDecoder,
    /// The request's stop strings, and after them the start of the next part's heading.
    stops: StopMatcher,
    mark: StopMatcher,
    text: String,
    end: Option<End>,
}

impl Branch {
    /// Add generated text, which may end the part.
    fn push(&mut self, piece: &str) {
        let (passed, stopped) = self.stops.push(piece);
        let (text, marked) = self.mark.push(&passed);
        self.text.push_str(&text);
        if marked {
            self.end = Some(End::Finished);
        } else if stopped {
            self.end = Some(End::Stopped);
        }
    }

    /// End the part, releasing text that was held back.
    fn finish(&mut self, end: End) {
        let tail = self.decoder.finish();
        self.push(&tail);
        if self.end.is_none() {
            let held = self.stops.finish();
            let (text, marked) = self.mark.push(&held);
            self.text.push_str(&text);
            if !marked {
                self.text.push_str(&self.mark.finish());
            }
            self.end = Some(end);
        }
    }

    /// The text that will not change any more: white space at the end may yet be dropped.
    fn settled(&self) -> &str {
        self.text.trim()
    }

    /// The next token of the part for the backend.
    fn at(&mut self, token: TokenId) -> BranchToken {
        self.position += 1;
        BranchToken {
            token,
            branch: self.id,
            parent: 0,
            position: self.position - 1,
        }
    }
}

/// The place where a part follows another, while it is checked.
struct Seam {
    /// The later part, and the one it follows.
    part: usize,
    after: usize,
    /// The first tokens that the later part was given, and the least probability that the
    /// model gives one of them after the earlier part.
    opening: Vec<TokenId>,
    fit: f32,
    /// The logits after the earlier part and the later one's heading.
    start: Vec<f32>,
    /// The logits after what was evaluated last.
    logits: Vec<f32>,
    /// The opening sentence written again, and whether it is still being written.
    text: String,
    writing: bool,
    sampler: Sampler,
    decoder: StreamDecoder,
}

/// Collects the answer and passes on what is new.
struct Answer<'a> {
    text: String,
    on_text: &'a mut dyn FnMut(&str) -> bool,
    cancelled: bool,
}

impl Answer<'_> {
    fn push(&mut self, piece: &str) {
        self.text.push_str(piece);
        self.cancelled |= !(self.on_text)(piece);
    }

    /// Bring the answer up to `text`, which starts with what was pushed since `from`.
    fn extend_to(&mut self, from: usize, text: &str) {
        let sent = self.text.len() - from;
        if text.len() > sent {
            self.push(&text[sent..]);
        } else {
            self.cancelled |= !(self.on_text)("");
        }
    }
}

impl Session {
    /// Evaluate `tokens` in batches; returns the logits after the last.
    fn eval_all(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for chunk in tokens.chunks(self.backend.max_batch().max(1)) {
            logits = self.eval(chunk)?;
        }
        Ok(logits)
    }

    /// Evaluate tokens of branches that part at `base`; returns the logits after each of
    /// the last `n_out`. After a failure the cache ends at `base`.
    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let (ahead, last) = tokens.split_at(tokens.len() - n_out);
        let mut run = || {
            for chunk in ahead.chunks(self.backend.max_batch().max(1)) {
                self.backend.eval_branches(base, chunk, 0)?;
            }
            if last.is_empty() { Ok(Vec::new()) } else { self.backend.eval_branches(base, last, n_out) }
        };
        let rows = run();
        if rows.is_err() {
            self.truncate(base);
        }
        rows
    }

    /// Ask the model how many words its answer to the cached prompt will have; `None` if
    /// it does not say. The cache then holds the question and what was read of the reply.
    fn estimate_words(&mut self, tokenizer: &Tokenizer, params: &GenerateParams) -> Result<Option<usize>> {
        let request = tokenizer.encode(ESTIMATE_REQUEST, false, false);
        if self.tokens.len() + request.len() + ESTIMATE_TOKENS > self.backend.n_ctx() {
            return Ok(None);
        }
        let mut logits = self.eval_all(&request)?;
        // The likeliest number: an estimate is not a place for variety.
        let mut sampler = Sampler::new(SamplerParams {
            temperature: 0.0,
            ..params.sampler.clone()
        });
        let mut reply = Vec::new();
        for _ in 0..ESTIMATE_TOKENS {
            // A count does not start with a zero, which small models like to write first.
            if !reply.iter().any(u8::is_ascii_digit) {
                for (id, logit) in logits.iter_mut().enumerate() {
                    if tokenizer.piece(id as TokenId).trim_ascii_start().first() == Some(&b'0') {
                        *logit = f32::NEG_INFINITY;
                    }
                }
            }
            let token = sampler.sample(&logits, &self.tokens);
            if tokenizer.is_end(token) || tokenizer.is_special(token) {
                break;
            }
            reply.extend_from_slice(tokenizer.piece(token));
            if let Some(words) = parse_estimate(&String::from_utf8_lossy(&reply), false) {
                return Ok(words);
            }
            logits = self.eval(&[token])?;
        }
        Ok(parse_estimate(&String::from_utf8_lossy(&reply), true).flatten())
    }

    /// Generate with a plan (see the module). `None` if that is not possible or not worth
    /// it here; the cache then holds a beginning of the prompt and nothing was passed to
    /// `on_text`.
    pub(crate) fn generate_planned(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &[TokenId],
        params: &GenerateParams,
        par: &ParallelParams,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Option<GenerateOutput>> {
        let trace = std::env::var_os("MAGMA_PLAN_TRACE").is_some();
        let skip = |why: &str| {
            if trace {
                eprintln!("[plan] written as usual: {why}");
            }
            Ok(None)
        };
        let max_parts = par.max_chunks.min(self.backend.max_branches());
        if max_parts < 2 {
            return skip("the backend cannot write parts side by side");
        }
        if params.constraint.is_some() || params.max_tokens < 2 * MIN_CHUNK {
            return skip("a constraint, or too few tokens allowed");
        }
        let n_ctx = self.backend.n_ctx();
        let request = tokenizer.encode(&outline_request(max_parts, None), false, false);
        if prompt.len() + request.len() + par.plan_tokens + 2 * MIN_CHUNK > n_ctx {
            return skip("no room in the context");
        }

        let start = Instant::now();
        let primed = self.prime_with(prompt, || on_text(""))?;
        let prompt_time = start.elapsed();
        let output = |text: String, stop_reason, cached_tokens, gen_start: Instant| GenerateOutput {
            tokens: tokenizer.encode(&text, false, false),
            text,
            stop_reason,
            prompt_tokens: prompt.len(),
            cached_tokens,
            prompt_time,
            generate_time: gen_start.elapsed(),
            drafted: 0,
            draft_kept: 0,
            outline: Vec::new(),
            plan_tokens: 0,
            seams_repaired: 0,
            estimated_words: None,
            parallel_tokens: 0,
            parallel_time: Duration::ZERO,
        };
        let Some((_, cached_tokens)) = primed else {
            return Ok(Some(output(String::new(), StopReason::Cancelled, 0, Instant::now())));
        };
        let gen_start = Instant::now();
        let cancelled = |s: &mut Self, text: String| {
            s.truncate(prompt.len());
            Ok(Some(output(text, StopReason::Cancelled, cached_tokens, gen_start)))
        };

        let mut mark = Instant::now();
        let mut lap = |what: &str| {
            if trace {
                eprintln!("[plan] {what}: {:.1} ms", mark.elapsed().as_secs_f64() * 1e3);
            }
            mark = Instant::now();
        };
        // 0. The length of the answer, if the plan is to be fitted to it. Without an
        //    estimate the plan is the usual one.
        let estimated_words = if par.adaptive { self.estimate_words(tokenizer, params)? } else { None };
        let sizing = match estimated_words.map(|words| Sizing::new(calibrated(words).min(params.max_tokens), max_parts)) {
            Some(None) => {
                self.truncate(prompt.len());
                let words = estimated_words.unwrap_or(0);
                return skip(&format!("the model expects {words} words, {} after calibration", calibrated(words)));
            }
            Some(sizing) => sizing,
            None => None,
        };
        lap("estimate");
        let max_parts = sizing.map_or(max_parts, |s| s.parts);
        let plan_limit = sizing.map_or(par.plan_tokens, |s| s.plan_tokens().min(par.plan_tokens));
        let chunk_limit = sizing.map_or(par.chunk_tokens, |s| s.chunk_tokens().min(par.chunk_tokens));

        // 1. The outline, written in turn.
        let mut logits = match &sizing {
            // The cache holds the beginning of this request.
            Some(s) => {
                let request = tokenizer.encode(&outline_request(max_parts, Some(s)), false, false);
                if prompt.len() + request.len() + plan_limit + 2 * MIN_CHUNK > n_ctx {
                    self.truncate(prompt.len());
                    return skip("no room in the context for the outline");
                }
                self.prime(&[prompt, &request].concat())?.0
            }
            None => {
                self.truncate(prompt.len());
                self.eval_all(&request)?
            }
        };
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut outline = b"1.".to_vec();
        let mut plan_tokens = 0;
        // Guesses at what comes next are checked along with each token, as in speculative
        // decoding (see `Session::generate`): it changes nothing but the speed. At the end of
        // a line, the next line's number is all but certain, and headings often repeat the
        // words of the question. The sequence so far: the cache holds it up to its last
        // token, or, while guesses are being checked, all of it and the guesses that are
        // left, whose logits wait in `rows`.
        let mut seq = self.tokens.clone();
        let mut guesses: VecDeque<TokenId> = VecDeque::new();
        let mut rows: VecDeque<Vec<f32>> = VecDeque::new();
        let max_draft = self.backend.max_draft().min(OUTLINE_DRAFT);
        let mut pace = Pace::new(max_draft);
        let mut step_kept = 0;
        let parts = loop {
            let token = sampler.sample(&logits, &seq);
            let ended = tokenizer.is_end(token) || plan_tokens == plan_limit || seq.len() >= n_ctx;
            if !ended && !tokenizer.is_special(token) {
                outline.extend_from_slice(tokenizer.piece(token));
            }
            let (parts, complete) = parse_outline(&String::from_utf8_lossy(&outline), ended, max_parts);
            if complete || ended {
                break parts;
            }
            if !on_text("") {
                return cancelled(self, String::new());
            }
            plan_tokens += 1;
            seq.push(token);
            // A right guess: the logits after this token are there already.
            if guesses.front() == Some(&token) {
                guesses.pop_front();
                logits = rows.pop_front().expect("one row of logits per guess");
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
            let from = self.tokens.len();
            let left = plan_limit.saturating_sub(plan_tokens);
            let room = n_ctx.saturating_sub(seq.len());
            let guessed = match pace.take().min(left).min(room) {
                0 => Vec::new(),
                n => outline_guess(tokenizer, &outline, &seq, n),
            };
            if guessed.is_empty() {
                for chunk in seq[from..].to_vec().chunks(self.backend.max_batch().max(1)) {
                    logits = self.eval(chunk)?;
                }
                continue;
            }
            // One call can give the logits of a few tokens only; more are evaluated ahead.
            let each = (self.backend.max_draft() + 1).saturating_sub(guessed.len()).max(1);
            let ahead = (seq.len() - from).saturating_sub(each);
            for chunk in seq[from..from + ahead].to_vec().chunks(self.backend.max_batch().max(1)) {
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
            guesses = guessed.into();
            step_kept = 0;
        };
        // Guesses that were not reached leave the cache.
        if self.tokens.len() > seq.len() {
            self.truncate(seq.len());
        }

        lap(&format!("outline ({plan_tokens} tokens)"));
        // 2. What all parts share, and the room there is for them: every part needs its
        //    heading twice (once to follow the part before it) and a few tokens for mending.
        let n = parts.len();
        let shared = tokenizer.encode(&shared_text(max_parts, sizing.as_ref(), &parts), false, false);
        let headers: Vec<Vec<TokenId>> =
            (0..n).map(|i| tokenizer.encode(&part_header(i, &parts), false, false)).collect();
        let mending = if par.repair { SEAM_WINDOW + REPAIR_TOKENS } else { 0 };
        let overhead = 2 * headers.iter().map(Vec::len).sum::<usize>() + n * mending;
        let room = n_ctx.saturating_sub(prompt.len() + shared.len() + overhead);
        let limit = (params.max_tokens / n.max(1)).min(room / n.max(1));
        let cap = chunk_limit.min(limit);
        // Whether parts are cut by what the request allows (its length, or the room in the
        // context), and not only by the plan: only then is the answer cut short.
        let request_bound = limit <= chunk_limit;
        // A part that reaches its length is brought to the end of its sentence.
        let hard_cap = if par.repair { (cap + REPAIR_TOKENS).min(limit) } else { cap };
        let direct = parts.first().is_some_and(|p| p.trim_end_matches('.').eq_ignore_ascii_case(DIRECT));
        if n < 2 || direct || cap < MIN_CHUNK || headers.iter().any(Vec::is_empty) {
            self.truncate(prompt.len());
            return skip(&format!("an outline of {n} parts {parts:?}, parts of at most {cap} tokens"));
        }
        self.prime(&[prompt, &shared].concat())?;
        lap(&format!("shared text ({} tokens)", shared.len()));
        // Where a model with recurrent layers returns to when the branches are dropped.
        self.backend.checkpoint();
        let base = self.tokens.len();

        // 3. The parts: one token of each per step, after their headings. A step costs about
        //    the same for any number of tokens up to the next multiple of the backend's token
        //    group, so as many parts are written at a time as fill whole groups, the first
        //    ones first; a part that waits keeps its next token until there is room. Once
        //    fewer than a group are left, they are all written.
        let width = par.max_chunks.min(self.backend.max_branches()).max(1);
        let group = self.backend.token_group().max(1);
        let mut branches: Vec<Branch> = (0..n)
            .map(|i| Branch {
                id: i as u32 + 1,
                position: base,
                fed: Vec::new(),
                pending: None,
                n_generated: 0,
                sampler: Sampler::new(SamplerParams {
                    seed: params.sampler.seed.wrapping_add(i as u64),
                    ..params.sampler.clone()
                }),
                decoder: StreamDecoder::new(),
                stops: StopMatcher::new(&params.stop),
                mark: StopMatcher::new(&[PART_MARK.to_string()]),
                text: String::new(),
                end: None,
            })
            .collect();
        let is_hidden = |token: TokenId| tokenizer.is_special(token) && !params.visible_special.contains(&token);
        let mut answer = Answer {
            text: String::new(),
            on_text,
            cancelled: false,
        };
        // The headings: everything but their last tokens first, which need no logits.
        let mut step = Vec::new();
        for (b, header) in branches.iter_mut().zip(&headers) {
            step.extend(header[..header.len() - 1].iter().map(|&t| b.at(t)));
        }
        for (b, header) in branches.iter_mut().zip(&headers) {
            step.push(b.at(header[header.len() - 1]));
        }
        let rows = self.eval_branches(base, &step, n)?;
        lap(&format!("headings ({} tokens)", step.len()));
        let parts_start = Instant::now();
        // The logits after each part's latest token, until they are sampled.
        let mut fresh: Vec<Option<Vec<f32>>> = rows.into_iter().map(Some).collect();
        let mut full = false;
        let mut front = Front::default();
        // The opening that a part gets instead of its first sentence, and whether its seam
        // with the part before it is settled.
        let mut openings: Vec<Option<String>> = vec![None; n];
        let mut mended = vec![false; n];
        let mut seams_repaired = 0;
        let mut repair_budget = params.max_tokens / REPAIR_TOKENS;
        // Per width: steps, time evaluating, time on the host between evaluations.
        let mut widths = vec![(0usize, 0f64, 0f64); n + 1];
        let mut host = Instant::now();
        loop {
            // The lengths of the parts that have ended decide how long the others may get.
            let ended = branches.iter().filter(|b| b.end.is_some()).count();
            let (cap, hard_cap) = match &sizing {
                Some(_) if 2 * ended >= n => {
                    let mut lens: Vec<usize> = branches.iter().filter(|b| b.end.is_some()).map(|b| b.n_generated).collect();
                    lens.sort_unstable();
                    let middle = lens[lens.len() / 2];
                    let cap = cap.min((middle * STRAGGLER_SLACK.0 / STRAGGLER_SLACK.1).max(MIN_CHUNK));
                    (cap, if par.repair { (cap + REPAIR_TOKENS).min(limit) } else { cap })
                }
                _ => (cap, hard_cap),
            };
            for (b, row) in branches.iter_mut().zip(&mut fresh) {
                let Some(row) = row.take() else { continue };
                let token = b.sampler.sample(&row, &b.fed);
                if tokenizer.is_end(token) {
                    b.finish(End::Finished);
                    continue;
                }
                b.n_generated += 1;
                if !is_hidden(token) {
                    let piece = b.decoder.push(tokenizer.piece(token));
                    b.push(&piece);
                }
                if b.end.is_none() && (b.n_generated >= hard_cap || b.n_generated >= cap && ends_sentence(&b.text)) {
                    b.finish(End::Capped);
                }
                b.pending = Some(token);
            }
            // A stop string ends the answer in its part: the parts after it are not needed.
            if let Some(stop) = branches.iter().position(|b| b.end == Some(End::Stopped)) {
                for b in branches[stop + 1..].iter_mut().filter(|b| b.end.is_none()) {
                    b.finish(End::Capped);
                }
            }
            let open: Vec<usize> = (0..n).filter(|&i| branches[i].end.is_none()).collect();
            if !open.is_empty() {
                // Pass on what is settled: the parts in order, each as it is written once it
                // is known how it follows the one before.
                let pass = Pass { tokenizer, params, par, base, parts: &parts, full };
                self.pass_on(&pass, &mut branches, &mut front, &mut openings, &mut mended, &mut repair_budget, &mut seams_repaired, &mut answer)?;
                if answer.cancelled {
                    let text = std::mem::take(&mut answer.text);
                    return cancelled(self, text);
                }
            }
            if open.is_empty() {
                break;
            }
            let k = side_by_side(open.len(), width, group);
            if self.backend.n_past() + k + overhead / 2 > n_ctx {
                open.iter().for_each(|&i| branches[i].finish(End::Capped));
                full = true;
                break;
            }
            step.clear();
            for &i in &open[..k] {
                let b = &mut branches[i];
                let token = b.pending.take().expect("an unfinished part has a next token");
                b.fed.push(token);
                step.push(b.at(token));
            }
            let host_ms = host.elapsed().as_secs_f64() * 1e3;
            let eval = Instant::now();
            let rows = self.eval_branches(base, &step, step.len())?;
            for (&i, row) in open[..k].iter().zip(rows) {
                fresh[i] = Some(row);
            }
            let w = &mut widths[step.len()];
            *w = (w.0 + 1, w.1 + eval.elapsed().as_secs_f64() * 1e3, w.2 + host_ms);
            host = Instant::now();
        }
        let parallel_time = parts_start.elapsed();
        let n_tokens: usize = branches.iter().map(|b| b.n_generated).sum();
        if trace {
            for (width, &(steps, eval, host)) in widths.iter().enumerate().filter(|(_, w)| w.0 > 0) {
                eprintln!(
                    "[plan]   width {width:>2}: {steps:>4} steps, eval {eval:>7.1} ms ({:.2} ms/step, {:.2} ms/token), host {host:>6.1} ms ({:.2} ms/step)",
                    eval / steps as f64,
                    eval / (steps * width) as f64,
                    host / steps as f64
                );
            }
            let lens: Vec<usize> = branches.iter().map(|b| b.n_generated).collect();
            eprintln!("[plan]   part lengths {lens:?}, cap {cap}, hard cap {hard_cap}, {n_tokens} tokens");
        }
        lap("parts");

        // 4. The rest of the answer: the parts after the last one passed on, up to one that a
        //    stop string ended, without those that are empty, their seams mended together.
        let stopped_at = branches.iter().position(|b| b.end == Some(End::Stopped));
        let last = stopped_at.map_or(n, |i| i + 1);
        let used: Vec<usize> = (front.next..last).filter(|&i| !branches[i].settled().is_empty()).collect();
        let mut pairs = Vec::new();
        let mut prev = front.prev;
        for &i in &used {
            if let Some(after) = prev.filter(|_| !mended[i] && par.repair && !full) {
                pairs.push((after, i));
            }
            prev = Some(i);
        }
        let pass = Pass { tokenizer, params, par, base, parts: &parts, full };
        for ((_, part), opening) in pairs.iter().zip(self.mend(&pass, &mut branches, &pairs, &mut repair_budget)?) {
            seams_repaired += usize::from(opening.is_some());
            openings[*part] = opening;
        }
        mended.iter_mut().for_each(|m| *m = true);
        lap(&format!("seams ({} at the end)", pairs.len()));
        self.pass_on(&pass, &mut branches, &mut front, &mut openings, &mut mended, &mut repair_budget, &mut seams_repaired, &mut answer)?;
        self.truncate(prompt.len());

        let shown_last = front.prev.and_then(|i| branches[i].end);
        let stop_reason = match (answer.cancelled, full, stopped_at, shown_last) {
            (true, ..) => StopReason::Cancelled,
            (_, true, ..) => StopReason::ContextFull,
            (_, _, Some(_), _) => StopReason::StopString,
            (_, _, None, Some(End::Capped)) if request_bound => StopReason::MaxTokens,
            _ => StopReason::EndToken,
        };
        let text = std::mem::take(&mut answer.text);
        Ok(Some(GenerateOutput {
            outline: parts,
            plan_tokens,
            seams_repaired,
            estimated_words,
            parallel_tokens: n_tokens,
            parallel_time,
            ..output(text, stop_reason, cached_tokens, gen_start)
        }))
    }

    /// Pass on as much of the answer as is settled: the parts in order, from the one at
    /// `front`. A part is passed on as it is written once its seam with the part before it
    /// is mended, which waits until that part has ended and this one has written its first
    /// sentence; one that ends without text is left out, and one that a stop string ended
    /// is the last.
    #[allow(clippy::too_many_arguments)]
    fn pass_on(
        &mut self,
        pass: &Pass<'_>,
        branches: &mut [Branch],
        front: &mut Front,
        openings: &mut [Option<String>],
        mended: &mut [bool],
        repair_budget: &mut usize,
        seams_repaired: &mut usize,
        answer: &mut Answer<'_>,
    ) -> Result<()> {
        let n = branches.len();
        while !front.done && front.next < n {
            let i = front.next;
            if !front.live {
                let b = &branches[i];
                if b.end.is_some() && b.settled().is_empty() {
                    front.next += 1;
                    continue;
                }
                if let Some(after) = front.prev.filter(|_| !mended[i] && pass.par.repair && !pass.full) {
                    let started = b.fed.len() >= SEAM_WINDOW && split_first_sentence(b.settled()).is_some();
                    if b.end.is_none() && !started {
                        return Ok(());
                    }
                    let opening = self.mend(pass, branches, &[(after, i)], repair_budget)?.remove(0);
                    *seams_repaired += usize::from(opening.is_some());
                    openings[i] = opening;
                }
                mended[i] = true;
                front.live = true;
                front.from = answer.text.len();
            }
            let b = &branches[i];
            let text = shown(b, openings[i].as_deref());
            if !text.is_empty() {
                let lead = if front.prev.is_some() { SEPARATOR } else { "" };
                answer.extend_to(front.from, &format!("{lead}{text}"));
                if answer.cancelled {
                    return Ok(());
                }
            }
            if b.end.is_none() {
                return Ok(());
            }
            if !text.is_empty() {
                front.prev = Some(i);
            }
            front.done = b.end == Some(End::Stopped);
            front.live = false;
            front.next += 1;
        }
        Ok(())
    }

    /// Check the seams where each later part of `pairs` follows the earlier one: the earlier
    /// part is continued with the heading and the opening of the later one, which shows how
    /// well that opening fits what precedes it. One that does not is written again there, a
    /// sentence long. Returns for each pair the opening that replaces the later part's
    /// first sentence, if one was written again. The earlier parts take no part in the
    /// answer's writing any more.
    fn mend(
        &mut self,
        pass: &Pass<'_>,
        branches: &mut [Branch],
        pairs: &[(usize, usize)],
        budget: &mut usize,
    ) -> Result<Vec<Option<String>>> {
        let Pass { tokenizer, params, base, parts, .. } = *pass;
        let n = branches.len();
        // Writing openings again may not take the answer past its length.
        let written: usize = branches.iter().map(|b| b.n_generated).sum();
        *budget = (*budget).min(params.max_tokens.saturating_sub(written) / REPAIR_TOKENS);
        let mut openings = vec![None; pairs.len()];
        let mut seams = Vec::new();
        let mut step = Vec::new();
        for (k, &(after, part)) in pairs.iter().enumerate() {
            // What the model wrote after the earlier part's text is usually the beginning of
            // the heading that ended it. The token that ended it was not evaluated.
            let unfed = branches[after].pending;
            let raw = tokenizer.decode(&[&branches[after].fed[..], unfed.as_slice()].concat(), true);
            let header = part_header(part, parts);
            let written = branches[after].settled().to_string();
            let rest = raw.trim_start().strip_prefix(written.as_str()).and_then(|tail| header.strip_prefix(tail));
            let lead = match rest {
                Some(rest) => [unfed.as_slice(), &tokenizer.encode(rest, false, false)].concat(),
                None => Vec::new(),
            };
            let opening: Vec<TokenId> = branches[part].fed.iter().copied().take(SEAM_WINDOW).collect();
            if lead.is_empty() || opening.is_empty() || split_first_sentence(branches[part].settled()).is_none() {
                continue;
            }
            let b = &mut branches[after];
            step.clear();
            step.extend(lead.iter().map(|&t| b.at(t)));
            let start = self.eval_branches(base, &step, 1)?.pop().expect("one row of logits");
            seams.push((
                k,
                Seam {
                    part,
                    after,
                    opening,
                    fit: 1.0,
                    logits: start.clone(),
                    start,
                    text: String::new(),
                    writing: false,
                    sampler: Sampler::new(params.sampler.clone()),
                    decoder: StreamDecoder::new(),
                },
            ));
        }
        // Branches for the openings: those that are checked, then those that are written.
        let probe = |seam: &Seam| (n + 1 + seam.part) as u32;
        let rewrite = |seam: &Seam| (2 * n + 1 + seam.part) as u32;
        for t in 0..SEAM_WINDOW {
            step.clear();
            let mut fed = Vec::new();
            for (i, (_, seam)) in seams.iter_mut().enumerate().filter(|(_, (_, seam))| seam.opening.len() > t) {
                seam.fit = seam.fit.min(probability(&seam.logits, seam.opening[t]));
                if seam.opening.len() > t + 1 && t + 1 < SEAM_WINDOW {
                    step.push(BranchToken {
                        token: seam.opening[t],
                        branch: probe(seam),
                        parent: branches[seam.after].id,
                        position: branches[seam.after].position + t,
                    });
                    fed.push(i);
                }
            }
            if step.is_empty() {
                break;
            }
            let rows = self.eval_branches(base, &step, step.len())?;
            for (i, row) in fed.into_iter().zip(rows) {
                seams[i].1.logits = row;
            }
        }
        for (_, seam) in &mut seams {
            seam.writing = seam.fit < SEAM_MIN_PROB && *budget > 0;
            *budget -= usize::from(seam.writing);
            seam.logits = std::mem::take(&mut seam.start);
        }
        let probes: Vec<u32> = seams.iter().map(|(_, seam)| probe(seam)).collect();
        self.backend.forget_branches(&probes);
        for t in 0..REPAIR_TOKENS {
            step.clear();
            let mut fed = Vec::new();
            for (i, (_, seam)) in seams.iter_mut().enumerate().filter(|(_, (_, seam))| seam.writing) {
                let token = seam.sampler.sample(&seam.logits, &branches[seam.after].fed);
                if tokenizer.is_special(token) {
                    seam.writing = false;
                    continue;
                }
                let piece = seam.decoder.push(tokenizer.piece(token));
                // A line break ends the sentence and is not part of it.
                match piece.find('\n').filter(|_| !seam.text.trim().is_empty()) {
                    Some(at) => seam.text.push_str(&piece[..at]),
                    None => seam.text.push_str(&piece),
                }
                seam.writing = !piece.contains('\n') && !ends_sentence(&seam.text) || seam.text.trim().is_empty();
                if seam.writing {
                    step.push(BranchToken {
                        token,
                        branch: rewrite(seam),
                        parent: branches[seam.after].id,
                        position: branches[seam.after].position + t,
                    });
                    fed.push(i);
                }
            }
            if step.is_empty() {
                break;
            }
            let rows = self.eval_branches(base, &step, step.len())?;
            for (i, row) in fed.into_iter().zip(rows) {
                seams[i].1.logits = row;
            }
        }
        let done: Vec<u32> = seams.iter().flat_map(|(_, seam)| [rewrite(seam), branches[seam.after].id]).collect();
        self.backend.forget_branches(&done);
        for (k, seam) in &seams {
            let opening = seam.text.trim();
            // Only a whole sentence replaces one.
            if !seam.writing && ends_sentence(opening) && !opening.is_empty() {
                openings[*k] = Some(opening.to_string());
            }
        }
        Ok(openings)
    }
}

/// What [`Session::pass_on`] and [`Session::mend`] need of the request and its plan.
struct Pass<'a> {
    tokenizer: &'a Tokenizer,
    params: &'a GenerateParams,
    par: &'a ParallelParams,
    base: usize,
    parts: &'a [String],
    /// The context is full: nothing more is evaluated.
    full: bool,
}

/// How far the answer has been passed on: the parts before `next` are in it (`prev` is the
/// last of them with text), and with `live` part `next` is being passed on, from byte
/// `from` of the answer; `done` once a part that a stop string ended is in it.
#[derive(Debug, Default)]
struct Front {
    next: usize,
    prev: Option<usize>,
    live: bool,
    from: usize,
    done: bool,
}

/// The text of a part as the answer has it: with `opening` in place of its first sentence.
fn shown(b: &Branch, opening: Option<&str>) -> String {
    let text = b.settled();
    match opening.and_then(|o| split_first_sentence(text).map(|(_, rest)| format!("{o}{rest}"))) {
        Some(mended) => mended,
        None => text.to_string(),
    }
}

/// How many of `open` parts to write in a step: all, up to `width`, rounded down to whole
/// groups of `group` tokens once there are more than a group.
fn side_by_side(open: usize, width: usize, group: usize) -> usize {
    let k = open.min(width);
    if k > group { k / group * group } else { k }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlines_are_read_line_by_line() {
        let parts = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // The last line counts once it is known to be whole.
        assert_eq!(parse_outline("1. Why\n2. How", false, 8), (parts(&["Why"]), false));
        assert_eq!(parse_outline("1. Why\n2. How", true, 8), (parts(&["Why", "How"]), true));
        assert_eq!(parse_outline("1. Why\n2. How\n", false, 8), (parts(&["Why", "How"]), false));
        // An empty line, or anything that is not a numbered line, ends the outline.
        assert_eq!(parse_outline("1. Why\n2) How\n\n3. No", false, 8), (parts(&["Why", "How"]), true));
        assert_eq!(parse_outline("1. Why\nSo:\n", false, 8), (parts(&["Why"]), true));
        assert_eq!(parse_outline("1.\n", false, 8), (parts(&[]), true));
        // No more lines are read than asked for.
        assert_eq!(parse_outline("1. a\n2. b\n3. c", false, 2), (parts(&["a", "b"]), true));
    }

    #[test]
    fn the_shared_text_continues_the_request() {
        let parts = vec!["Why".to_string(), "How".to_string()];
        let request = outline_request(4, None);
        let shared = shared_text(4, None, &parts);
        assert!(shared.starts_with(&format!("{request} Why\n2. How\n\n")), "{shared}");
        assert_eq!(part_header(1, &parts), "\n\n## 2. How\n");
    }

    #[test]
    fn sentences_are_told_apart() {
        assert_eq!(split_first_sentence("One. Two."), Some(("One.", " Two.")));
        assert_eq!(split_first_sentence("Is it 3.5? Yes"), Some(("Is it 3.5?", " Yes")));
        assert_eq!(split_first_sentence("A title\nand text"), Some(("A title", "\nand text")));
        assert_eq!(split_first_sentence("Only one."), None);
        assert_eq!(split_first_sentence("None at all"), None);
        assert!(ends_sentence("So it is.") && ends_sentence("\"Is it?\"") && !ends_sentence("So it"));
    }

    #[test]
    fn probabilities_sum_to_one() {
        let logits = [0.0, 1.0, 2.0, f32::NEG_INFINITY];
        let total: f32 = (0..4).map(|t| probability(&logits, t)).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert_eq!(probability(&logits, 3), 0.0);
        assert!(probability(&logits, 2) > probability(&logits, 1));
    }

    use crate::backend::Backend;
    use crate::error::Error;

    /// One token per byte, and an end token after them.
    fn bytes() -> Tokenizer {
        let mut texts: Vec<String> = crate::tokenizer::byte_to_char().iter().map(char::to_string).collect();
        texts.push("<|end|>".into());
        let mut types = vec![1; 256];
        types.push(3);
        Tokenizer::from_parts(crate::tokenizer::Vocab {
            texts,
            types,
            pre: "gpt-2".into(),
            eos: Some(256),
            ..Default::default()
        })
        .unwrap()
    }

    /// A backend that writes what `script` says follows a text: a byte, or the end.
    struct Scripted {
        script: fn(&str) -> Option<u8>,
        /// Every cached token with its branch (zero for the shared ones) and its parent.
        cache: Vec<(TokenId, u32, u32)>,
        max_branches: usize,
        /// Tokens per call that evaluated branches.
        steps: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        /// What [`Backend::token_group`] says.
        group: usize,
        /// What [`Backend::max_draft`] says, and the guesses checked.
        draft: usize,
        guessed: std::sync::Arc<std::sync::Mutex<usize>>,
    }

    impl Scripted {
        fn new(script: fn(&str) -> Option<u8>, max_branches: usize) -> Box<Self> {
            Box::new(Self {
                script,
                cache: Vec::new(),
                max_branches,
                steps: Default::default(),
                group: 1,
                draft: 0,
                guessed: Default::default(),
            })
        }

        /// The logits after the token at `at`, as its branch sees the cache.
        fn logits(&self, at: usize) -> Vec<f32> {
            let (_, branch, parent) = self.cache[at];
            let seen = |&&(_, b, _): &&(TokenId, u32, u32)| b == 0 || b == branch || (parent != 0 && b == parent);
            let text: Vec<u8> = self.cache[..=at].iter().filter(seen).map(|&(t, ..)| t as u8).collect();
            let mut logits = vec![0.0; 257];
            logits[(self.script)(&String::from_utf8_lossy(&text)).map_or(256, usize::from)] = 20.0;
            logits
        }
    }

    impl Backend for Scripted {
        fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            crate::backend::check_eval_args(tokens, self.cache.len(), self.n_ctx(), 257)?;
            assert!(self.cache.iter().all(|&(_, branch, _)| branch == 0), "branches were left in the cache");
            self.cache.extend(tokens.iter().map(|&t| (t, 0, 0)));
            Ok(self.logits(self.cache.len() - 1))
        }
        fn max_branches(&self) -> usize {
            self.max_branches
        }
        fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
            if self.max_branches == 0 {
                return Err(Error::Unsupported("branches".into()));
            }
            crate::backend::check_branch_args(base, tokens, n_out, self.cache.len(), self.n_ctx(), 257, 16)?;
            assert!(self.cache[..base].iter().all(|&(_, branch, _)| branch == 0));
            for t in tokens {
                // A token stands after the shared ones and those of its branch and parent.
                let seen = self.cache[base..].iter().filter(|&&(_, b, _)| b == t.branch || b == t.parent).count();
                assert_eq!(t.position, base + seen, "position of a token of branch {}", t.branch);
                self.cache.push((t.token, t.branch, t.parent));
            }
            self.steps.lock().unwrap().push(tokens.len());
            Ok((self.cache.len() - n_out..self.cache.len()).map(|at| self.logits(at)).collect())
        }
        fn n_past(&self) -> usize {
            self.cache.len()
        }
        fn n_ctx(&self) -> usize {
            4000
        }
        fn truncate(&mut self, n: usize) {
            self.cache.truncate(n);
        }
        fn max_batch(&self) -> usize {
            32
        }
        fn token_group(&self) -> usize {
            self.group
        }
        fn max_draft(&self) -> usize {
            self.draft
        }
        fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
            assert!(tokens.len() <= self.draft + 1, "more tokens than guesses allow");
            *self.guessed.lock().unwrap() += tokens.len() - 1;
            tokens.iter().map(|t| self.eval(std::slice::from_ref(t))).collect()
        }
        fn name(&self) -> &'static str {
            "scripted"
        }
    }

    /// What follows `text` if it ends with `after` and a beginning of `reply`: the next byte
    /// of the reply, or the end once all of it is there.
    fn follow(text: &str, after: &str, reply: &str) -> Option<Option<u8>> {
        let written = &text[text.rfind(after)? + after.len()..];
        reply.starts_with(written).then(|| reply.as_bytes().get(written.len()).copied())
    }

    fn pets(text: &str) -> Option<u8> {
        // A part reads differently when it follows another part's text.
        let dogs = if text.contains("They nap.") { "And so dogs bark. They run." } else { "Dogs bark. They run." };
        follow(text, "## 3. Birds\n", "Birds sing. They fly on and on. They nest.")
            .or_else(|| follow(text, "## 2. Dogs\n", dogs))
            .or_else(|| follow(text, "## 1. Cats\n", "Cats purr. They nap.\n\n## 2. Dogs"))
            .or_else(|| follow(text, "answer\".\n1.", " Cats\n2. Dogs\n3. Birds\n\nThe"))
            .or_else(|| follow(text, "Pets?", " Cats, dogs and birds."))
            .flatten()
    }

    fn one_line(text: &str) -> Option<u8> {
        follow(text, "answer\".\n1.", " Greeting")
            .or_else(|| follow(text, "Hi!", " Hello."))
            .flatten()
    }

    fn run(
        backend: Box<Scripted>,
        prompt: &str,
        parallel: ParallelParams,
        max_tokens: usize,
        stop: &[&str],
    ) -> (GenerateOutput, Session) {
        let tokenizer = bytes();
        let mut session = Session::new(backend);
        let params = GenerateParams {
            max_tokens,
            sampler: SamplerParams::greedy(),
            stop: stop.iter().map(|s| s.to_string()).collect(),
            parallel: Some(parallel),
            ..GenerateParams::default()
        };
        let prompt = tokenizer.encode(prompt, false, false);
        let mut streamed = String::new();
        let out = session
            .generate(&tokenizer, &prompt, &params, |t| {
                streamed.push_str(t);
                true
            })
            .unwrap();
        assert_eq!(streamed, out.text, "streamed text must equal the returned text");
        // The cache holds the prompt, or with it what was generated in turn.
        assert!(session.tokens().starts_with(&prompt));
        assert_eq!(session.backend().n_past(), session.tokens().len());
        (out, session)
    }

    #[test]
    fn parts_are_written_side_by_side_and_joined() {
        let par = ParallelParams {
            repair: false,
            ..ParallelParams::default()
        };
        let (out, session) = run(Scripted::new(pets, 16), "Pets?", par, 1000, &[]);
        assert_eq!(out.outline, ["Cats", "Dogs", "Birds"]);
        assert_eq!(
            out.text,
            "Cats purr. They nap.\n\nDogs bark. They run.\n\n\
             Birds sing. They fly on and on. They nest."
        );
        assert_eq!((out.stop_reason, out.seams_repaired), (StopReason::EndToken, 0));
        assert_eq!(out.tokens.len(), out.text.len());
        assert_eq!(session.tokens().len(), "Pets?".len());
    }

    #[test]
    fn an_opening_that_does_not_fit_is_written_again() {
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", ParallelParams::default(), 1000, &[]);
        // After the cats the model would have started the dogs differently; the birds open
        // the same way wherever they stand.
        assert_eq!(
            out.text,
            "Cats purr. They nap.\n\nAnd so dogs bark. They run.\n\n\
             Birds sing. They fly on and on. They nest."
        );
        assert_eq!(out.seams_repaired, 1);
    }

    #[test]
    fn long_parts_are_cut_at_the_end_of_a_sentence() {
        let par = ParallelParams {
            chunk_tokens: 16,
            ..ParallelParams::default()
        };
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", par.clone(), 1000, &[]);
        // Sixteen tokens end inside the second sentence of each part, which is finished.
        let birds = "Birds sing. They fly on and on.";
        assert_eq!(out.text, format!("Cats purr. They nap.\n\nAnd so dogs bark. They run.\n\n{birds}"));
        // The plan cut the parts, not the request's limit: the answer is not cut short.
        assert_eq!(out.stop_reason, StopReason::EndToken);

        // Without mending, the limit is exact.
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", ParallelParams { repair: false, ..par }, 1000, &[]);
        assert_eq!(out.text, "Cats purr. They\n\nDogs bark. They\n\nBirds sing. They");

        // Parts cut by the request's own limit end it short.
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", ParallelParams::default(), 48, &[]);
        assert_eq!((out.outline.len(), out.stop_reason), (3, StopReason::MaxTokens));
    }

    #[test]
    fn stop_strings_end_the_answer_in_the_part_they_occur_in() {
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", ParallelParams::default(), 1000, &["bark"]);
        // What follows the part with the stop string is left out.
        assert_eq!(out.text, "Cats purr. They nap.\n\nDogs");
        assert_eq!(out.stop_reason, StopReason::StopString);
    }

    #[test]
    fn finished_parts_are_not_evaluated_further() {
        let par = ParallelParams {
            repair: false,
            ..ParallelParams::default()
        };
        let backend = Scripted::new(pets, 16);
        let steps = backend.steps.clone();
        run(backend, "Pets?", par, 1000, &[]);
        let steps = steps.lock().unwrap();
        // The headings but for their last tokens, then a step for all three parts.
        let headings = 3 * "\n\n## 1. Cats\n".len() + 1 - 3;
        assert_eq!(steps[..3], [32, headings - 32, 3]);
        // The cats and the dogs are done after some twenty tokens; the birds go on alone.
        assert!(steps[3..].iter().filter(|&&width| width == 1).count() > 15, "{steps:?}");
        assert_eq!(steps.last(), Some(&1));
    }

    #[test]
    fn generation_is_as_usual_where_a_plan_does_not_apply() {
        // No branches on this backend.
        let (out, session) = run(Scripted::new(pets, 0), "Pets?", ParallelParams::default(), 1000, &[]);
        assert_eq!((out.text.as_str(), out.outline.len()), (" Cats, dogs and birds.", 0));
        assert_eq!(session.tokens().len(), "Pets? Cats, dogs and birds.".len());
        // An outline of one line, and one that says there is nothing to outline.
        let (out, _) = run(Scripted::new(one_line, 16), "Hi!", ParallelParams::default(), 1000, &[]);
        assert_eq!((out.text.as_str(), out.outline.len(), out.plan_tokens), (" Hello.", 0, 0));
        fn direct(text: &str) -> Option<u8> {
            follow(text, "answer\".\n1.", " Direct answer.\n2. Paris").or_else(|| follow(text, "Capital?", " Paris.")).flatten()
        }
        let (out, _) = run(Scripted::new(direct, 16), "Capital?", ParallelParams::default(), 1000, &[]);
        assert_eq!((out.text.as_str(), out.outline.len()), (" Paris.", 0));
        // Too few tokens to be worth it, and fewer parts than two.
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", ParallelParams::default(), 20, &[]);
        assert_eq!(out.text, " Cats, dogs and bird");
        let single = ParallelParams {
            max_chunks: 1,
            ..ParallelParams::default()
        };
        let (out, _) = run(Scripted::new(pets, 16), "Pets?", single, 1000, &[]);
        assert_eq!(out.text, " Cats, dogs and birds.");
    }

    #[test]
    fn a_plan_is_fitted_to_the_length_of_the_answer() {
        // Too short for a plan; then more parts, and longer ones, the longer the answer.
        assert_eq!(Sizing::new(149, 16), None);
        let short = Sizing::new(150, 16).unwrap();
        assert_eq!((short.parts, short.part_words, short.plan_tokens(), short.chunk_tokens()), (4, 40, 80, 79));
        let medium = Sizing::new(600, 16).unwrap();
        assert_eq!((medium.parts, medium.part_words), (8, 80));
        let long = Sizing::new(6000, 16).unwrap();
        assert_eq!((long.parts, long.part_words, long.chunk_tokens()), (8, 750, 1500));
        assert_eq!(Sizing::new(6000, 3).unwrap().parts, 3);

        assert_eq!((calibrated(10), calibrated(130), calibrated(1000)), (60, 780, 1800));

        // The number counts once it is known to be whole.
        assert_eq!(parse_estimate(" 30", false), None);
        assert_eq!(parse_estimate(" 300 words", false), Some(Some(300)));
        assert_eq!(parse_estimate(" 300", true), Some(Some(300)));
        assert_eq!(parse_estimate(" 1,200-1,500", false), Some(Some(1200)));
        assert_eq!(parse_estimate(" 2k words", false), Some(Some(2000)));
        assert_eq!(parse_estimate(" 1.5 thousand", false), Some(None));
        assert_eq!(parse_estimate(" three", false), Some(None));
        assert_eq!(parse_estimate("", true), Some(None));

        let sizing = Sizing::new(600, 16).unwrap();
        let request = outline_request(16, Some(&sizing));
        assert!(request.starts_with(&format!("{ESTIMATE_REQUEST} 600\nOutline")), "{request}");
        assert!(request.contains("at most 8 lines") && request.ends_with("\n1."), "{request}");
        assert!(shared_text(16, Some(&sizing), &["Why".to_string()]).contains("in about 80 words of plain prose"));
    }

    #[test]
    fn an_adaptive_plan_asks_for_the_length_first() {
        let par = ParallelParams {
            adaptive: true,
            ..ParallelParams::default()
        };
        fn long(text: &str) -> Option<u8> {
            follow(text, "## 3. Birds\n", "Birds sing. They fly on and on. They nest in trees and hedges. They eat.")
                .or_else(|| follow(text, "## 2. Dogs\n", "Dogs bark. They run."))
                .or_else(|| follow(text, "## 1. Cats\n", "Cats purr. They nap.\n\n## 2. Dogs"))
                .or_else(|| follow(text, "sentence.\n1.", " Cats\n2. Dogs\n3. Birds\n\nThe"))
                .or_else(|| follow(text, "of my answer:", " 600 words"))
                .flatten()
        }
        let (out, session) = run(Scripted::new(long, 16), "Pets?", par.clone(), 1000, &[]);
        assert_eq!((out.estimated_words, out.outline.len()), (Some(600), 3));
        // The birds go on when the cats and the dogs are done: half as long again as the
        // longer of those, and then to the end of their sentence.
        let birds = "Birds sing. They fly on and on. They nest in trees and hedges.";
        assert_eq!(out.text, format!("Cats purr. They nap.\n\nDogs bark. They run.\n\n{birds}"));
        assert_eq!(out.stop_reason, StopReason::EndToken);
        assert_eq!(session.tokens().len(), "Pets?".len());

        // A short answer is written as usual, with no outline at all.
        fn short(text: &str) -> Option<u8> {
            follow(text, "of my answer:", " 40 words").or_else(|| follow(text, "Pets?", " Cats, dogs and birds.")).flatten()
        }
        let (out, session) = run(Scripted::new(short, 16), "Pets?", par.clone(), 1000, &[]);
        assert_eq!((out.text.as_str(), out.outline.len(), out.plan_tokens), (" Cats, dogs and birds.", 0, 0));
        assert_eq!(session.tokens().len(), "Pets? Cats, dogs and birds.".len());

        // Without a number the plan is the usual one.
        fn wordy(text: &str) -> Option<u8> {
            follow(text, "of my answer:", " as long as it takes").or_else(|| Some(pets(text))).flatten()
        }
        let (out, _) = run(Scripted::new(wordy, 16), "Pets?", par, 1000, &[]);
        assert_eq!((out.estimated_words, out.outline.len()), (None, 3));
    }

    #[test]
    fn the_outline_is_limited_to_the_parts_allowed() {
        let two = ParallelParams {
            max_chunks: 2,
            repair: false,
            ..ParallelParams::default()
        };
        // The request names the limit, which the scripted model does not read; the third
        // line is left out all the same.
        fn two_lines(text: &str) -> Option<u8> {
            follow(text, "## 2. Dogs\n", "Dogs bark.")
                .or_else(|| follow(text, "## 1. Cats\n", "Cats purr."))
                .or_else(|| follow(text, "answer\".\n1.", " Cats\n2. Dogs\n3. Birds\n"))
                .flatten()
        }
        let (out, _) = run(Scripted::new(two_lines, 16), "Pets?", two, 1000, &[]);
        assert_eq!(out.outline, ["Cats", "Dogs"]);
        assert_eq!(out.text, "Cats purr.\n\nDogs bark.");
    }

    #[test]
    fn parts_wait_for_room_in_whole_token_groups() {
        let par = ParallelParams {
            repair: false,
            ..ParallelParams::default()
        };
        // Steps cost the same up to a multiple of two tokens: of three parts two are written
        // at a time, the third once one of them has ended; the answer is the same.
        let mut backend = Scripted::new(pets, 16);
        backend.group = 2;
        let steps = backend.steps.clone();
        let (out, _) = run(backend, "Pets?", par.clone(), 1000, &[]);
        let (alone, _) = run(Scripted::new(pets, 16), "Pets?", par, 1000, &[]);
        assert_eq!(out.text, alone.text);
        let steps = steps.lock().unwrap();
        // After the headings (three calls): never three parts at once.
        assert_eq!(steps[2], 3, "{steps:?}");
        assert!(steps[3..].iter().all(|&w| w <= 2), "{steps:?}");
        assert!(steps[3..].iter().filter(|&&w| w == 2).count() > 20, "{steps:?}");
        assert_eq!(side_by_side(7, 16, 4), 4);
        assert_eq!(side_by_side(3, 16, 4), 3);
        assert_eq!(side_by_side(13, 8, 4), 8);
        assert_eq!(side_by_side(5, 3, 4), 3);
    }

    #[test]
    fn later_parts_are_passed_on_while_others_are_still_written() {
        // The birds take far longer than the cats and the dogs; the dogs are passed on, their
        // seam mended, before the birds are done.
        fn slow(text: &str) -> Option<u8> {
            let birds = "Birds sing. They fly on and on, and on and on, and on and on and on. They nest.";
            follow(text, "## 3. Birds\n", birds).or_else(|| Some(pets(text))).flatten()
        }
        let tokenizer = bytes();
        let backend = Scripted::new(slow, 16);
        let steps = backend.steps.clone();
        let mut session = Session::new(backend);
        let params = GenerateParams {
            max_tokens: 1000,
            sampler: SamplerParams::greedy(),
            parallel: Some(ParallelParams::default()),
            ..GenerateParams::default()
        };
        let prompt = tokenizer.encode("Pets?", false, false);
        // The number of evaluations when each piece of text came.
        let mut seen: Vec<(String, usize)> = Vec::new();
        let out = session
            .generate(&tokenizer, &prompt, &params, |t| {
                if !t.is_empty() {
                    seen.push((t.to_string(), steps.lock().unwrap().len()));
                }
                true
            })
            .unwrap();
        assert!(out.text.contains("And so dogs bark."), "{}", out.text);
        let total = steps.lock().unwrap().len();
        let mut so_far = String::new();
        let mut dogs_at = None;
        for (piece, at) in &seen {
            so_far.push_str(piece);
            if dogs_at.is_none() && so_far.contains("dogs bark") {
                dogs_at = Some(*at);
            }
        }
        let dogs_at = dogs_at.expect("the dogs were passed on");
        assert!(dogs_at + 10 < total, "the dogs came after {dogs_at} of {total} evaluations");
        assert_eq!(so_far, out.text);
        assert!(out.parallel_tokens > 0 && out.parallel_time > Duration::ZERO);
    }

    #[test]
    fn guesses_speed_up_the_outline_but_do_not_change_it() {
        let par = ParallelParams::default();
        let (plain, _) = run(Scripted::new(pets, 16), "Pets?", par.clone(), 1000, &[]);
        let mut backend = Scripted::new(pets, 16);
        backend.draft = 7;
        let guessed = backend.guessed.clone();
        let (drafted, session) = run(backend, "Pets?", par, 1000, &[]);
        assert_eq!((drafted.text, drafted.outline, drafted.plan_tokens), (plain.text, plain.outline, plain.plan_tokens));
        // The numbers of the second and third lines at least.
        assert!(*guessed.lock().unwrap() >= 2);
        assert_eq!(session.tokens().len(), "Pets?".len());
        let tokenizer = bytes();
        assert_eq!(tokenizer.decode(&outline_guess(&tokenizer, b"1. Cats\n2. Dogs\n", &[], 4), false), "3.");
        assert!(outline_guess(&tokenizer, b"1. Cats\n\n", &[], 4).is_empty());
    }

    #[test]
    fn a_model_reasons_first_and_the_answer_after_it_is_planned() {
        fn thinks(text: &str) -> Option<u8> {
            follow(text, "## 3. Birds\n", "Birds sing. They nest.")
                .or_else(|| follow(text, "## 2. Dogs\n", "Dogs bark. They run."))
                .or_else(|| follow(text, "## 1. Cats\n", "Cats purr. They nap.\n\n## 2. Dogs"))
                .or_else(|| follow(text, "answer\".\n1.", " Cats\n2. Dogs\n3. Birds\n\nThe"))
                .or_else(|| follow(text, "Pets?", "Hm, pets.</think>"))
                .flatten()
        }
        let tokenizer = bytes();
        let mut session = Session::new(Scripted::new(thinks, 16));
        let params = GenerateParams {
            max_tokens: 1000,
            sampler: SamplerParams::greedy(),
            parallel: Some(ParallelParams {
                repair: false,
                ..ParallelParams::default()
            }),
            plan_after: Some("</think>".into()),
            ..GenerateParams::default()
        };
        let prompt = tokenizer.encode("Pets?", false, false);
        let mut streamed = String::new();
        let out = session
            .generate(&tokenizer, &prompt, &params, |t| {
                streamed.push_str(t);
                true
            })
            .unwrap();
        assert_eq!(out.outline, ["Cats", "Dogs", "Birds"]);
        assert_eq!(out.text, "Hm, pets.</think>Cats purr. They nap.\n\nDogs bark. They run.\n\nBirds sing. They nest.");
        assert_eq!(streamed, out.text);
        assert_eq!(out.stop_reason, StopReason::EndToken);

        // Reasoning that does not end within the limit is all there is.
        let params = GenerateParams { max_tokens: 5, ..params };
        let out = session.generate(&tokenizer, &prompt, &params, |_| true).unwrap();
        assert_eq!((out.text.as_str(), out.stop_reason, out.outline.len()), ("Hm, p", StopReason::MaxTokens, 0));
    }
}

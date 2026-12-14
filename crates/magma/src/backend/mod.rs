//! Execution backends. A backend owns the KV cache for one sequence and evaluates tokens.

pub mod cpu;
pub mod vk;

use crate::error::Result;
use crate::tokenizer::TokenId;

pub trait Backend: Send {
    /// Evaluate `tokens` at the positions following what is already cached, append them to
    /// the cache, and return the logits (one per vocabulary entry) for the last token.
    ///
    /// Fails without changing the cache if `tokens` is empty or does not fit the context.
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>>;

    /// Number of positions currently cached.
    fn n_past(&self) -> usize;

    /// Maximum number of positions.
    fn n_ctx(&self) -> usize;

    /// Forget cached positions `>= n`. No-op if `n >= n_past()`.
    ///
    /// A model with recurrent layers can only go back to where its state was saved (see
    /// [`Backend::checkpoint`]) or to the start, so fewer than `n` positions may remain:
    /// read [`Backend::n_past`] afterwards.
    fn truncate(&mut self, n: usize);

    /// Make the current position one that [`Backend::truncate`] can return to exactly.
    /// Only models with recurrent layers need this; a few recent checkpoints are kept.
    fn checkpoint(&mut self) {}

    /// Whether [`Backend::truncate`] can only return to positions saved with
    /// [`Backend::checkpoint`].
    fn keeps_checkpoints(&self) -> bool {
        false
    }

    /// Largest number of tokens worth passing to one `eval` call.
    fn max_batch(&self) -> usize;

    /// [`Backend::eval`], returning the logits after every token instead of only the last.
    fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(crate::error::Error::InvalidInput("no tokens to evaluate".into()));
        }
        tokens.iter().map(|t| self.eval(std::slice::from_ref(t))).collect()
    }

    /// How many guessed tokens are worth checking along with a certain one in a single
    /// [`Backend::eval_each`] call; 0 if that is no faster than evaluating them in turn.
    fn max_draft(&self) -> usize {
        0
    }

    fn name(&self) -> &'static str;
}

pub(crate) fn check_eval_args(
    tokens: &[TokenId],
    n_past: usize,
    n_ctx: usize,
    n_vocab: usize,
) -> Result<()> {
    use crate::error::Error;
    if tokens.is_empty() {
        return Err(Error::InvalidInput("no tokens to evaluate".into()));
    }
    if n_past + tokens.len() > n_ctx {
        return Err(Error::InvalidInput(format!(
            "context overflow: {} cached + {} new tokens exceed the context size of {n_ctx}",
            n_past,
            tokens.len()
        )));
    }
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
        return Err(Error::InvalidInput(format!(
            "token id {bad} is outside the vocabulary of {n_vocab} tokens"
        )));
    }
    Ok(())
}

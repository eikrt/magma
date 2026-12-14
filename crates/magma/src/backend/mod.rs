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
    fn truncate(&mut self, n: usize);

    /// Largest number of tokens worth passing to one `eval` call.
    fn max_batch(&self) -> usize;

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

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

    /// For how many tokens one [`Backend::eval_branches`] call can return logits; 0 if the
    /// backend cannot evaluate branches for its model.
    fn max_branches(&self) -> usize {
        0
    }

    /// Evaluate tokens of several sequences ("branches") that share the first `base` cached
    /// positions and continue them independently of each other. The tokens are appended to
    /// the cache in the order given, which for the tokens of one branch is their order in
    /// it; returns the logits after each of the last `n_out` of them.
    ///
    /// Every token sees the shared positions and the earlier tokens of its own branch and
    /// of its parent, and says where it stands in the sequence that these make up. Branches
    /// may start and stop at any time, but the first token of a branch may not come in a
    /// call that also holds tokens of its parent. All cached positions after `base` must
    /// come from calls with the same `base`: the cache is of no use for anything else until
    /// it is cut back with [`Backend::truncate`], which a model with recurrent layers can
    /// only do to a position saved with [`Backend::checkpoint`], such as `base` itself.
    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let _ = (base, tokens, n_out);
        Err(crate::error::Error::Unsupported(format!(
            "the {} backend cannot evaluate branches for this model",
            self.name()
        )))
    }

    /// Say that these branches will get no more tokens and be nobody's parent from now on:
    /// a model with recurrent layers keeps a state for every branch, which this releases.
    fn forget_branches(&mut self, branches: &[u32]) {
        let _ = branches;
    }

    fn name(&self) -> &'static str;
}

/// The branches that start in `tokens`, given whether a branch is `known` already, each
/// with its parent. Fails if a parent has tokens in the same call.
pub(crate) fn new_branches(tokens: &[BranchToken], known: impl Fn(u32) -> bool) -> Result<Vec<(u32, u32)>> {
    let mut new: Vec<(u32, u32)> = Vec::new();
    for t in tokens {
        if !known(t.branch) && !new.iter().any(|&(branch, _)| branch == t.branch) {
            if t.parent != 0 && tokens.iter().any(|other| other.branch == t.parent) {
                return Err(crate::error::Error::InvalidInput(format!(
                    "branch {} starts in a call that continues its parent",
                    t.branch
                )));
            }
            new.push((t.branch, t.parent));
        }
    }
    Ok(new)
}

/// A token for [`Backend::eval_branches`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchToken {
    pub token: TokenId,
    /// The branch it continues: any number but zero.
    pub branch: u32,
    /// A branch whose earlier tokens it sees as well, or zero for none.
    pub parent: u32,
    /// Its position in its sequence: the number of tokens it follows, the shared ones
    /// included.
    pub position: usize,
}

/// Checks the arguments of [`Backend::eval_branches`].
pub(crate) fn check_branch_args(
    base: usize,
    tokens: &[BranchToken],
    n_out: usize,
    n_past: usize,
    n_ctx: usize,
    n_vocab: usize,
    max_out: usize,
) -> Result<()> {
    use crate::error::Error;
    let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
    check_eval_args(&ids, n_past, n_ctx, n_vocab)?;
    if n_out > tokens.len().min(max_out) {
        return Err(Error::InvalidInput(format!(
            "logits for {n_out} of {} branch tokens were asked for; the limit is {max_out}",
            tokens.len()
        )));
    }
    if base == 0 || base > n_past {
        return Err(Error::InvalidInput(format!(
            "branches from position {base} do not fit a cache of {n_past} positions"
        )));
    }
    if tokens.iter().any(|t| t.branch == 0 || t.position < base || t.position >= n_ctx) {
        return Err(Error::InvalidInput("a branch token without a branch or outside the context".into()));
    }
    Ok(())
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

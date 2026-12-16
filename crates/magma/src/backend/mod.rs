//! Execution backends. A backend owns the KV cache for one sequence and evaluates tokens;
//! a [`MultiBackend`] owns several.

mod branches;
pub mod cpu;
pub mod gpu;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod vk;

use crate::error::Result;
use crate::tokenizer::TokenId;

/// Saved recurrent states a backend keeps per sequence for going back to an earlier
/// position.
pub const MAX_CHECKPOINTS: usize = 8;

/// Which checkpoint to give up when there are [`MAX_CHECKPOINTS`] and another is taken:
/// the one closest after its predecessor (the first one's predecessor is the start), the
/// earliest of those. `positions` are in increasing order.
///
/// Dropping the oldest instead would leave only the latest positions: the ones taken every
/// few tokens while guessing ahead during generation push out those in the prompt, and a
/// next prompt that differs anywhere before the reply is then read again from the start.
/// This way the closely spaced ones replace each other and the rest stay spread out.
pub fn crowded_checkpoint(positions: impl IntoIterator<Item = usize>) -> Option<usize> {
    let mut before = 0;
    let mut best: Option<(usize, usize)> = None;
    for (i, at) in positions.into_iter().enumerate() {
        let gap = at.saturating_sub(before);
        if best.is_none_or(|(_, g)| gap < g) {
            best = Some((i, gap));
        }
        before = at;
    }
    best.map(|(i, _)| i)
}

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
    /// Only models with recurrent layers need this; [`MAX_CHECKPOINTS`] are kept, spread
    /// over the cache (see [`crowded_checkpoint`]).
    fn checkpoint(&mut self) {}

    /// Whether [`Backend::truncate`] can only return to positions saved with
    /// [`Backend::checkpoint`].
    fn keeps_checkpoints(&self) -> bool {
        false
    }

    /// Largest number of tokens worth passing to one `eval` call.
    fn max_batch(&self) -> usize;

    /// Calls are cheapest per token for multiples of this many tokens: one of a few more
    /// costs as much as one of the next multiple.
    fn token_group(&self) -> usize {
        1
    }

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

/// What one sequence ("slot") of a [`MultiBackend`] evaluates in a step: as
/// [`Backend::eval_each`] with logits after the last `n_out` tokens, or with `branches`
/// (their base and the tokens, whose ids `tokens` repeats) as [`Backend::eval_branches`].
#[derive(Debug, Clone, Copy)]
pub struct Work<'a> {
    pub slot: usize,
    pub tokens: &'a [TokenId],
    pub n_out: usize,
    pub branches: Option<(usize, &'a [BranchToken])>,
}

/// A backend that keeps several sequences ("slots"), each with a cache of its own, and
/// evaluates tokens of several of them in one step. The weights are read once per step
/// whatever the number of sequences, so a step for several costs little more than one for
/// a single sequence, the way a step of planned parallel decoding does (see
/// [`crate::batch`], which serves each slot as a [`Backend`]).
pub trait MultiBackend: Send {
    fn n_slots(&self) -> usize;
    /// The positions of one slot.
    fn n_ctx(&self) -> usize;
    /// The most tokens of one step, all slots together.
    fn max_batch(&self) -> usize;
    /// The most rows of logits of one step, all slots together.
    fn max_rows(&self) -> usize;
    /// As [`Backend::token_group`].
    fn token_group(&self) -> usize {
        1
    }
    /// As in [`Backend`], for one slot.
    fn max_draft(&self) -> usize;
    fn max_branches(&self) -> usize;
    fn keeps_checkpoints(&self) -> bool;
    fn n_past(&self, slot: usize) -> usize;
    fn truncate(&mut self, slot: usize, n: usize);
    fn checkpoint(&mut self, slot: usize);
    fn forget_branches(&mut self, slot: usize, branches: &[u32]);
    /// Fails if `work` could not be evaluated as it is, alone or in a step with others;
    /// [`MultiBackend::step`] then fails as a whole.
    fn check(&self, work: &Work<'_>) -> Result<()>;
    /// Evaluate the work of several slots, at most one item per slot, in one step; returns
    /// the rows of logits of each item.
    fn step(&mut self, work: &[Work<'_>]) -> Result<Vec<Vec<Vec<f32>>>>;
    fn name(&self) -> &'static str;
}

/// The first layers of a model, or some in the middle, on a device of their own (see
/// [`crate::rpc`]). It keeps the caches of these layers for every slot.
pub trait FrontStage: Send {
    /// Evaluate `work` as [`MultiBackend::step`] does, but return the residual `[n_embd]`
    /// of every token after the last layer of the stage instead of logits. `input` is the
    /// residual after the stage before this one, or nothing for the first.
    fn forward(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<f32>>;
    /// As in [`MultiBackend`].
    fn n_slots(&self) -> usize;
    fn n_past(&self, slot: usize) -> usize;
    fn truncate(&mut self, slot: usize, n: usize);
    fn checkpoint(&mut self, slot: usize);
    fn forget_branches(&mut self, slot: usize, branches: &[u32]);
}

/// The last layers of a model with its output head.
pub trait LastStage: MultiBackend {
    /// [`MultiBackend::step`] from the residual after the stage before this one.
    fn step_from(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<Vec<Vec<f32>>>>;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_crowded_checkpoint_is_given_up() {
        assert_eq!(crowded_checkpoint([]), None);
        // The one closest after its predecessor; the first one's is the start.
        assert_eq!(crowded_checkpoint([100, 200, 210, 400]), Some(2));
        assert_eq!(crowded_checkpoint([5, 200, 300]), Some(0));
        // Evenly spaced: the earliest, so that the recent ones stay dense.
        assert_eq!(crowded_checkpoint([256, 512, 768]), Some(0));

        // Guessing ahead saves a position every few tokens: those replace each other,
        // and the ones in the prompt stay.
        let mut kept = vec![256, 512, 768, 900];
        for at in (905..2000).step_by(5) {
            if kept.len() >= MAX_CHECKPOINTS {
                kept.remove(crowded_checkpoint(kept.iter().copied()).unwrap());
            }
            kept.push(at);
        }
        assert!(kept.starts_with(&[256, 512, 768]), "{kept:?}");
        assert!(kept.windows(2).all(|w| w[1] - w[0] <= 400), "spread over the reply too: {kept:?}");
        assert_eq!(kept.last(), Some(&1995));
    }
}

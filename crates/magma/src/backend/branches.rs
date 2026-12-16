//! The sequences that branches make up (see [`Backend::eval_branches`]), for what depends on
//! more than which cached positions a token sees: sparse attention reads whole blocks of
//! consecutive tokens, and n-gram embeddings the last few. In the cache the tokens of
//! branches lie in the order they were evaluated, so neither follows from the positions.
//!
//! [`Backend::eval_branches`]: super::Backend::eval_branches

use super::BranchToken;
use crate::tokenizer::TokenId;

/// A complete block of a branch: some of its members may be shared or its parent's, but the
/// last one is its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Block {
    pub branch: u32,
    /// Where its first token stands in the sequence.
    pub first: usize,
    /// The cached positions of its tokens, in order.
    pub members: Vec<u32>,
}

/// What some tokens add.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Added {
    /// The blocks they complete, which get the next numbers in this order.
    pub blocks: Vec<Block>,
    /// For every token the last tokens of its sequence, itself included.
    pub windows: Vec<Vec<TokenId>>,
    /// The most complete blocks that one of the tokens sees.
    pub most_blocks: usize,
}

#[derive(Debug, Clone)]
struct Sequence {
    branch: u32,
    len: usize,
    /// The cached positions of the block that is not complete yet.
    open: Vec<u32>,
    recent: Vec<TokenId>,
}

/// The sequences of all branches from one base.
#[derive(Debug, Clone)]
pub(crate) struct Branches {
    pub base: usize,
    /// Tokens per block.
    block: usize,
    /// Tokens per window.
    window: usize,
    /// Blocks so far: those complete before the base, and after them those of the branches.
    pub n_blocks: usize,
    /// What the branches share.
    shared: Sequence,
    sequences: Vec<Sequence>,
}

impl Branches {
    /// Branches after the first `base` cached positions, of which `tokens` are the last ones
    /// (as many as a window needs, or all).
    pub fn new(base: usize, tokens: &[TokenId], block: usize, window: usize) -> Self {
        let shared = Sequence {
            branch: 0,
            len: base,
            open: (base / block * block..base).map(|p| p as u32).collect(),
            recent: tokens[tokens.len().saturating_sub(window)..].to_vec(),
        };
        Self {
            base,
            block,
            window,
            n_blocks: base / block,
            shared,
            sequences: Vec::new(),
        }
    }

    /// The number of blocks that are complete before the base.
    pub fn shared_blocks(&self) -> usize {
        self.base / self.block
    }

    /// Add `tokens`, which go to the cached positions from `n_past` on.
    pub fn extend(&mut self, tokens: &[BranchToken], n_past: usize) -> Added {
        let mut added = Added::default();
        for (i, t) in tokens.iter().enumerate() {
            let find = |id: u32| self.sequences.iter().position(|s| s.branch == id);
            let (own, parent) = (find(t.branch), find(t.parent));
            let at = own.unwrap_or_else(|| {
                let from = parent.map_or(&self.shared, |p| &self.sequences[p]);
                let new = Sequence { branch: t.branch, ..from.clone() };
                self.sequences.push(new);
                self.sequences.len() - 1
            });
            let s = &mut self.sequences[at];
            s.len += 1;
            s.open.push((n_past + i) as u32);
            s.recent.push(t.token);
            s.recent.drain(..s.recent.len().saturating_sub(self.window));
            added.windows.push(s.recent.clone());
            if s.open.len() == self.block {
                added.blocks.push(Block {
                    branch: t.branch,
                    first: s.len - self.block,
                    members: std::mem::take(&mut s.open),
                });
            }
            added.most_blocks = added.most_blocks.max(s.len / self.block);
        }
        self.n_blocks += added.blocks.len();
        added
    }

    /// These branches get no more tokens and are nobody's parent from now on. Their blocks
    /// keep their numbers.
    pub fn forget(&mut self, branches: &[u32]) {
        self.sequences.retain(|s| !branches.contains(&s.branch));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(token: TokenId, branch: u32, parent: u32) -> BranchToken {
        BranchToken { token, branch, parent, position: 0 }
    }

    #[test]
    fn blocks_and_windows_follow_each_branch() {
        // Six shared tokens: one block of four, and two tokens of the next.
        let mut b = Branches::new(6, &[13, 14, 15], 4, 3);
        assert_eq!((b.shared_blocks(), b.n_blocks), (1, 1));
        let added = b.extend(&[token(20, 1, 0), token(30, 2, 0)], 6);
        assert_eq!(added.blocks, []);
        assert_eq!(added.windows, [[14, 15, 20], [14, 15, 30]]);
        assert_eq!(added.most_blocks, 1);
        // Both complete a block with the two shared tokens and their own.
        let added = b.extend(&[token(21, 1, 0), token(31, 2, 0), token(22, 1, 0)], 8);
        let block = |branch, first, members: &[u32]| Block { branch, first, members: members.to_vec() };
        assert_eq!(added.blocks, [block(1, 4, &[4, 5, 6, 8]), block(2, 4, &[4, 5, 7, 9])]);
        assert_eq!(added.windows, [[15, 20, 21], [15, 30, 31], [20, 21, 22]]);
        assert_eq!((added.most_blocks, b.n_blocks), (2, 3));
        // A child continues its parent's open block; another one does so on its own.
        let added = b.extend(&[token(40, 3, 1), token(50, 4, 1)], 11);
        assert_eq!(added.windows, [[21, 22, 40], [21, 22, 50]]);
        b.forget(&[1, 4]);
        let added = b.extend(&[token(41, 3, 1), token(42, 3, 1)], 13);
        assert_eq!(added.blocks, [block(3, 8, &[10, 11, 13, 14])]);
        assert_eq!((added.most_blocks, b.n_blocks), (3, 4));
    }
}

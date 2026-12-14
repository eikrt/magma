//! Guessing the tokens to come, for speculative decoding: guessed tokens are evaluated
//! together with a certain one, which is cheaper than evaluating them in turn, and kept
//! for as long as the model then makes the same choices.

use crate::tokenizer::TokenId;

/// The shortest ending of the history that counts as having occurred before.
const MIN_MATCH: usize = 3;
/// Endings are compared up to this length.
const MAX_MATCH: usize = 32;

/// Guess up to `max` tokens that follow `history` from the history itself: text often
/// continues the way it did after an earlier occurrence of its final tokens. Of the
/// earlier occurrences, the one that shares the longest ending with the history is
/// followed (the latest of them, if several do). Empty when there is none.
pub fn lookup(history: &[TokenId], max: usize) -> Vec<TokenId> {
    let len = history.len();
    if max == 0 || len <= MIN_MATCH {
        return Vec::new();
    }
    let last = history[len - 1];
    // (shared length, end of the earlier occurrence)
    let mut best = (0, 0);
    for end in (MIN_MATCH..len).rev() {
        if history[end - 1] != last {
            continue;
        }
        let shared = (1..end.min(MAX_MATCH))
            .find(|&back| history[end - 1 - back] != history[len - 1 - back])
            .unwrap_or(end.min(MAX_MATCH));
        if shared > best.0 {
            best = (shared, end);
            if shared == MAX_MATCH {
                break;
            }
        }
    }
    let (shared, end) = best;
    if shared < MIN_MATCH {
        return Vec::new();
    }
    let follow = &history[end..];
    follow[..follow.len().min(max)].to_vec()
}

/// Decides how many tokens to guess at each step from how the guesses have fared.
///
/// A wrong guess costs time, so guessing starts small, grows while everything is kept,
/// and pauses for a growing number of steps while guesses keep failing.
#[derive(Debug, Clone)]
pub struct Pace {
    max: usize,
    len: usize,
    /// Steps left without guessing.
    pause: usize,
    /// The pause that the next failure brings.
    next_pause: usize,
}

impl Pace {
    const MAX_PAUSE: usize = 32;

    pub fn new(max: usize) -> Self {
        Self {
            max,
            len: max.min(1),
            pause: 0,
            next_pause: 1,
        }
    }

    /// How many tokens to guess at this step.
    pub fn take(&mut self) -> usize {
        if self.pause > 0 {
            self.pause -= 1;
            return 0;
        }
        self.len
    }

    /// All guesses of a step were kept.
    pub fn kept(&mut self) {
        self.len = (2 * self.len + 1).min(self.max);
        self.next_pause = 1;
    }

    /// A guess of a step was wrong, after `n_kept` right ones.
    pub fn failed(&mut self, n_kept: usize) {
        self.len = self.max.min(1);
        if n_kept == 0 {
            self.pause = self.next_pause;
            self.next_pause = (2 * self.next_pause).min(Self::MAX_PAUSE);
        } else {
            self.next_pause = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_continues_the_latest_earlier_occurrence() {
        // "1 2 3" occurred twice before; the later one was followed by 7 8.
        let h = [1, 2, 3, 4, 5, 1, 2, 3, 7, 8, 1, 2, 3];
        assert_eq!(lookup(&h, 2), [7, 8]);
        assert_eq!(lookup(&h, 1), [7]);
        // What follows may run into the ending itself, and stops at the end.
        assert_eq!(lookup(&h, 9), [7, 8, 1, 2, 3]);
        assert_eq!(lookup(&h, 0), Vec::<TokenId>::new());
    }

    #[test]
    fn lookup_prefers_the_longest_shared_ending() {
        // "1 2 3" occurs twice; the earlier occurrence also shares the 0 before it.
        assert_eq!(lookup(&[0, 1, 2, 3, 5, 9, 1, 2, 3, 6, 0, 1, 2, 3], 1), [5]);
        // Three tokens are enough, two are not.
        assert_eq!(lookup(&[9, 1, 2, 3, 5, 6, 8, 1, 2, 3], 2), [5, 6]);
        assert_eq!(lookup(&[9, 2, 3, 5, 6, 1, 2, 3], 2), Vec::<TokenId>::new());
    }

    #[test]
    fn lookup_gives_up_without_an_earlier_occurrence() {
        assert_eq!(lookup(&[1, 2, 3, 4, 5], 4), Vec::<TokenId>::new());
        assert_eq!(lookup(&[2, 3], 4), Vec::<TokenId>::new());
        assert_eq!(lookup(&[], 4), Vec::<TokenId>::new());
        // A run of one token continues itself.
        assert_eq!(lookup(&[4, 4, 4, 4], 3), [4]);
    }

    #[test]
    fn pace_grows_with_success_and_pauses_after_failures() {
        let mut p = Pace::new(7);
        assert_eq!(p.take(), 1);
        p.kept();
        assert_eq!(p.take(), 3);
        p.kept();
        assert_eq!(p.take(), 7);
        p.kept();
        assert_eq!(p.take(), 7);
        // Partly right: start small again, without a pause.
        p.failed(2);
        assert_eq!(p.take(), 1);
        // Entirely wrong, twice: pauses of one and two steps.
        p.failed(0);
        assert_eq!([p.take(), p.take()], [0, 1]);
        p.failed(0);
        assert_eq!([p.take(), p.take(), p.take()], [0, 0, 1]);
        p.kept();
        p.failed(0);
        assert_eq!([p.take(), p.take()], [0, 1]);

        let mut off = Pace::new(0);
        assert_eq!(off.take(), 0);
        off.kept();
        assert_eq!(off.take(), 0);
    }
}

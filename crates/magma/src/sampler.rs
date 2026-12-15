//! Token sampling from logits.

use crate::tokenizer::TokenId;

#[derive(Debug, Clone)]
pub struct SamplerParams {
    /// `0` (or less) selects the most likely token deterministically.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; `0` disables.
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability mass reaches `top_p`; `1.0` disables.
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one; `0.0` disables.
    pub min_p: f32,
    /// Divide (or multiply, for negative logits) the logits of recent tokens; `1.0` disables.
    pub repeat_penalty: f32,
    /// How many recent tokens the penalty looks at.
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

impl SamplerParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }
}

pub struct Sampler {
    params: SamplerParams,
    rng: SplitMix64,
    candidates: Vec<(TokenId, f32)>,
    /// The logits with the repetition penalty applied, when there is one.
    penalized: Vec<f32>,
}

/// Orders candidates from the most likely on. Ties break towards the lower token id so
/// results do not depend on sort internals.
fn by_logit(a: &(TokenId, f32), b: &(TokenId, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

impl Sampler {
    pub fn new(params: SamplerParams) -> Self {
        let rng = SplitMix64(params.seed);
        Self {
            params,
            rng,
            candidates: Vec::new(),
            penalized: Vec::new(),
        }
    }

    /// Pick the next token. `history` is the sequence so far (for the repetition penalty).
    ///
    /// Non-finite logits are never selected; if every logit is non-finite, token 0 is returned.
    pub fn sample(&mut self, logits: &[f32], history: &[TokenId]) -> TokenId {
        let p = &self.params;
        let c = &mut self.candidates;

        // The penalty changes a few logits; everything else reads them where they are.
        let logits = if p.repeat_penalty != 1.0 && p.repeat_penalty > 0.0 && p.repeat_last_n > 0 {
            let recent = &history[history.len().saturating_sub(p.repeat_last_n)..];
            self.penalized.clear();
            self.penalized.extend_from_slice(logits);
            for (i, &id) in recent.iter().enumerate() {
                // Once for a token, however often it occurs.
                if recent[..i].contains(&id) {
                    continue;
                }
                if let Some(logit) = self.penalized.get_mut(id as usize) {
                    *logit = if *logit > 0.0 { *logit / p.repeat_penalty } else { *logit * p.repeat_penalty };
                }
            }
            &self.penalized[..]
        } else {
            logits
        };
        // Most tokens are less likely than the best seen so far, which is all that needs to
        // be found out about them: one comparison each.
        if p.temperature <= 0.0 {
            let mut best = (0, f32::NEG_INFINITY);
            for (i, &l) in logits.iter().enumerate() {
                let token = (i as TokenId, l);
                if l >= best.1 && l.is_finite() && by_logit(&token, &best).is_lt() {
                    best = token;
                }
            }
            return best.0;
        }

        // Likewise for the `top_k` most likely tokens: the candidates are those no less
        // likely than the least of the `top_k` best seen so far, and are cut down to these
        // whenever a few have come together.
        c.clear();
        if p.top_k > 0 {
            let room = (4 * p.top_k).max(256);
            let mut least = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                if l >= least && l.is_finite() {
                    c.push((i as TokenId, l));
                    if c.len() == room {
                        c.select_nth_unstable_by(p.top_k - 1, by_logit);
                        c.truncate(p.top_k);
                        least = c[p.top_k - 1].1;
                    }
                }
            }
        } else {
            c.extend(logits.iter().enumerate().filter(|(_, l)| l.is_finite()).map(|(i, &l)| (i as TokenId, l)));
        }
        if c.is_empty() {
            return 0;
        }

        if p.top_k > 0 && p.top_k < c.len() {
            c.select_nth_unstable_by(p.top_k - 1, by_logit);
            c.truncate(p.top_k);
        }
        c.sort_unstable_by(by_logit);

        // Probabilities at temperature 1 drive the top-p / min-p cut-offs.
        let max = c[0].1;
        let mut probs: Vec<f32> = c.iter().map(|&(_, l)| (l - max).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);

        let mut keep = c.len();
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &pr) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        if p.min_p > 0.0 {
            let floor = probs[0] * p.min_p;
            keep = keep.min(probs.iter().take_while(|&&pr| pr >= floor).count());
        }
        let keep = keep.max(1);
        c.truncate(keep);

        // Final distribution with temperature.
        let mut weights: Vec<f32> = c.iter().map(|&(_, l)| ((l - max) / p.temperature).exp()).collect();
        let total: f32 = weights.iter().sum();
        let mut r = self.rng.next_f32() * total;
        for (w, &(id, _)) in weights.iter_mut().zip(c.iter()) {
            if r < *w {
                return id;
            }
            r -= *w;
        }
        c[c.len() - 1].0
    }
}

/// Small, fast, seedable generator; statistical quality is ample for sampling tokens.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax_and_skips_nan() {
        let mut s = Sampler::new(SamplerParams::greedy());
        assert_eq!(s.sample(&[0.1, f32::NAN, 3.0, 2.0], &[]), 2);
        assert_eq!(s.sample(&[1.0, 1.0], &[]), 0);
        assert_eq!(s.sample(&[f32::NAN], &[]), 0);
    }

    #[test]
    fn repeat_penalty_changes_the_winner() {
        let mut s = Sampler::new(SamplerParams {
            repeat_penalty: 2.0,
            ..SamplerParams::greedy()
        });
        assert_eq!(s.sample(&[3.0, 2.0], &[0]), 1);
        assert_eq!(s.sample(&[3.0, 2.0], &[]), 0);
    }

    #[test]
    fn top_k_one_is_deterministic_and_seed_reproduces() {
        let logits: Vec<f32> = (0..100).map(|i| (i % 7) as f32 * 0.3).collect();
        let mut s = Sampler::new(SamplerParams {
            top_k: 1,
            temperature: 5.0,
            ..SamplerParams::default()
        });
        assert_eq!(s.sample(&logits, &[]), 6);

        let run = |seed| {
            let mut s = Sampler::new(SamplerParams {
                seed,
                temperature: 1.5,
                min_p: 0.0,
                ..SamplerParams::default()
            });
            (0..32).map(|_| s.sample(&logits, &[])).collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn top_p_restricts_to_the_head() {
        // Token 0 holds ~88% of the mass; top_p = 0.5 must always return it.
        let mut s = Sampler::new(SamplerParams {
            top_p: 0.5,
            top_k: 0,
            min_p: 0.0,
            temperature: 1.0,
            ..SamplerParams::default()
        });
        for _ in 0..200 {
            assert_eq!(s.sample(&[4.0, 2.0, 0.0], &[]), 0);
        }
    }

    /// The sampler as it is defined: every token is a candidate.
    fn reference(p: &SamplerParams, rng: &mut SplitMix64, logits: &[f32], history: &[TokenId]) -> TokenId {
        let mut c: Vec<(TokenId, f32)> =
            logits.iter().enumerate().filter(|(_, l)| l.is_finite()).map(|(i, &l)| (i as TokenId, l)).collect();
        if c.is_empty() {
            return 0;
        }
        if p.repeat_penalty != 1.0 && p.repeat_penalty > 0.0 && p.repeat_last_n > 0 {
            let recent = &history[history.len().saturating_sub(p.repeat_last_n)..];
            for (_, logit) in c.iter_mut().filter(|(id, _)| recent.contains(id)) {
                *logit = if *logit > 0.0 { *logit / p.repeat_penalty } else { *logit * p.repeat_penalty };
            }
        }
        if p.temperature <= 0.0 {
            return c.iter().copied().min_by(by_logit).unwrap().0;
        }
        c.sort_unstable_by(by_logit);
        if p.top_k > 0 {
            c.truncate(p.top_k);
        }
        let max = c[0].1;
        let mut probs: Vec<f32> = c.iter().map(|&(_, l)| (l - max).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        let mut keep = c.len();
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &pr) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        if p.min_p > 0.0 {
            let floor = probs[0] * p.min_p;
            keep = keep.min(probs.iter().take_while(|&&pr| pr >= floor).count());
        }
        c.truncate(keep.max(1));
        let weights: Vec<f32> = c.iter().map(|&(_, l)| ((l - max) / p.temperature).exp()).collect();
        let mut r = rng.next_f32() * weights.iter().sum::<f32>();
        for (w, &(id, _)) in weights.iter().zip(c.iter()) {
            if r < *w {
                return id;
            }
            r -= *w;
        }
        c[c.len() - 1].0
    }

    #[test]
    fn candidates_near_the_top_give_the_same_tokens_as_all_of_them() {
        let mut noise = SplitMix64(1);
        // Flat, ordinary and peaked logits, with ties, both zeros and values that are no numbers.
        for (case, spread) in [0.5f32, 4.0, 30.0, 400.0].into_iter().enumerate() {
            let mut logits: Vec<f32> = (0..5000).map(|_| (noise.next_f32() - 0.5) * spread).collect();
            logits[7] = f32::NAN;
            logits[8] = f32::INFINITY;
            logits[9] = f32::NEG_INFINITY;
            (logits[10], logits[11]) = (0.0, -0.0);
            (logits[20], logits[4000]) = (spread, spread);
            let history: Vec<TokenId> = vec![20, 3, 20, 4000, 99999, 5];
            for (top_k, top_p, min_p, temperature, repeat_penalty) in [
                (40, 0.95, 0.05, 0.8, 1.0),
                (40, 1.0, 0.0, 1.5, 1.3),
                (0, 0.9, 0.0, 1.0, 1.0),
                (0, 1.0, 0.0, 1.0, 1.1),
                (3, 1.0, 0.0, 2.0, 1.0),
                (10_000, 0.99, 0.001, 1.0, 1.0),
                (40, 0.95, 0.05, 0.0, 1.2),
            ] {
                let params = SamplerParams {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    repeat_penalty,
                    repeat_last_n: 5,
                    seed: case as u64,
                };
                let mut fast = Sampler::new(params.clone());
                let mut rng = SplitMix64(params.seed);
                for _ in 0..200 {
                    let expected = reference(&params, &mut rng, &logits, &history);
                    assert_eq!(fast.sample(&logits, &history), expected, "spread {spread}, {params:?}");
                }
            }
        }
        assert_eq!(Sampler::new(SamplerParams::default()).sample(&[f32::NAN, f32::INFINITY], &[]), 0);
    }
}

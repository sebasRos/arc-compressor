// ============================================================================
// ART: Adaptive Resonance Table
// ============================================================================
// The ART is the heart of ARC. It maintains per-symbol weights that blend
// local recency and global frequency via a Hebbian decay function.
//
// For each symbol s, the resonance weight is:
//   W(s) = alpha * LocalFreq(s) + (1-alpha) * GlobalFreq(s)
//
// LocalFreq is tracked in a sliding window with exponential decay.
// GlobalFreq accumulates over the entire stream.
//
// This gives a probability model that adapts faster than pure global models
// (like static Huffman) but is more stable than purely local models.
// The "resonance" metaphor: a symbol "resonates" when it appears both
// recently and frequently — analogous to Hebbian synaptic potentiation.
// ============================================================================

use crate::ArcConfig;

pub const SYMBOL_COUNT: usize = 512; // 256 raw + 256 BPE

/// Fixed-point scale for probability tables (2^15)
pub const PROB_SCALE: u32 = 1 << 15;

#[derive(Clone)]
pub struct Art {
    /// Global frequency counts (never reset)
    global_freq: [u64; SYMBOL_COUNT],
    /// Local frequency (exponentially decayed)
    local_freq: [f64; SYMBOL_COUNT],
    /// Blended probability table (fixed-point, sums to PROB_SCALE)
    pub prob: [u32; SYMBOL_COUNT],
    /// Cumulative probability for range coding (size = SYMBOL_COUNT+1)
    pub cumul: [u32; SYMBOL_COUNT + 1],
    /// Resonance alpha (blend factor)
    alpha: f64,
    /// Total symbols seen (for normalization)
    total: u64,
    /// Decay applied per symbol update
    decay: f64,
    /// Active symbol count (256 raw + learned BPE)
    pub active_symbols: usize,
}

impl Art {
    pub fn new(config: &ArcConfig) -> Self {
        let mut art = Art {
            global_freq: [1; SYMBOL_COUNT], // Laplace smoothing start
            local_freq: [1.0; SYMBOL_COUNT],
            prob: [0; SYMBOL_COUNT],
            cumul: [0; SYMBOL_COUNT + 1],
            alpha: config.resonance_alpha,
            total: SYMBOL_COUNT as u64,
            decay: 1.0 - config.resonance_alpha,
            active_symbols: 256,
        };
        art.recompute_probs();
        art
    }

    /// Update ART after observing symbol `sym`
    #[inline]
    pub fn update(&mut self, sym: usize) {
        debug_assert!(sym < self.active_symbols);

        // Global: simple count
        self.global_freq[sym] += 1;
        self.total += 1;

        // Local: Hebbian decay — all symbols decay, the seen one potentiates
        // This is O(active_symbols) but active_symbols <= 512 so it's fast
        for i in 0..self.active_symbols {
            self.local_freq[i] *= self.decay;
        }
        self.local_freq[sym] += 1.0;

        // Recompute every 64 updates for efficiency
        if self.total % 64 == 0 {
            self.recompute_probs();
        }
    }

    /// Recompute blended probability table and cumulative distribution.
    ///
    /// Uses a 64-bit integer scaling to avoid floating-point non-determinism.
    /// The blend formula in integer arithmetic:
    ///   W(s) = alpha_num * local_s * global_total
    ///        + (ALPHA_DENOM - alpha_num) * global_s * local_total
    /// where alpha_num/ALPHA_DENOM approximates the resonance_alpha.
    pub fn recompute_probs(&mut self) {
        let n = self.active_symbols;
        let alpha_num: u64 = (self.alpha * 65536.0).round() as u64; // 16-bit fixed-point
        let alpha_den: u64 = 65536;
        let beta_num: u64 = alpha_den - alpha_num;

        // Compute global total and local total for normalisation
        let gtotal: u64 = self.total;
        // local_freq values are f64 — convert to scaled integers for blending
        // Use 24-bit scaling for local_freq to maintain precision
        let lscale: f64 = (1u64 << 24) as f64;
        let local_ints: Vec<u64> = (0..n)
            .map(|i| (self.local_freq[i] * lscale).round() as u64)
            .collect();
        let ltotal: u64 = local_ints.iter().sum::<u64>().max(1);

        // Blend: W(s) = alpha * (local[s]/ltotal) + beta * (global[s]/gtotal)
        // Use u128 to avoid overflow; weights are proportional only (not absolute).
        let mut weights: Vec<u128> = (0..n)
            .map(|i| {
                let w_local = (alpha_num as u128) * (local_ints[i] as u128) * (gtotal as u128);
                let w_global =
                    (beta_num as u128) * (self.global_freq[i] as u128) * (ltotal as u128);
                w_local + w_global + 1 // +1 ensures no zero weights
            })
            .collect();
        let wtotal: u128 = weights.iter().sum::<u128>().max(1);

        // Scale to PROB_SCALE using integer floor then LRM
        let ps = PROB_SCALE as u128;
        let mut floors: Vec<u32> = weights
            .iter()
            .map(|&w| ((w * ps / wtotal) as u32).max(1))
            .collect();
        let floor_total: u32 = floors.iter().sum();

        // LRM: distribute remainder
        if floor_total < PROB_SCALE {
            let extra = PROB_SCALE - floor_total;
            let mut remainders: Vec<(u128, usize)> = weights
                .iter()
                .enumerate()
                .map(|(i, &w)| (w * ps % wtotal, i))
                .collect();
            remainders.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for k in 0..extra as usize {
                floors[remainders[k % n].1] += 1;
            }
        } else if floor_total > PROB_SCALE {
            let deficit = floor_total - PROB_SCALE;
            let mut remainders: Vec<(u128, usize)> = weights
                .iter()
                .enumerate()
                .map(|(i, &w)| (w * ps % wtotal, i))
                .collect();
            remainders.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            let mut removed = 0u32;
            let mut k = 0;
            while removed < deficit {
                let idx = remainders[k % n].1;
                if floors[idx] > 1 {
                    floors[idx] -= 1;
                    removed += 1;
                }
                k += 1;
                if k > n * 8 {
                    break;
                }
            }
        }

        for i in 0..n {
            self.prob[i] = floors[i];
        }

        // Build cumulative — hard assert guarantees correctness
        self.cumul[0] = 0;
        for i in 0..n {
            self.cumul[i + 1] = self.cumul[i] + self.prob[i];
        }
        assert_eq!(
            self.cumul[n], PROB_SCALE,
            "ART: prob sum {} != PROB_SCALE {}",
            self.cumul[n], PROB_SCALE
        );
    }

    /// Add a new BPE symbol (extends vocabulary beyond 256)
    pub fn add_bpe_symbol(&mut self) -> usize {
        let idx = self.active_symbols;
        if idx < SYMBOL_COUNT {
            self.global_freq[idx] = 1;
            self.local_freq[idx] = 1.0;
            self.active_symbols += 1;
            self.total += 1;
            self.recompute_probs();
            idx
        } else {
            panic!("ART symbol table full");
        }
    }

    /// Get the resonance rank of a symbol (0 = highest resonance)
    pub fn resonance_rank(&self, sym: usize) -> usize {
        let mut ranks: Vec<(usize, u32)> = (0..self.active_symbols)
            .map(|i| (i, self.prob[i]))
            .collect();
        ranks.sort_by(|a, b| b.1.cmp(&a.1));
        ranks
            .iter()
            .position(|(s, _)| *s == sym)
            .unwrap_or(self.active_symbols)
    }

    /// Estimated bits to encode symbol (Shannon entropy)
    pub fn bits_for(&self, sym: usize) -> f64 {
        let p = self.prob[sym] as f64 / PROB_SCALE as f64;
        -p.log2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArcConfig;

    #[test]
    fn test_probs_sum_to_scale() {
        let config = ArcConfig::default();
        let art = Art::new(&config);
        let sum: u32 = art.prob[..art.active_symbols].iter().sum();
        assert_eq!(sum, PROB_SCALE, "Probabilities must sum to PROB_SCALE");
    }

    #[test]
    fn test_resonance_updates() {
        let config = ArcConfig::default();
        let mut art = Art::new(&config);
        let initial_prob_a = art.prob[b'A' as usize];

        // Observe 'A' many times — it should gain probability
        for _ in 0..200 {
            art.update(b'A' as usize);
        }
        art.recompute_probs();
        let final_prob_a = art.prob[b'A' as usize];
        assert!(
            final_prob_a > initial_prob_a,
            "Frequent symbol must gain probability"
        );
    }

    #[test]
    fn test_cumulative_monotonic() {
        let config = ArcConfig::default();
        let art = Art::new(&config);
        for i in 1..=art.active_symbols {
            assert!(art.cumul[i] >= art.cumul[i - 1]);
        }
    }
}

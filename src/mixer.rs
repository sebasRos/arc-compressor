// ============================================================================
// Mixer: XOR-Tap Context Mixer
// ============================================================================
// Maintains 4 context windows of different sizes (1, 2, 4, 8 bytes).
// Each window is hashed into an index into a secondary frequency table.
// The four per-window probability estimates are blended using weights
// learned online (gradient descent on log-loss).
//
// The XOR-Tap design: context hash = XOR of all bytes in the window,
// rotated by position. This is O(1) to update (shift out old byte, XOR in new)
// and provides good mixing without requiring a full hash recompute.
//
// This gives ARC sensitivity to multi-scale patterns — single-byte patterns,
// bigrams, 4-grams, and 8-grams — all contributing to the final probability.
// ============================================================================

use crate::art::{Art, PROB_SCALE};

const TAP_SIZES: [usize; 4] = [1, 2, 4, 8];
const TABLE_SIZE: usize = 1 << 14; // 16K entries per tap

#[derive(Clone)]
pub struct ContextTap {
    /// Context hash (updated incrementally)
    hash: u32,
    /// Frequency table indexed by context hash
    freq: Box<[u32; TABLE_SIZE]>,
    window_size: usize,
    /// Circular buffer for the context bytes
    history: Vec<u16>,
    hist_pos: usize,
}

impl ContextTap {
    fn new(window_size: usize) -> Self {
        ContextTap {
            hash: 0,
            freq: Box::new([1u32; TABLE_SIZE]),
            window_size,
            history: vec![0u16; window_size],
            hist_pos: 0,
        }
    }

    /// Update with a new observed symbol
    fn update(&mut self, sym: u16) {
        // Remove oldest byte from hash
        let oldest = self.history[self.hist_pos];
        let rot = (self.hist_pos % 32) as u32;
        self.hash ^= oldest.rotate_left(rot) as u32;

        // Add new byte to history
        self.history[self.hist_pos] = sym;
        self.hist_pos = (self.hist_pos + 1) % self.window_size;

        // Add new byte to hash
        let new_rot = ((self.hist_pos + self.window_size - 1) % 32) as u32;
        self.hash ^= sym.rotate_left(new_rot) as u32;

        // Update frequency for (hash, sym) pair
        let table_idx = (self.hash as usize ^ sym as usize) & (TABLE_SIZE - 1);
        self.freq[table_idx] = self.freq[table_idx].saturating_add(1);
    }

    /// Get estimated probability for `sym` in current context
    fn prob(&self, sym: u16, active: usize) -> u32 {
        let table_idx = (self.hash as usize ^ sym as usize) & (TABLE_SIZE - 1);
        let raw = self.freq[table_idx];
        // Normalize against sum for this hash context
        let ctx_sum: u32 = (0..active)
            .map(|s| {
                let idx = (self.hash as usize ^ s) & (TABLE_SIZE - 1);
                self.freq[idx]
            })
            .sum::<u32>()
            .max(1);
        ((raw as u64 * PROB_SCALE as u64) / ctx_sum as u64) as u32
    }
}

pub struct Mixer {
    taps: Vec<ContextTap>,
    /// Learned blending weights for each tap (online gradient descent)
    weights: Vec<f64>,
    num_taps: usize,
}

impl Mixer {
    pub fn new(num_taps: usize) -> Self {
        let n = num_taps.min(TAP_SIZES.len());
        let taps: Vec<ContextTap> = TAP_SIZES[..n]
            .iter()
            .map(|&sz| ContextTap::new(sz))
            .collect();
        let weights = vec![1.0 / n as f64; n];
        Mixer {
            taps,
            weights,
            num_taps: n,
        }
    }

    /// Compute blended probability for `sym` given current context
    pub fn blended_prob(&self, sym: u16, art: &Art) -> u32 {
        // ART probability (base model)
        let art_p = art.prob[sym as usize] as f64 / PROB_SCALE as f64;

        // Tap probabilities
        let tap_probs: Vec<f64> = self
            .taps
            .iter()
            .map(|t| t.prob(sym, art.active_symbols) as f64 / PROB_SCALE as f64)
            .collect();

        // Weighted blend: w[0]*art + w[1..]*taps, normalized
        let art_weight = self.weights[0];
        let mut blended = art_weight * art_p;
        for (i, tp) in tap_probs.iter().enumerate() {
            if i + 1 < self.weights.len() {
                blended += self.weights[i + 1] * tp;
            }
        }

        ((blended * PROB_SCALE as f64) as u32)
            .max(1)
            .min(PROB_SCALE - 1)
    }

    /// Update taps and learn weights after observing `sym`
    pub fn update(&mut self, sym: u16, art: &Art) {
        // Gradient descent: increase weight for taps that predicted sym well
        let art_p = art.prob[sym as usize] as f64 / PROB_SCALE as f64;
        let tap_probs: Vec<f64> = self
            .taps
            .iter()
            .map(|t| t.prob(sym, art.active_symbols) as f64 / PROB_SCALE as f64)
            .collect();

        let lr = 0.01; // Learning rate
        let mut new_weights = vec![0.0f64; self.num_taps];
        new_weights[0] = self.weights[0] + lr * (art_p - 0.5);
        for i in 0..tap_probs.len() {
            if i + 1 < self.num_taps {
                new_weights[i + 1] = self.weights[i + 1] + lr * (tap_probs[i] - 0.5);
            }
        }

        // Project weights to simplex (must be positive and sum to 1)
        let sum: f64 = new_weights.iter().map(|w| w.max(0.01)).sum();
        for i in 0..self.num_taps {
            self.weights[i] = new_weights[i].max(0.01) / sum;
        }

        // Update all taps
        for tap in &mut self.taps {
            tap.update(sym);
        }
    }
}

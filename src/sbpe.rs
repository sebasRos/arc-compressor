// ============================================================================
// SBPE: Spectral Byte-Pair Encoding
// ============================================================================
// Standard BPE (used in GPT tokenizers) merges the globally most frequent
// pair. SBPE instead evaluates each candidate merge by measuring the change
// in Shannon entropy within a sliding window — merging only when it locally
// reduces information content.
//
// Why "Spectral"? Because we treat the frequency histogram of each window
// as a "spectrum" and measure its compactness (low entropy = compact spectrum).
// A merge is accepted if it makes the local spectrum more compact.
//
// This avoids a known BPE failure: aggressively merging pairs that are
// frequent globally but appear in varied contexts where the merge hurts
// the model's ability to predict subsequent bytes.
// ============================================================================

use std::collections::HashMap;

/// A pair of symbol IDs
pub type Pair = (u16, u16);

/// Result of the SBPE preprocessing stage
#[derive(Clone)]
pub struct SbpeResult {
    /// Encoded token sequence (values >= 256 are BPE tokens)
    pub tokens: Vec<u16>,
    /// Vocabulary: pair -> merged token ID
    pub vocab: HashMap<Pair, u16>,
    /// Reverse vocabulary: token ID -> (left, right)
    pub vocab_rev: Vec<Option<Pair>>,
}

/// Compute Shannon entropy of a histogram (normalized)
fn window_entropy(hist: &[u32]) -> f64 {
    let total: u32 = hist.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    hist.iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / tf;
            -p * p.log2()
        })
        .sum()
}

/// Estimate entropy change if we merge `pair` within the window slice.
/// Returns (delta_entropy, merge_count).
/// Negative delta = entropy decreases = merge is beneficial.
fn entropy_delta(window: &[u16], pair: Pair, new_sym: u16, vocab_size: usize) -> (f64, usize) {
    // Build histogram before merge
    let mut hist_before = vec![0u32; vocab_size + 1];
    for &t in window {
        hist_before[t as usize] += 1;
    }
    let ent_before = window_entropy(&hist_before);

    // Simulate merge
    let mut hist_after = hist_before.clone();
    let mut count = 0usize;
    let mut i = 0;
    while i + 1 < window.len() {
        if window[i] == pair.0 && window[i + 1] == pair.1 {
            // Remove the two, add new_sym
            hist_after[pair.0 as usize] = hist_after[pair.0 as usize].saturating_sub(1);
            hist_after[pair.1 as usize] = hist_after[pair.1 as usize].saturating_sub(1);
            if new_sym as usize >= hist_after.len() {
                hist_after.resize(new_sym as usize + 1, 0);
            }
            hist_after[new_sym as usize] += 1;
            count += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    let ent_after = window_entropy(&hist_after);
    (ent_after - ent_before, count)
}

pub struct SbpeEncoder {
    window_size: usize,
    max_vocab: usize,
}

impl SbpeEncoder {
    pub fn new(window_size: usize, max_vocab: usize) -> Self {
        SbpeEncoder {
            window_size,
            max_vocab,
        }
    }

    pub fn encode(&self, data: &[u8]) -> SbpeResult {
        // Start with raw bytes as u16 tokens
        let mut tokens: Vec<u16> = data.iter().map(|&b| b as u16).collect();
        let mut vocab: HashMap<Pair, u16> = HashMap::new();
        let mut vocab_rev: Vec<Option<Pair>> = vec![None; 256]; // 256 raw bytes have no pair
        let mut next_sym: u16 = 256;

        let iterations = self.max_vocab.min(256);

        for _iter in 0..iterations {
            if tokens.len() < 2 {
                break;
            }
            let vocab_size = next_sym as usize;

            // Count pair frequencies globally
            let mut pair_freq: HashMap<Pair, u32> = HashMap::new();
            for w in tokens.windows(2) {
                let p = (w[0], w[1]);
                *pair_freq.entry(p).or_insert(0) += 1;
            }

            // Find the best merge using SBPE criterion
            // For efficiency, we evaluate top-K candidates by frequency
            let mut candidates: Vec<(Pair, u32)> = pair_freq.into_iter().collect();
            // Sort by frequency descending, then by pair value for determinism
            candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top_k = candidates.len().min(32);
            let mut best_pair: Option<Pair> = None;
            let mut best_delta = 0.0f64; // We want the most negative delta

            for (pair, _freq) in &candidates[..top_k] {
                // Evaluate across windows
                let mut total_delta = 0.0;
                let mut window_count = 0;

                let step = self.window_size;
                let mut start = 0;
                while start < tokens.len() {
                    let end = (start + self.window_size).min(tokens.len());
                    let window = &tokens[start..end];
                    let (delta, _count) = entropy_delta(window, *pair, next_sym, vocab_size);
                    total_delta += delta;
                    window_count += 1;
                    start += step;
                }

                if window_count > 0 {
                    let avg_delta = total_delta / window_count as f64;
                    if avg_delta < best_delta {
                        best_delta = avg_delta;
                        best_pair = Some(*pair);
                    }
                }
            }

            // If no beneficial merge found, stop
            let pair = match best_pair {
                Some(p) => p,
                None => break,
            };

            // Apply the merge globally
            vocab.insert(pair, next_sym);
            vocab_rev.push(Some(pair));

            let mut new_tokens = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == pair.0 && tokens[i + 1] == pair.1 {
                    new_tokens.push(next_sym);
                    i += 2;
                } else {
                    new_tokens.push(tokens[i]);
                    i += 1;
                }
            }
            tokens = new_tokens;
            next_sym += 1;
        }

        SbpeResult {
            tokens,
            vocab,
            vocab_rev,
        }
    }
}

/// Decode SBPE tokens back to raw bytes
pub fn decode(result: &SbpeResult) -> Vec<u8> {
    let mut output = Vec::new();
    for &tok in &result.tokens {
        expand_token(tok, &result.vocab_rev, &mut output);
    }
    output
}

pub fn expand_token(tok: u16, vocab_rev: &[Option<Pair>], out: &mut Vec<u8>) {
    if tok < 256 {
        out.push(tok as u8);
    } else {
        let idx = tok as usize;
        if idx < vocab_rev.len() {
            if let Some((a, b)) = vocab_rev[idx] {
                expand_token(a, vocab_rev, out);
                expand_token(b, vocab_rev, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sbpe_roundtrip() {
        let data = b"abababababcdcdcdcdababababcdcdcdcd";
        let enc = SbpeEncoder::new(128, 16);
        let result = enc.encode(data);
        let decoded = decode(&result);
        assert_eq!(decoded, data, "SBPE roundtrip must be lossless");
    }

    #[test]
    fn test_sbpe_compresses_repetitive() {
        let data: Vec<u8> = b"ab".iter().cycle().take(512).cloned().collect();
        let enc = SbpeEncoder::new(128, 32);
        let result = enc.encode(&data);
        assert!(
            result.tokens.len() < data.len(),
            "SBPE must reduce token count for repetitive input"
        );
    }

    #[test]
    fn test_entropy_delta_monotonic() {
        // If a pair dominates a window, merging should decrease entropy
        let window: Vec<u16> = (0..100).map(|i| if i % 2 == 0 { 1 } else { 2 }).collect();
        let (delta, count) = entropy_delta(&window, (1, 2), 256, 257);
        assert!(
            delta < 0.0,
            "Dominant pair merge must decrease entropy, got {}",
            delta
        );
        assert_eq!(count, 50);
    }
}

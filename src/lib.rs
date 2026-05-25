// ============================================================================
// ARC: Adaptive Resonance Compression
// ============================================================================
//
// CORE INNOVATIONS:
//
// 1. Adaptive Resonance Table (ART)
//    A dual-weight frequency table blending local + global context using
//    a Hebbian-inspired decay: symbols seen recently AND frequently receive
//    exponentially boosted probability — not just one or the other.
//
// 2. Spectral Byte-Pair Encoding (SBPE)
//    Windowed BPE that merges pairs only when doing so reduces the Shannon
//    entropy of the local window — avoiding over-merging on random data.
//
// 3. Asymmetric Bitstream Folding (ABF)
//    A novel ANS variant that folds the coding range asymmetrically based
//    on each symbol's resonance rank, emitting fewer bits for hot symbols.
//
// 4. Context Mixing via XOR Taps
//    Four context taps (1,2,4,8-byte windows) whose ART predictions are
//    XOR-mixed into a blended model — lightweight but effective for
//    structured binary data like tensors.
//
// ============================================================================
#![allow(dead_code)]

pub mod abf;
pub mod art;
pub mod codec;
pub mod mixer;
pub mod sbpe;

pub use codec::{compress, decompress};

#[derive(Clone, Debug)]
pub struct ArcConfig {
    /// Resonance decay factor (0.0=pure global, 1.0=pure local)
    pub resonance_alpha: f64,
    /// SBPE window size for local entropy estimation
    pub sbpe_window: usize,
    /// Max additional BPE vocabulary above 256
    pub sbpe_vocab: usize,
    /// Number of context taps for mixer
    pub mixer_taps: usize,
    /// ABF renorm bits
    pub abf_bits: u32,
}

impl Default for ArcConfig {
    fn default() -> Self {
        ArcConfig {
            resonance_alpha: 0.12,
            sbpe_window: 512,
            sbpe_vocab: 256,
            abf_bits: 23,
            mixer_taps: 4,
        }
    }
}

impl ArcConfig {
    /// Tuned for AI model weights / tensor data
    pub fn tensor_preset() -> Self {
        ArcConfig {
            resonance_alpha: 0.06,
            sbpe_window: 1024,
            sbpe_vocab: 512,
            abf_bits: 24,
            mixer_taps: 4,
        }
    }
    /// Tuned for text / tokenized sequences
    pub fn text_preset() -> Self {
        ArcConfig {
            resonance_alpha: 0.18,
            sbpe_window: 256,
            sbpe_vocab: 256,
            abf_bits: 22,
            mixer_taps: 3,
        }
    }
    /// Maximum speed (lower ratio)
    pub fn fast_preset() -> Self {
        ArcConfig {
            resonance_alpha: 0.10,
            sbpe_window: 128,
            sbpe_vocab: 64,
            abf_bits: 20,
            mixer_taps: 2,
        }
    }
}

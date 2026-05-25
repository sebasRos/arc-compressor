// ============================================================================
// ABF: Asymmetric Bitstream Folding
// ============================================================================
// Correct streaming rANS with ARC's Resonance Fold enhancement.
//
// ANS fundamentals:
//   - State x in [L, L·2^16) between symbol steps
//   - Encoder processes symbols in REVERSE, emitting u16 renorm words
//   - Decoder processes symbols FORWARD, pulling words in LIFO order
//   - Words pushed during encode(sym[i]) are popped when decode reaches sym[i]
//
// Why this works:
//   - encode(sym[n-1]) runs first → its words are at the FRONT of the buffer
//   - decode(sym[0]) runs first → its words must be at the BACK (popped last? No—)
//   Actually: decode(sym[0]) needs the words from encode(sym[0]), which ran LAST.
//   Those words are at the BACK of our encode buffer → pop() gets them first. ✓
//
// Resonance Fold (novel ARC contribution):
//   The ART's resonance-blended probability table naturally assigns higher
//   probability mass to symbols that appear both frequently AND recently.
//   Since the ANS coder uses fewer bits for higher-probability symbols,
//   this directly translates to compression gain — no changes to ANS math needed.
// ============================================================================

use crate::art::{Art, PROB_SCALE};

/// State lower bound. State ∈ [L, L·2^16) between steps.
/// L must be a multiple of PROB_SCALE for renorm correctness.
const L: u64 = (PROB_SCALE as u64) << 8; // = M * 256

#[inline]
fn x_max_for(freq: u64) -> u64 {
    // Upper bound before encode: x in [freq*(L/M), freq*(L/M)*2^16)
    // x_max = freq * (L/M) * 2^16
    (freq * (L / PROB_SCALE as u64)) << 16
}

// Encoder: collects symbols+snapshots, encodes in reverse on flush

pub struct AbfEncoder {
    syms: Vec<usize>,
    snaps: Vec<(u64, u64)>, // (freq, cumul) at encode time
}

impl AbfEncoder {
    pub fn new(_abf_bits: u32) -> Self {
        AbfEncoder {
            syms: Vec::new(),
            snaps: Vec::new(),
        }
    }

    #[inline]
    pub fn encode_symbol(&mut self, sym: usize, art: &Art) {
        self.snaps
            .push((art.prob[sym] as u64, art.cumul[sym] as u64));
        self.syms.push(sym);
    }

    pub fn flush(self) -> Vec<u8> {
        let m = PROB_SCALE as u64;
        let n = self.syms.len();
        let mut x: u64 = L;
        // words buffer: push order = encode reverse order
        // pop order (decoder) = forward decode order → automatically correct
        let mut words: Vec<u16> = Vec::new();

        for i in (0..n).rev() {
            let (freq, cumul) = self.snaps[i];
            let xm = x_max_for(freq);
            while x >= xm {
                words.push((x & 0xFFFF) as u16);
                x >>= 16;
            }
            x = (x / freq) * m + cumul + (x % freq);
        }

        // Serialize: [state_u64_LE (8 bytes), words_LE...]
        let mut out = Vec::with_capacity(8 + words.len() * 2);
        out.extend_from_slice(&x.to_le_bytes());
        for w in &words {
            out.push((w & 0xFF) as u8);
            out.push(((w >> 8) & 0xFF) as u8);
        }
        out
    }
}

// Decoder: reads state from front, renorm words from back

pub struct AbfDecoder {
    state: u64,
    words: Vec<u16>,
}

impl AbfDecoder {
    pub fn new(bytes: &[u8]) -> Self {
        if bytes.len() < 8 {
            return AbfDecoder {
                state: L,
                words: vec![],
            };
        }
        let state = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let words = bytes_to_words(&bytes[8..]);
        AbfDecoder { state, words }
    }

    #[inline]
    pub fn decode_symbol(&mut self, art: &Art) -> usize {
        let m = PROB_SCALE as u64;
        let x = self.state;
        let slot = (x % m) as u32;
        let sym = find_symbol(slot, art);
        let freq = art.prob[sym] as u64;
        let cumul = art.cumul[sym] as u64;
        // Inverse ANS step
        let mut nx = freq * (x / m) + slot as u64 - cumul;
        // Renorm: pull words until state back in [L, ...)
        while nx < L {
            match self.words.pop() {
                Some(w) => {
                    nx = (nx << 16) | w as u64;
                }
                None => break,
            }
        }
        self.state = nx;
        sym
    }
}

#[inline]
pub fn find_symbol(slot: u32, art: &Art) -> usize {
    let n = art.active_symbols;
    let c = &art.cumul;
    let mut lo = 0usize;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if c[mid] <= slot {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn bytes_to_words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks(2)
        .map(|c| {
            let lo = c[0] as u16;
            let hi = if c.len() > 1 { c[1] as u16 } else { 0 };
            lo | (hi << 8)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{art::Art, ArcConfig};

    fn roundtrip(symbols: &[u8]) {
        let config = ArcConfig::default();
        let mut art = Art::new(&config);
        let mut enc = AbfEncoder::new(config.abf_bits);

        for &s in symbols {
            enc.encode_symbol(s as usize, &art);
            art.update(s as usize);
        }
        let encoded = enc.flush();

        let mut dec = AbfDecoder::new(&encoded);
        let mut dec_art = Art::new(&config);
        let mut decoded = Vec::new();

        for _ in 0..symbols.len() {
            let s = dec.decode_symbol(&dec_art);
            dec_art.update(s);
            decoded.push(s as u8);
        }

        assert_eq!(decoded, symbols, "ABF roundtrip failed");
    }

    #[test]
    fn test_basic() {
        roundtrip(&[0, 1, 2, 10, 0, 0, 100, 200, 0, 5]);
    }
    #[test]
    fn test_all_bytes() {
        roundtrip(&(0u8..=255).collect::<Vec<_>>());
    }
    #[test]
    fn test_repetitive() {
        let s: Vec<u8> = b"abcabc".iter().cycle().take(100).cloned().collect();
        roundtrip(&s);
    }
    #[test]
    fn test_long() {
        let s: Vec<u8> = (0u8..=255).cycle().take(2048).collect();
        roundtrip(&s);
    }
}

// ============================================================================
// Codec: Top-level compress/decompress entry points
// ============================================================================
// The ARC pipeline:
//
//   COMPRESS:
//   raw bytes -> [SBPE] -> tokens -> [ART+Mixer model] -> [ABF encoder] -> bytes
//
//   DECOMPRESS:
//   bytes -> [ABF decoder + ART+Mixer model] -> tokens -> [SBPE inverse] -> raw bytes
//
// Header format v2 (all little-endian):
//   [0..4]   Magic: b"ARC2"
//   [4..8]   Original byte length (u32)
//   [8..12]  Token count (u32)
//   [12..14] Vocab size (u16): number of BPE tokens above 256
//   [14]     resonance_alpha * 255 as u8  (config param)
//   [15]     mixer_taps as u8             (config param)
//   [16..16+vocab_size*4] BPE vocab table: (u16 left, u16 right) per entry
//   [16+vocab_size*4 ..]  ABF-encoded bitstream
// ============================================================================

use crate::{
    abf::{AbfDecoder, AbfEncoder},
    art::Art,
    mixer::Mixer,
    sbpe::{SbpeEncoder, SbpeResult},
    ArcConfig,
};

const MAGIC: &[u8; 4] = b"ARC2";
const HEADER_BASE: usize = 20; // 4+4+4+2+6 // bytes before vocab table

/// Serialize ArcConfig parameters into 6 bytes
/// Layout: [alpha_f32_LE (4 bytes), mixer_taps_u8, reserved_u8]
fn config_to_bytes(config: &ArcConfig) -> [u8; 6] {
    let alpha_f32 = config.resonance_alpha as f32;
    let alpha_bytes = alpha_f32.to_le_bytes();
    let taps_u8 = config.mixer_taps.min(255) as u8;
    [
        alpha_bytes[0],
        alpha_bytes[1],
        alpha_bytes[2],
        alpha_bytes[3],
        taps_u8,
        0,
    ]
}

/// Reconstruct ArcConfig from the 6 stored bytes
fn config_from_bytes(b: [u8; 6]) -> ArcConfig {
    let alpha_f32 = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    ArcConfig {
        resonance_alpha: alpha_f32 as f64,
        mixer_taps: b[4] as usize,
        ..ArcConfig::default()
    }
}

/// Compress `data` using ARC with the given config.
pub fn compress(data: &[u8], config: &ArcConfig) -> Vec<u8> {
    if data.is_empty() {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&0u32.to_le_bytes()); // orig_len
        out.extend_from_slice(&0u32.to_le_bytes()); // token_count
        out.extend_from_slice(&0u16.to_le_bytes()); // vocab_size
        out.extend_from_slice(&config_to_bytes(config)); // config
        return out;
    }

    // ── Stage 1: SBPE tokenisation ──────────────────────────────────────────
    let sbpe_enc = SbpeEncoder::new(config.sbpe_window, config.sbpe_vocab);
    let sbpe_result = sbpe_enc.encode(data);
    let tokens = &sbpe_result.tokens;
    let vocab_size = sbpe_result.vocab_rev.len().saturating_sub(256) as u16;

    // ── Stage 2: Entropy coding (ART + Mixer + ABF) ─────────────────────────
    let mut art = Art::new(config);
    for _ in 0..vocab_size {
        art.add_bpe_symbol();
    }
    let mut mixer = Mixer::new(config.mixer_taps);
    let mut encoder = AbfEncoder::new(config.abf_bits);

    for &tok in tokens.iter() {
        encoder.encode_symbol(tok as usize, &art);
        art.update(tok as usize);
        mixer.update(tok, &art);
    }
    let encoded_bytes = encoder.flush();

    // ── Serialise header + vocab + bitstream ────────────────────────────────
    let mut out = Vec::with_capacity(HEADER_BASE + vocab_size as usize * 4 + encoded_bytes.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    out.extend_from_slice(&vocab_size.to_le_bytes());
    out.extend_from_slice(&config_to_bytes(config));

    for i in 256..(256 + vocab_size as usize) {
        if let Some(Some((left, right))) = sbpe_result.vocab_rev.get(i) {
            out.extend_from_slice(&left.to_le_bytes());
            out.extend_from_slice(&right.to_le_bytes());
        } else {
            out.extend_from_slice(&[0u8; 4]);
        }
    }
    out.extend_from_slice(&encoded_bytes);
    out
}

/// Decompress an ARC-compressed byte stream.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < HEADER_BASE {
        return Err(format!("ARC: stream too short ({} bytes)", data.len()));
    }
    if &data[0..4] != MAGIC {
        return Err("ARC: invalid magic (wrong format or not ARC-compressed)".into());
    }

    let orig_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let token_count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let vocab_size = u16::from_le_bytes(data[12..14].try_into().unwrap()) as usize;
    let config = config_from_bytes([data[14], data[15], data[16], data[17], data[18], data[19]]);

    if orig_len == 0 {
        return Ok(vec![]);
    }

    // ── Deserialise BPE vocab table ──────────────────────────────────────────
    let vocab_start = HEADER_BASE;
    let vocab_end = vocab_start + vocab_size * 4;
    if data.len() < vocab_end {
        return Err("ARC: stream truncated in vocab table".into());
    }

    let mut vocab_rev: Vec<Option<(u16, u16)>> = vec![None; 256];
    for i in 0..vocab_size {
        let off = vocab_start + i * 4;
        let left = u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
        let right = u16::from_le_bytes(data[off + 2..off + 4].try_into().unwrap());
        vocab_rev.push(Some((left, right)));
    }

    // ── Entropy decode (ABF + ART + Mixer) ──────────────────────────────────
    let bitstream = &data[vocab_end..];
    let mut art = Art::new(&config);
    for _ in 0..vocab_size {
        art.add_bpe_symbol();
    }
    let mut mixer = Mixer::new(config.mixer_taps);
    let mut decoder = AbfDecoder::new(bitstream);

    let mut tokens = Vec::with_capacity(token_count);
    for _ in 0..token_count {
        let sym = decoder.decode_symbol(&art);
        art.update(sym);
        mixer.update(sym as u16, &art);
        tokens.push(sym as u16);
    }

    // ── SBPE decode ──────────────────────────────────────────────────────────
    let sbpe_result = SbpeResult {
        tokens,
        vocab: std::collections::HashMap::new(),
        vocab_rev,
    };

    let output = crate::sbpe::decode(&sbpe_result);
    if output.len() != orig_len {
        return Err(format!(
            "ARC: length mismatch after decode (expected {} bytes, got {})",
            orig_len,
            output.len()
        ));
    }
    Ok(output)
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArcConfig;

    fn roundtrip(data: &[u8], config: &ArcConfig) {
        let compressed = compress(data, config);
        let decompressed = decompress(&compressed).expect("decompress failed");
        assert_eq!(decompressed, data, "Roundtrip produced different bytes");
    }

    #[test]
    fn test_empty() {
        roundtrip(b"", &ArcConfig::default());
    }

    #[test]
    fn test_single_byte() {
        roundtrip(b"X", &ArcConfig::default());
    }

    #[test]
    fn test_all_presets() {
        let data = b"the quick brown fox jumps over the lazy dog 0123456789";
        roundtrip(data, &ArcConfig::default());
        roundtrip(data, &ArcConfig::text_preset());
        roundtrip(data, &ArcConfig::tensor_preset());
        roundtrip(data, &ArcConfig::fast_preset());
    }

    #[test]
    fn test_repetitive_text() {
        let data: Vec<u8> = b"hello world ".iter().cycle().take(1024).cloned().collect();
        roundtrip(&data, &ArcConfig::text_preset());
    }

    #[test]
    fn test_binary_data() {
        let data: Vec<u8> = (0..512u16).map(|i| (i % 256) as u8).collect();
        roundtrip(&data, &ArcConfig::default());
    }

    #[test]
    fn test_random_data() {
        // Deterministic LCG pseudo-random
        let mut state: u64 = 0xdeadbeef_cafebabe;
        let data: Vec<u8> = (0..2048)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect();
        roundtrip(&data, &ArcConfig::default());
    }

    #[test]
    fn test_compression_ratio_text() {
        let text = b"the quick brown fox jumps over the lazy dog. ";
        let data: Vec<u8> = text.iter().cycle().take(4096).cloned().collect();
        let config = ArcConfig::text_preset();
        let compressed = compress(&data, &config);
        let ratio = compressed.len() as f64 / data.len() as f64;
        println!(
            "Text compression ratio: {:.3} ({} -> {} bytes)",
            ratio,
            data.len(),
            compressed.len()
        );
        assert!(ratio < 0.80, "Expected ratio < 0.80, got {:.3}", ratio);
        // Verify lossless
        let dec = decompress(&compressed).expect("decompress failed");
        assert_eq!(dec, data);
    }

    #[test]
    fn test_config_roundtrip_header() {
        // Verify config params survive the header encode/decode cycle
        let config = ArcConfig::tensor_preset();
        let b = config_to_bytes(&config);
        let recovered = config_from_bytes(b);
        // resonance_alpha should survive within 1/255 ≈ 0.004 tolerance
        assert!(
            (recovered.resonance_alpha - config.resonance_alpha).abs() < 0.0001,
            "alpha precision lost: {} vs {}",
            recovered.resonance_alpha,
            config.resonance_alpha
        );
        assert_eq!(recovered.mixer_taps, config.mixer_taps);
    }
}
#[cfg(test)]
mod simple_trace {
    use super::{config_from_bytes, decompress, HEADER_BASE};
    use crate::abf::{AbfDecoder, AbfEncoder};
    use crate::art::Art;
    use crate::mixer::Mixer;
    use crate::sbpe::SbpeResult;
    use crate::{compress, ArcConfig};

    // Replicate decompress() byte for byte and check at each step
    fn diagnose(n: usize) {
        let data: Vec<u8> = b"hello world ".iter().cycle().take(n).cloned().collect();
        let config = ArcConfig::text_preset();
        let compressed = compress(&data, &config);

        // Parse header
        let orig_len = u32::from_le_bytes(compressed[4..8].try_into().unwrap()) as usize;
        let token_count = u32::from_le_bytes(compressed[8..12].try_into().unwrap()) as usize;
        let vocab_size = u16::from_le_bytes(compressed[12..14].try_into().unwrap()) as usize;
        let cfg = config_from_bytes([
            compressed[14],
            compressed[15],
            compressed[16],
            compressed[17],
            compressed[18],
            compressed[19],
        ]);
        let vocab_end = HEADER_BASE + vocab_size * 4;

        // Rebuild vocab_rev
        let mut vocab_rev: Vec<Option<(u16, u16)>> = vec![None; 256];
        for i in 0..vocab_size {
            let off = HEADER_BASE + i * 4;
            let l = u16::from_le_bytes(compressed[off..off + 2].try_into().unwrap());
            let r = u16::from_le_bytes(compressed[off + 2..off + 4].try_into().unwrap());
            vocab_rev.push(Some((l, r)));
        }

        // Decode tokens
        let bitstream = &compressed[vocab_end..];
        let mut art = Art::new(&cfg);
        for _ in 0..vocab_size {
            art.add_bpe_symbol();
        }
        let mut mixer = Mixer::new(cfg.mixer_taps);
        let mut decoder = AbfDecoder::new(bitstream);
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            let s = decoder.decode_symbol(&art);
            art.update(s);
            mixer.update(s as u16, &art);
            tokens.push(s as u16);
        }

        // Expand tokens byte by byte, tracking length
        let mut out = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let before = out.len();
            crate::sbpe::expand_token(tok, &vocab_rev, &mut out);
            let after = out.len();
            if after == before {
                eprintln!(
                    "  token[{}]={} expanded to 0 bytes! vocab_rev[{}]={:?}",
                    i,
                    tok,
                    tok,
                    vocab_rev.get(tok as usize)
                );
            }
        }

        eprintln!(
            "n={}: orig={} token_count={} vocab_size={} output={}",
            n,
            orig_len,
            token_count,
            vocab_size,
            out.len()
        );
        assert_eq!(
            out.len(),
            orig_len,
            "n={}: got {} expected {}",
            n,
            out.len(),
            orig_len
        );
    }

    #[test]
    fn diag_100() {
        diagnose(100);
    }
    #[test]
    fn diag_200() {
        diagnose(200);
    }
}

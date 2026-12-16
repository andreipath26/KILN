//! Convert a GGUF model to a different quantization. Phase 2: Q4_K
//! and Q6_K input, TQ1.0 output. See docs/quantization-policy.md.

use std::path::Path;

use crate::gguf::{GgufError, GgufFile, GgufTensorInfo, GgufType};
use crate::gguf_write::write_gguf;

fn ternarize(v: f32) -> f32 {
    if v < -0.5 { -1.0 } else if v > 0.5 { 1.0 } else { 0.0 }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 { sign << 31 } else {
            let mut m = mant; let mut e = 0i32;
            while (m & 0x400) == 0 { m <<= 1; e -= 1; }
            (sign << 31) | (((127 - 15 + 1 + e) as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | 0x7F800000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn dequant_tensor(bytes: &[u8], dtype: GgufType, numel: usize) -> Result<Vec<f32>, GgufError> {
    match dtype {
        GgufType::F32 => {
            let mut out = Vec::with_capacity(numel);
            for i in 0..numel {
                let o = i * 4;
                out.push(f32::from_le_bytes([bytes[o], bytes[o+1], bytes[o+2], bytes[o+3]]));
            }
            Ok(out)
        }
        GgufType::F16 => {
            let mut out = Vec::with_capacity(numel);
            for i in 0..numel {
                let o = i * 2;
                let h = u16::from_le_bytes([bytes[o], bytes[o+1]]);
                out.push(half_to_f32(h));
            }
            Ok(out)
        }
        GgufType::Q4_K => {
            let blocks = (numel + 255) / 256;
            let mut out = Vec::with_capacity(blocks * 256);
            for b in 0..blocks {
                let blk = &bytes[b * 144..b * 144 + 144];
                let vals = kiln_kernels::q4k_dequant_block(blk);
                out.extend_from_slice(&vals);
            }
            out.truncate(numel);
            Ok(out)
        }
        GgufType::Q6_K => {
            let blocks = (numel + 255) / 256;
            let mut out = Vec::with_capacity(blocks * 256);
            for b in 0..blocks {
                let blk = &bytes[b * 210..b * 210 + 210];
                let vals = kiln_kernels::q6k_dequant_block(blk);
                out.extend_from_slice(&vals);
            }
            out.truncate(numel);
            Ok(out)
        }
        other => Err(GgufError::Tensor(format!(
            "convert: unsupported input dtype {:?}", other))),
    }
}

// Pack one row into GGML's standard TQ1_0 super-block layout. This is
// deliberately separate from KILN's compact internal trit stream: GGML's
// on-disk block stores 240 values in base-3 qs bytes, 16 in qh bytes, then
// a half-precision scale (54 bytes total per 256 weights).
fn pack_tq1_0(trits: &[f32]) -> Result<Vec<u8>, GgufError> {
    const BLOCK: usize = 256;
    if trits.len() % BLOCK != 0 {
        return Err(GgufError::Tensor(format!(
            "TQ1_0 requires each tensor row width to be a multiple of {BLOCK}"
        )));
    }

    fn code(value: f32, inv_scale: f32) -> u8 {
        (value.mul_add(inv_scale, 0.0).round() as i32 + 1).clamp(0, 2) as u8
    }
    fn pack_five(codes: impl IntoIterator<Item = u8>) -> u8 {
        let mut value = 0u16;
        for code in codes {
            value = value * 3 + code as u16;
        }
        ((value * 256 + 242) / 243) as u8
    }

    let mut out = Vec::with_capacity((trits.len() / BLOCK) * 54);
    for block in trits.chunks_exact(BLOCK) {
        let scale = block.iter().fold(0.0f32, |max, value| max.max(value.abs()));
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut qs = Vec::with_capacity(48);
        for lane in 0..32 {
            qs.push(pack_five((0..5).map(|n| code(block[lane + n * 32], inv_scale))));
        }
        for lane in 0..16 {
            qs.push(pack_five((0..5).map(|n| code(block[160 + lane + n * 16], inv_scale))));
        }
        debug_assert_eq!(qs.len(), 48);
        out.extend_from_slice(&qs);

        let mut qh = Vec::with_capacity(4);
        for group in 0..4 {
            let mut value = 0u16;
            for lane in 0..4 {
                value = value * 3 + code(block[240 + group + lane * 4], inv_scale) as u16;
            }
            // qh uses the same five-trit byte representation, with a zero
            // fifth trit as the least significant digit.
            value *= 3;
            qh.push(((value * 256 + 242) / 243) as u8);
        }
        out.extend_from_slice(&qh);
        // Input values are ternarized to -1, 0, or 1, so the scale is
        // exactly either 0 or 1, both exactly representable in fp16.
        let scale_half = if scale == 0.0 { 0u16 } else { 0x3c00u16 };
        out.extend_from_slice(&scale_half.to_le_bytes());
    }
    Ok(out)
}

pub fn convert_to_tq1_0(input: &Path, output: &Path) -> Result<u64, GgufError> {
    let g = GgufFile::open(input)?;
    let num_tensors = g.tensors.len();

    let mut metadata: Vec<(String, crate::gguf::GgufValue)> = g.metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    metadata.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out_tensors: Vec<(GgufTensorInfo, Vec<u8>)> = Vec::with_capacity(num_tensors);
    for t in &g.tensors {
        let numel = t.num_elements() as usize;
        let src_bytes = g.tensor_bytes(&t.name)
            .ok_or_else(|| GgufError::Tensor(format!("missing bytes for {}", t.name)))?;
        // Only ternarize the per-layer weight tensors. Embeddings and
        // the output projection stay in their original precision: they
        // are read once per token, and their accuracy matters more
        // than their speed. This matches BitNet practice.
        // Only ternarize matmul weight tensors inside transformer
        // blocks. Biases are used in fp32 addition, not matmul.
        // Norms are read once per layer. Embeddings and the output
        // projection are read once per token. None of those are
        // ternarized.
        let ternarize_this = t.name.starts_with("blk.")
            && t.name.ends_with(".weight")
            && (t.name.contains(".attn_q.")
                || t.name.contains(".attn_k.")
                || t.name.contains(".attn_v.")
                || t.name.contains(".attn_output.")
                || t.name.contains(".ffn_gate.")
                || t.name.contains(".ffn_up.")
                || t.name.contains(".ffn_down."));
        if ternarize_this {
            let width = usize::try_from(*t.shape.first().ok_or_else(|| {
                GgufError::Tensor(format!("tensor {} has no dimensions", t.name))
            })?).map_err(|_| GgufError::Tensor(format!("tensor {} width exceeds addressable memory", t.name)))?;
            if width % 256 != 0 {
                return Err(GgufError::Tensor(format!(
                    "cannot convert {} to TQ1_0: row width {} is not a multiple of 256",
                    t.name, width
                )));
            }
            let f32s = dequant_tensor(src_bytes, t.dtype, numel)?;
            let trits: Vec<f32> = f32s.iter().map(|&v| ternarize(v)).collect();
            let packed = pack_tq1_0(&trits)?;
            let info = GgufTensorInfo {
                name: t.name.clone(),
                shape: t.shape.clone(),
                dtype: GgufType::Tq1_0,
                offset: 0,
            };
            out_tensors.push((info, packed));
        } else {
            // Pass through unchanged.
            let info = GgufTensorInfo {
                name: t.name.clone(),
                shape: t.shape.clone(),
                dtype: t.dtype,
                offset: 0,
            };
            out_tensors.push((info, src_bytes.to_vec()));
        }
    }

    write_gguf(output, &metadata, &out_tensors)?;
    Ok(num_tensors as u64)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_tq1_0_packs_a_256_weight_block() {
        let cases = [
            (vec![-1.0; 256], 0u8, 0x3c00u16),
            (vec![0.0; 256], 128u8, 0u16),
            (vec![1.0; 256], 255u8, 0x3c00u16),
        ];
        for (trits, expected_qs, expected_scale) in cases {
            let packed = pack_tq1_0(&trits).unwrap();
            assert_eq!(packed.len(), 54);
            assert!(packed[..48].iter().all(|byte| *byte == expected_qs));
            assert_eq!(u16::from_le_bytes([packed[52], packed[53]]), expected_scale);
            if expected_qs == 0 {
                assert!(packed[48..52].iter().all(|byte| *byte == 0));
            }
        }
        let zeros = pack_tq1_0(&vec![0.0; 256]).unwrap();
        assert!(zeros[48..52].iter().all(|byte| *byte == 127));
    }

    #[test]
    fn standard_tq1_0_round_trips_interleaved_trits_like_ggml() {
        let trits: Vec<f32> = (0..256).map(|index| (index % 3) as f32 - 1.0).collect();
        let packed = pack_tq1_0(&trits).unwrap();
        let powers = [1u16, 3, 9, 27, 81];
        let mut decoded = vec![0.0f32; 256];

        for n in 0..5 {
            for lane in 0..32 {
                let q = packed[lane] as u16 * powers[n];
                decoded[lane + n * 32] = ((((q * 3) >> 8) % 3) as i32 - 1) as f32;
            }
        }
        for n in 0..5 {
            for lane in 0..16 {
                let q = packed[32 + lane] as u16 * powers[n];
                decoded[160 + lane + n * 16] = ((((q * 3) >> 8) % 3) as i32 - 1) as f32;
            }
        }
        for n in 0..4 {
            for lane in 0..4 {
                let q = packed[48 + lane] as u16 * powers[n];
                decoded[240 + n * 4 + lane] = ((((q * 3) >> 8) % 3) as i32 - 1) as f32;
            }
        }
        assert_eq!(decoded, trits);
    }

    #[test]
    fn standard_tq1_0_rejects_non_block_aligned_rows() {
        let error = pack_tq1_0(&vec![0.0; 255]).unwrap_err();
        assert!(error.to_string().contains("multiple of 256"));
    }
}

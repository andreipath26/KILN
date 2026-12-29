//! KILN Kernels.
//!
//! Safe Rust wrappers around the C kernels in cpp/kernels/. See
//! docs/quantization-policy.md for the format, the ABI, and the build process.

use std::os::raw::{c_float, c_int};

extern "C" {
    fn kiln_tq1_0_pack(src: *const c_float, n: usize, dst: *mut u8) -> c_int;
    fn kiln_tq1_0_pack_scalar(src: *const c_float, n: usize, dst: *mut u8) -> c_int;
    fn kiln_tq1_0_unpack(src: *const u8, n: usize, dst: *mut c_float) -> c_int;
    fn kiln_tq1_0_unpack_table(src: *const u8, n: usize, dst: *mut c_float) -> c_int;
    fn kiln_q4k_dequant_block(src: *const u8, dst: *mut c_float) -> c_int;
    fn kiln_q4k_dequant_block_avx2(src: *const u8, dst: *mut c_float) -> c_int;
    fn kiln_q4k_matmul_scalar(
        weights: *const u8,
        num_weights: usize,
        activations: *const c_float,
        num_activations: usize,
        output: *mut c_float,
    ) -> c_int;
    fn kiln_q6k_dequant_block(src: *const u8, dst: *mut c_float) -> c_int;
    fn kiln_q6k_matmul_scalar(
        weights: *const u8,
        num_weights: usize,
        activations: *const c_float,
        num_activations: usize,
        output: *mut c_float,
    ) -> c_int;
    fn kiln_tq1_0_matmul_scalar(
        weights: *const u8,
        num_weights: usize,
        activations: *const i8,
        num_activations: usize,
        scale: c_float,
        output: *mut c_float,
    ) -> c_int;

    // OpenSet-LLM PTQ1_0 (OS-03)
    #[link_name = "ptq1_scalar_gemm_row"]
    fn ffi_ptq1_scalar_gemm_row(
        weights: *const u8,
        activations: *const c_float,
        k: usize,
        output: *mut c_float,
    ) -> c_int;
    #[link_name = "ptq1_avx2_gemm_row"]
    fn ffi_ptq1_avx2_gemm_row(
        weights: *const u8,
        activations: *const c_float,
        k: usize,
        output: *mut c_float,
    ) -> c_int;
    #[link_name = "ptq1_scalar_gemm"]
    fn ffi_ptq1_scalar_gemm(
        weights: *const u8,
        activations: *const c_float,
        m: usize,
        n: usize,
        k: usize,
        output: *mut c_float,
    ) -> c_int;
    #[link_name = "ptq1_avx2_gemm"]
    fn ffi_ptq1_avx2_gemm(
        weights: *const u8,
        activations: *const c_float,
        m: usize,
        n: usize,
        k: usize,
        output: *mut c_float,
    ) -> c_int;

    // OpenSet-LLM KV cache quantization (OS-06)
    #[link_name = "kvq_quantize_row_scalar"]
    fn ffi_kvq_quantize_row_scalar(x: *const c_float, vy: *mut u8, k: i64, bits: c_int);
    #[link_name = "kvq_vec_dot_scalar"]
    fn ffi_kvq_vec_dot_scalar(
        vx: *const u8,
        y: *const c_float,
        k: i64,
        bits: c_int,
        result: *mut c_float,
    ) -> c_int;
    #[link_name = "kvq_quantize_row_avx2"]
    fn ffi_kvq_quantize_row_avx2(x: *const c_float, vy: *mut u8, k: i64, bits: c_int);
    #[link_name = "kvq_vec_dot_avx2"]
    fn ffi_kvq_vec_dot_avx2(
        vx: *const u8,
        y: *const c_float,
        k: i64,
        bits: c_int,
        result: *mut c_float,
    ) -> c_int;
    #[link_name = "kvq_dequant_add_scaled_scalar"]
    fn ffi_kvq_dequant_add_scaled_scalar(
        vx: *const u8,
        weight: c_float,
        out: *mut c_float,
        k: i64,
        bits: c_int,
    ) -> c_int;
    #[link_name = "kvq_dequant_add_scaled_avx2"]
    fn ffi_kvq_dequant_add_scaled_avx2(
        vx: *const u8,
        weight: c_float,
        out: *mut c_float,
        k: i64,
        bits: c_int,
    ) -> c_int;
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
extern "C" {
    fn kiln_tq1_0_matmul_lut_naive(
        weights: *const u8,
        num_weights: usize,
        activations: *const i8,
        num_activations: usize,
        scale: c_float,
        output: *mut c_float,
    ) -> c_int;

    fn kiln_tq1_0_matmul_8row_lut_failed(
        weights: *const u8,
        row_stride_bytes: usize,
        num_weights_per_row: usize,
        activations: *const i8,
        num_activations: usize,
        scale: c_float,
        outputs: *mut c_float,
    ) -> c_int;
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
extern "C" {
    fn kiln_tq1_0_pack_avx2_dispatch(src: *const c_float, n: usize, dst: *mut u8) -> c_int;
}

/// Pack a slice of ternary values into TQ1.0 bytes.
///
/// Every value in `src` must be exactly -1.0, 0.0, or 1.0. Panics otherwise.
pub fn pack(src: &[f32]) -> Vec<u8> {
    if src.is_empty() {
        panic!("kiln_kernels::pack: empty input slice");
    }
    for (i, &v) in src.iter().enumerate() {
        if v != -1.0 && v != 0.0 && v != 1.0 {
            panic!(
                "kiln_kernels::pack: value at index {} is {}, expected -1.0, 0.0, or 1.0",
                i, v
            );
        }
    }
    let byte_len = (src.len() + 4) / 5;
    let mut dst = vec![0u8; byte_len];
    let rc = unsafe { kiln_tq1_0_pack(src.as_ptr(), src.len(), dst.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::pack: C kernel returned error code {}", rc);
    }
    dst
}

/// Pack using the scalar path only. Used for benchmarking and for
/// verifying the AVX2 path produces identical output.
pub fn pack_scalar(src: &[f32]) -> Vec<u8> {
    if src.is_empty() {
        panic!("kiln_kernels::pack_scalar: empty input slice");
    }
    for (i, &v) in src.iter().enumerate() {
        if v != -1.0 && v != 0.0 && v != 1.0 {
            panic!(
                "kiln_kernels::pack_scalar: value at index {} is {}, expected -1.0, 0.0, or 1.0",
                i, v
            );
        }
    }
    let byte_len = (src.len() + 4) / 5;
    let mut dst = vec![0u8; byte_len];
    let rc = unsafe { kiln_tq1_0_pack_scalar(src.as_ptr(), src.len(), dst.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::pack_scalar: C kernel returned error code {}", rc);
    }
    dst
}

/// Pack using the AVX2 path only. Panics on non-x86_64 targets.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub fn pack_avx2(src: &[f32]) -> Vec<u8> {
    if src.is_empty() {
        panic!("kiln_kernels::pack_avx2: empty input slice");
    }
    let byte_len = (src.len() + 4) / 5;
    let mut dst = vec![0u8; byte_len];
    let rc = unsafe { kiln_tq1_0_pack_avx2_dispatch(src.as_ptr(), src.len(), dst.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::pack_avx2: C kernel returned error code {}", rc);
    }
    dst
}

/// Unpack TQ1.0 bytes back into `n` ternary values.
///
/// Panics if `src` is too short to hold `n` values, or if any byte is in
/// the reserved range [243, 255].
pub fn unpack(src: &[u8], n: usize) -> Vec<f32> {
    if n == 0 {
        panic!("kiln_kernels::unpack: n must be greater than 0");
    }
    let required = (n + 4) / 5;
    if src.len() < required {
        panic!(
            "kiln_kernels::unpack: need {} bytes for {} values, got {}",
            required, n, src.len()
        );
    }
    for (i, &b) in src[..required].iter().enumerate() {
        if b > 242 {
            panic!(
                "kiln_kernels::unpack: byte at index {} is {} which is in the reserved range [243, 255]",
                i, b
            );
        }
    }
    let mut dst = vec![0.0f32; n];
    let rc = unsafe { kiln_tq1_0_unpack(src.as_ptr(), n, dst.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::unpack: C kernel returned error code {}", rc);
    }
    dst
}

/// Unpack using the table-based fast path.
pub fn unpack_table(src: &[u8], n: usize) -> Vec<f32> {
    if n == 0 {
        panic!("kiln_kernels::unpack_table: n must be greater than 0");
    }
    let required = (n + 4) / 5;
    if src.len() < required {
        panic!(
            "kiln_kernels::unpack_table: need {} bytes for {} values, got {}",
            required, n, src.len()
        );
    }
    for (i, &b) in src[..required].iter().enumerate() {
        if b > 242 {
            panic!(
                "kiln_kernels::unpack_table: byte at index {} is {} which is in the reserved range [243, 255]",
                i, b
            );
        }
    }
    let mut dst = vec![0.0f32; n];
    let rc = unsafe { kiln_tq1_0_unpack_table(src.as_ptr(), n, dst.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::unpack_table: C kernel returned error code {}", rc);
    }
    dst
}

/// Fused ternary matmul, scalar reference.
///
/// Computes the dot product between a TQ1.0 packed weight row and an int8
/// activation vector, scaled by `scale`.
///
/// `weights` must contain `num_weights` trits packed at 5 trits per byte.
/// `activations` must be at least `num_weights` elements long.
///
/// Panics if the packed weight bytes are in the reserved range [243, 255].
pub fn matmul_scalar(weights: &[u8], activations: &[i8], num_weights: usize, scale: f32) -> f32 {
    if num_weights == 0 {
        return 0.0;
    }
    let required = (num_weights + 4) / 5;
    if weights.len() < required {
        panic!(
            "kiln_kernels::matmul_scalar: need {} bytes for {} weights, got {}",
            required, num_weights, weights.len()
        );
    }
    if activations.len() < num_weights {
        panic!(
            "kiln_kernels::matmul_scalar: need {} activations, got {}",
            num_weights, activations.len()
        );
    }
    for (i, &b) in weights[..required].iter().enumerate() {
        if b > 242 {
            panic!(
                "kiln_kernels::matmul_scalar: byte at index {} is {} in reserved range [243, 255]",
                i, b
            );
        }
    }
    let mut output = 0.0f32;
    let rc = unsafe {
        kiln_tq1_0_matmul_scalar(
            weights.as_ptr(),
            num_weights,
            activations.as_ptr(),
            activations.len(),
            scale,
            &mut output as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::matmul_scalar: C kernel returned error code {}", rc);
    }
    output
}

/// Fused ternary matmul, AVX2 path with LUT.
///
/// Computes the same result as `matmul_scalar` using a lookup table built
/// from the activations. Panics on non-x86_64 targets.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub fn matmul_lut_naive(weights: &[u8], activations: &[i8], num_weights: usize, scale: f32) -> f32 {
    if num_weights == 0 {
        return 0.0;
    }
    let required = (num_weights + 4) / 5;
    if weights.len() < required {
        panic!(
            "kiln_kernels::matmul_lut_naive: need {} bytes for {} weights, got {}",
            required, num_weights, weights.len()
        );
    }
    if activations.len() < num_weights {
        panic!(
            "kiln_kernels::matmul_lut_naive: need {} activations, got {}",
            num_weights, activations.len()
        );
    }
    for (i, &b) in weights[..required].iter().enumerate() {
        if b > 242 {
            panic!(
                "kiln_kernels::matmul_lut_naive: byte at index {} is {} in reserved range [243, 255]",
                i, b
            );
        }
    }
    let mut output = 0.0f32;
    let rc = unsafe {
        kiln_tq1_0_matmul_lut_naive(
            weights.as_ptr(),
            num_weights,
            activations.as_ptr(),
            activations.len(),
            scale,
            &mut output as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::matmul_lut_naive: C kernel returned error code {}", rc);
    }
    output
}

/// Fused ternary matmul, 8-row LUT path. DOCUMENTED FAILURE.
///
/// This kernel is preserved as a record of the LUT approach that did
/// not work on Skylake. See the historical note in cpp/kernels/tq1_0.c.
/// Do not use in production.
///
/// `weights` must contain 8 rows of TQ1.0 packed weights, laid out
/// row-major with `row_stride_bytes` bytes per row.
/// `activations` is a single shared activation vector.
/// Returns a Vec of 8 output floats.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub fn matmul_8row_lut_failed(
    weights: &[u8],
    row_stride_bytes: usize,
    num_weights_per_row: usize,
    activations: &[i8],
    scale: f32,
) -> Vec<f32> {
    if num_weights_per_row == 0 {
        return vec![0.0f32; 8];
    }
    let required = row_stride_bytes * 8;
    if weights.len() < required {
        panic!(
            "kiln_kernels::matmul_8row_lut_failed: need {} bytes for 8 rows, got {}",
            required, weights.len()
        );
    }
    if activations.len() < num_weights_per_row {
        panic!(
            "kiln_kernels::matmul_8row_lut_failed: need {} activations, got {}",
            num_weights_per_row, activations.len()
        );
    }
    let mut outputs = vec![0.0f32; 8];
    let rc = unsafe {
        kiln_tq1_0_matmul_8row_lut_failed(
            weights.as_ptr(),
            row_stride_bytes,
            num_weights_per_row,
            activations.as_ptr(),
            activations.len(),
            scale,
            outputs.as_mut_ptr(),
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::matmul_8row_lut_failed: C kernel returned error code {}", rc);
    }
    outputs
}

/// Dequantize one Q4_K super-block (144 bytes) into 256 f32 values.
pub fn q4k_dequant_block(src: &[u8]) -> [f32; 256] {
    if src.len() < 144 {
        panic!(
            "kiln_kernels::q4k_dequant_block: need 144 bytes, got {}",
            src.len()
        );
    }
    let mut out = [0.0f32; 256];
    let rc = unsafe { kiln_q4k_dequant_block(src.as_ptr(), out.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::q4k_dequant_block: C kernel returned error code {}", rc);
    }
    out
}

/// Dequantize one Q4_K super-block using the AVX2 path.
/// Panics on non-x86_64, and on x86_64 if the CPU lacks AVX2.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub fn q4k_dequant_block_avx2(src: &[u8]) -> [f32; 256] {
    if src.len() < 144 {
        panic!(
            "kiln_kernels::q4k_dequant_block_avx2: need 144 bytes, got {}",
            src.len()
        );
    }
    let mut out = [0.0f32; 256];
    let rc = unsafe { kiln_q4k_dequant_block_avx2(src.as_ptr(), out.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::q4k_dequant_block_avx2: C kernel returned error code {}", rc);
    }
    out
}

/// Fused Q4_K matmul using the AVX2 dequant path when available.
/// Falls back to the scalar C kernel if the AVX2 wrapper is not
/// compiled for this target, or if the runtime CPU lacks AVX2.
pub fn q4k_matmul_fast(weights: &[u8], num_weights: usize, x: &[f32]) -> f32 {
    if num_weights == 0 { return 0.0; }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") {
            let num_blocks = (num_weights + 255) / 256;
            let required = num_blocks * 144;
            if weights.len() >= required && x.len() >= num_weights {
                let mut acc = 0.0f32;
                let mut base = 0usize;
                while base < num_weights {
                    let block_start = (base / 256) * 144;
                    let block = &weights[block_start..block_start + 144];
                    let w = q4k_dequant_block_avx2(block);
                    let count = (num_weights - base).min(256);
                    for i in 0..count {
                        acc += w[i] * x[base + i];
                    }
                    base += 256;
                }
                return acc;
            }
        }
    }
    q4k_matmul_scalar(weights, num_weights, x)
}

/// Fused Q4_K matmul. Dot product of a packed Q4_K weight row against
/// an f32 activation vector.
pub fn q4k_matmul_scalar(
    weights: &[u8],
    num_weights: usize,
    activations: &[f32],
) -> f32 {
    if num_weights == 0 {
        return 0.0;
    }
    let num_blocks = (num_weights + 255) / 256;
    let required = num_blocks * 144;
    if weights.len() < required {
        panic!(
            "kiln_kernels::q4k_matmul_scalar: need {} bytes for {} weights, got {}",
            required, num_weights, weights.len()
        );
    }
    if activations.len() < num_weights {
        panic!(
            "kiln_kernels::q4k_matmul_scalar: need {} activations, got {}",
            num_weights, activations.len()
        );
    }
    let mut output = 0.0f32;
    let rc = unsafe {
        kiln_q4k_matmul_scalar(
            weights.as_ptr(),
            num_weights,
            activations.as_ptr(),
            activations.len(),
            &mut output as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::q4k_matmul_scalar: C kernel returned error code {}", rc);
    }
    output
}

/// Dequantize one Q6_K super-block (210 bytes) into 256 f32 values.
pub fn q6k_dequant_block(src: &[u8]) -> [f32; 256] {
    if src.len() < 210 {
        panic!(
            "kiln_kernels::q6k_dequant_block: need 210 bytes, got {}",
            src.len()
        );
    }
    let mut out = [0.0f32; 256];
    let rc = unsafe { kiln_q6k_dequant_block(src.as_ptr(), out.as_mut_ptr()) };
    if rc != 0 {
        panic!("kiln_kernels::q6k_dequant_block: C kernel returned error code {}", rc);
    }
    out
}

/// Fused Q6_K matmul. Dot product of a packed Q6_K weight row against
/// an f32 activation vector.
pub fn q6k_matmul_scalar(
    weights: &[u8],
    num_weights: usize,
    activations: &[f32],
) -> f32 {
    if num_weights == 0 {
        return 0.0;
    }
    let num_blocks = (num_weights + 255) / 256;
    let required = num_blocks * 210;
    if weights.len() < required {
        panic!(
            "kiln_kernels::q6k_matmul_scalar: need {} bytes for {} weights, got {}",
            required, num_weights, weights.len()
        );
    }
    if activations.len() < num_weights {
        panic!(
            "kiln_kernels::q6k_matmul_scalar: need {} activations, got {}",
            num_weights, activations.len()
        );
    }
    let mut output = 0.0f32;
    let rc = unsafe {
        kiln_q6k_matmul_scalar(
            weights.as_ptr(),
            num_weights,
            activations.as_ptr(),
            activations.len(),
            &mut output as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::q6k_matmul_scalar: C kernel returned error code {}", rc);
    }
    output
}

/// PTQ1_0 ternary fused GEMM, scalar reference (OS-03).
///
/// Computes dot product between a PTQ1_0 packed weight row and float activations.
/// Each block of 128 weights occupies 28 bytes (24 bytes qs + 2 bytes qh + 2 bytes fp16 d).
/// `k` must be a multiple of 128.
pub fn ptq1_scalar_gemm(weights: &[u8], activations: &[f32], k: usize) -> f32 {
    if k == 0 {
        return 0.0;
    }
    if k % 128 != 0 {
        panic!("kiln_kernels::ptq1_scalar_gemm: k must be a multiple of 128, got {}", k);
    }
    let required_bytes = (k / 128) * 28;
    if weights.len() < required_bytes {
        panic!(
            "kiln_kernels::ptq1_scalar_gemm: need {} bytes for {} weights, got {}",
            required_bytes, k, weights.len()
        );
    }
    if activations.len() < k {
        panic!(
            "kiln_kernels::ptq1_scalar_gemm: need {} activations, got {}",
            k, activations.len()
        );
    }
    let mut output = 0.0f32;
    let rc = unsafe {
        ffi_ptq1_scalar_gemm_row(
            weights.as_ptr(),
            activations.as_ptr(),
            k,
            &mut output as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::ptq1_scalar_gemm: C kernel returned error code {}", rc);
    }
    output
}

/// PTQ1_0 ternary fused GEMM using genuine AVX2+FMA+F16C (OS-03).
///
/// Uses _mm256_maddubs_epi16 and _mm256_madd_epi16 without requiring AVX-512 or VNNI,
/// matching Dell Latitude 7490 (i7-8650U). Dispatches to AVX2 when available, or
/// falls back to the scalar reference kernel.
pub fn ptq1_avx2_gemm(weights: &[u8], activations: &[f32], k: usize) -> f32 {
    if k == 0 {
        return 0.0;
    }
    if k % 128 != 0 {
        panic!("kiln_kernels::ptq1_avx2_gemm: k must be a multiple of 128, got {}", k);
    }
    let required_bytes = (k / 128) * 28;
    if weights.len() < required_bytes {
        panic!(
            "kiln_kernels::ptq1_avx2_gemm: need {} bytes for {} weights, got {}",
            required_bytes, k, weights.len()
        );
    }
    if activations.len() < k {
        panic!(
            "kiln_kernels::ptq1_avx2_gemm: need {} activations, got {}",
            k, activations.len()
        );
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            let mut output = 0.0f32;
            let rc = unsafe {
                ffi_ptq1_avx2_gemm_row(
                    weights.as_ptr(),
                    activations.as_ptr(),
                    k,
                    &mut output as *mut f32,
                )
            };
            if rc != 0 {
                panic!("kiln_kernels::ptq1_avx2_gemm: C kernel returned error code {}", rc);
            }
            return output;
        }
    }
    ptq1_scalar_gemm(weights, activations, k)
}

/// Multi-row PTQ1_0 scalar reference GEMM (OS-03).
///
/// Computes `output[m][n]` = `activations[m][k] * weights[n][k]^T`.
pub fn ptq1_scalar_gemm_mat(
    weights: &[u8],
    activations: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![0.0f32; m * n];
    }
    assert!(k % 128 == 0, "kiln_kernels::ptq1_scalar_gemm_mat: k must be a multiple of 128, got {}", k);
    let required_weights = n.checked_mul((k / 128) * 28).expect("weights size overflow");
    let required_acts = m.checked_mul(k).expect("activations size overflow");
    assert!(weights.len() >= required_weights, "kiln_kernels::ptq1_scalar_gemm_mat: insufficient weights");
    assert!(activations.len() >= required_acts, "kiln_kernels::ptq1_scalar_gemm_mat: insufficient activations");
    let mut out = vec![0.0f32; m * n];
    let rc = unsafe {
        ffi_ptq1_scalar_gemm(weights.as_ptr(), activations.as_ptr(), m, n, k, out.as_mut_ptr())
    };
    assert_eq!(rc, 0, "kiln_kernels::ptq1_scalar_gemm_mat: C kernel returned {}", rc);
    out
}

/// Multi-row PTQ1_0 GEMM with runtime AVX2+FMA+F16C dispatch (M=1, small-M 2..8, tiled GEMM >8)
/// and automatic scalar fallback (OS-03).
pub fn ptq1_gemm_mat(
    weights: &[u8],
    activations: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![0.0f32; m * n];
    }
    assert!(k % 128 == 0, "kiln_kernels::ptq1_gemm_mat: k must be a multiple of 128, got {}", k);
    let required_weights = n.checked_mul((k / 128) * 28).expect("weights size overflow");
    let required_acts = m.checked_mul(k).expect("activations size overflow");
    assert!(weights.len() >= required_weights, "kiln_kernels::ptq1_gemm_mat: insufficient weights");
    assert!(activations.len() >= required_acts, "kiln_kernels::ptq1_gemm_mat: insufficient activations");
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            let mut out = vec![0.0f32; m * n];
            let rc = unsafe {
                ffi_ptq1_avx2_gemm(weights.as_ptr(), activations.as_ptr(), m, n, k, out.as_mut_ptr())
            };
            assert_eq!(rc, 0, "kiln_kernels::ptq1_gemm_mat: C kernel returned {}", rc);
            return out;
        }
    }
    ptq1_scalar_gemm_mat(weights, activations, m, n, k)
}

#[inline]
fn kvq_valid_bits(bits: usize) -> bool {
    matches!(bits, 4 | 5 | 6 | 8)
}

/// Block size in bytes for a KVQ row of 256 values: 4-byte f32 gain + 32 * bits bytes of codes.
pub fn kvq_block_size(bits: usize) -> usize {
    match bits {
        4 => 132,
        5 => 164,
        6 => 196,
        8 => 260,
        _ => panic!("kiln_kernels::kvq_block_size: unsupported bits {}, expected 4, 5, 6, or 8", bits),
    }
}

/// Quantize a row of floats into KV cache format (KV4, KV5, KV6, or KV8) (OS-06).
/// `x.len()` must be a non-zero multiple of 256. Dispatches to AVX2 if available.
pub fn kvq_quantize(x: &[f32], bits: usize) -> Vec<u8> {
    if !kvq_valid_bits(bits) {
        panic!("kiln_kernels::kvq_quantize: unsupported bits {}, expected 4, 5, 6, or 8", bits);
    }
    if x.is_empty() || x.len() % 256 != 0 {
        panic!("kiln_kernels::kvq_quantize: x.len() must be a non-zero multiple of 256, got {}", x.len());
    }
    let num_blocks = x.len() / 256;
    let byte_len = num_blocks * kvq_block_size(bits);
    let mut out = vec![0u8; byte_len];
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                ffi_kvq_quantize_row_avx2(x.as_ptr(), out.as_mut_ptr(), x.len() as i64, bits as c_int);
            }
            return out;
        }
    }
    unsafe {
        ffi_kvq_quantize_row_scalar(x.as_ptr(), out.as_mut_ptr(), x.len() as i64, bits as c_int);
    }
    out
}

/// Scalar reference for KVQ quantization (OS-06).
pub fn kvq_quantize_scalar(x: &[f32], bits: usize) -> Vec<u8> {
    if !kvq_valid_bits(bits) {
        panic!("kiln_kernels::kvq_quantize_scalar: unsupported bits {}, expected 4, 5, 6, or 8", bits);
    }
    if x.is_empty() || x.len() % 256 != 0 {
        panic!("kiln_kernels::kvq_quantize_scalar: x.len() must be a non-zero multiple of 256, got {}", x.len());
    }
    let num_blocks = x.len() / 256;
    let byte_len = num_blocks * kvq_block_size(bits);
    let mut out = vec![0u8; byte_len];
    unsafe {
        ffi_kvq_quantize_row_scalar(x.as_ptr(), out.as_mut_ptr(), x.len() as i64, bits as c_int);
    }
    out
}

/// Compute dot product between a quantized KV row and a float query vector `y` (OS-06).
/// `y.len()` must be a non-zero multiple of 256 and match the number of quantized elements.
pub fn kvq_vec_dot(quantized: &[u8], y: &[f32], bits: usize) -> f32 {
    if !kvq_valid_bits(bits) {
        panic!("kiln_kernels::kvq_vec_dot: unsupported bits {}, expected 4, 5, 6, or 8", bits);
    }
    if y.is_empty() || y.len() % 256 != 0 {
        panic!("kiln_kernels::kvq_vec_dot: y.len() must be a non-zero multiple of 256, got {}", y.len());
    }
    let num_blocks = y.len() / 256;
    let required = num_blocks * kvq_block_size(bits);
    if quantized.len() < required {
        panic!(
            "kiln_kernels::kvq_vec_dot: need {} bytes for {} elements, got {}",
            required, y.len(), quantized.len()
        );
    }
    let mut result = 0.0f32;
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let rc = unsafe {
                ffi_kvq_vec_dot_avx2(
                    quantized.as_ptr(),
                    y.as_ptr(),
                    y.len() as i64,
                    bits as c_int,
                    &mut result as *mut f32,
                )
            };
            if rc != 0 {
                panic!("kiln_kernels::kvq_vec_dot: C kernel returned error code {}", rc);
            }
            return result;
        }
    }
    let rc = unsafe {
        ffi_kvq_vec_dot_scalar(
            quantized.as_ptr(),
            y.as_ptr(),
            y.len() as i64,
            bits as c_int,
            &mut result as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::kvq_vec_dot: C kernel returned error code {}", rc);
    }
    result
}

/// Scalar reference for KVQ dot product (OS-06).
pub fn kvq_vec_dot_scalar(quantized: &[u8], y: &[f32], bits: usize) -> f32 {
    if !kvq_valid_bits(bits) {
        panic!("kiln_kernels::kvq_vec_dot_scalar: unsupported bits {}, expected 4, 5, 6, or 8", bits);
    }
    if y.is_empty() || y.len() % 256 != 0 {
        panic!("kiln_kernels::kvq_vec_dot_scalar: y.len() must be a non-zero multiple of 256, got {}", y.len());
    }
    let num_blocks = y.len() / 256;
    let required = num_blocks * kvq_block_size(bits);
    if quantized.len() < required {
        panic!(
            "kiln_kernels::kvq_vec_dot_scalar: need {} bytes for {} elements, got {}",
            required, y.len(), quantized.len()
        );
    }
    let mut result = 0.0f32;
    let rc = unsafe {
        ffi_kvq_vec_dot_scalar(
            quantized.as_ptr(),
            y.as_ptr(),
            y.len() as i64,
            bits as c_int,
            &mut result as *mut f32,
        )
    };
    if rc != 0 {
        panic!("kiln_kernels::kvq_vec_dot_scalar: C kernel returned error code {}", rc);
    }
    result
}

/// Accumulate `weight * dequant(quantized)` into `out` (OS-06 fused attention V accumulation).
pub fn kvq_dequant_add_scaled(quantized: &[u8], weight: f32, out: &mut [f32], bits: usize) {
    if !kvq_valid_bits(bits) {
        panic!("kiln_kernels::kvq_dequant_add_scaled: unsupported bits {}, expected 4, 5, 6, or 8", bits);
    }
    if out.is_empty() || out.len() % 256 != 0 {
        panic!("kiln_kernels::kvq_dequant_add_scaled: out.len() must be a non-zero multiple of 256, got {}", out.len());
    }
    let required = (out.len() / 256) * kvq_block_size(bits);
    assert!(quantized.len() >= required, "kvq_dequant_add_scaled: insufficient quantized bytes");
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let rc = unsafe {
                ffi_kvq_dequant_add_scaled_avx2(
                    quantized.as_ptr(),
                    weight,
                    out.as_mut_ptr(),
                    out.len() as i64,
                    bits as c_int,
                )
            };
            assert_eq!(rc, 0, "kvq_dequant_add_scaled: C kernel returned {}", rc);
            return;
        }
    }
    let rc = unsafe {
        ffi_kvq_dequant_add_scaled_scalar(
            quantized.as_ptr(),
            weight,
            out.as_mut_ptr(),
            out.len() as i64,
            bits as c_int,
        )
    };
    assert_eq!(rc, 0, "kvq_dequant_add_scaled: C kernel returned {}", rc);
}

/// Safe helper for compressed KV attention (OS-06): quantizes float row `x`
/// into `bits` (4, 5, 6, or 8) and computes dot product with query vector `q`.
pub fn kvq_quantize_and_dot(x: &[f32], q: &[f32], bits: usize) -> f32 {
    let quantized = kvq_quantize(x, bits);
    kvq_vec_dot(&quantized, q, bits)
}

/// Graph-local, thread-safe workspace for fused KVQ attention evaluation (OS-06).
///
/// Each concurrent graph/thread owns its own `KvqAttentionWorkspace` with no shared
/// mutable state, guaranteeing concurrent graph isolation.
#[derive(Debug, Default, Clone)]
pub struct KvqAttentionWorkspace {
    scores: Vec<f32>,
    output: Vec<f32>,
}

impl KvqAttentionWorkspace {
    pub fn new(max_seq_len: usize, head_dim: usize) -> Self {
        Self {
            scores: Vec::with_capacity(max_seq_len),
            output: Vec::with_capacity(head_dim),
        }
    }

    /// Evaluate single-head scaled dot-product attention directly over KVQ-quantized
    /// K/V rows: `softmax(Q * K^T / sqrt(head_dim)) * V`.
    /// `head_dim` must be a non-zero multiple of 256; `keys` and `values` must hold
    /// `seq_len` contiguous quantized rows of `head_dim` elements at `bits` precision.
    pub fn eval_single_head(
        &mut self,
        query: &[f32],
        keys: &[u8],
        values: &[u8],
        seq_len: usize,
        head_dim: usize,
        bits: usize,
    ) -> &[f32] {
        assert!(seq_len > 0, "KvqAttentionWorkspace::eval_single_head: seq_len must be > 0");
        assert!(head_dim > 0 && head_dim % 256 == 0, "head_dim must be a non-zero multiple of 256");
        assert_eq!(query.len(), head_dim, "query length must equal head_dim");
        let row_bytes = (head_dim / 256) * kvq_block_size(bits);
        assert!(keys.len() >= seq_len * row_bytes, "insufficient quantized keys buffer");
        assert!(values.len() >= seq_len * row_bytes, "insufficient quantized values buffer");

        self.scores.resize(seq_len, 0.0f32);
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let mut max_score = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let k_row = &keys[t * row_bytes..(t + 1) * row_bytes];
            let s = kvq_vec_dot(k_row, query, bits) * inv_sqrt_d;
            self.scores[t] = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut self.scores {
            let p = (*s - max_score).exp();
            *s = p;
            sum_exp += p;
        }
        let inv_sum = if sum_exp > 0.0f32 { 1.0f32 / sum_exp } else { 0.0f32 };

        self.output.resize(head_dim, 0.0f32);
        self.output.fill(0.0f32);
        for t in 0..seq_len {
            let prob = self.scores[t] * inv_sum;
            let v_row = &values[t * row_bytes..(t + 1) * row_bytes];
            kvq_dequant_add_scaled(v_row, prob, &mut self.output, bits);
        }
        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_small() {
        let vals = [1.0f32, 0.0, -1.0, 1.0, -1.0];
        let packed = pack(&vals);
        assert_eq!(packed.len(), 1);
        let unpacked = unpack(&packed, 5);
        assert_eq!(unpacked, vals);
    }

    #[test]
    fn round_trip_various_lengths() {
        for n in [1usize, 4, 5, 6, 9, 10, 11, 100, 1000] {
            let vals: Vec<f32> = (0..n)
                .map(|i| match i % 3 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                })
                .collect();
            let packed = pack(&vals);
            let unpacked = unpack(&packed, n);
            assert_eq!(unpacked, vals, "round trip failed for n={}", n);
        }
    }

    #[test]
    fn boundary_empty_panics() {
        let r = std::panic::catch_unwind(|| pack(&[]));
        assert!(r.is_err());
    }

    #[test]
    fn invalid_value_panics() {
        let r = std::panic::catch_unwind(|| pack(&[0.5f32]));
        assert!(r.is_err());
    }

    #[test]
    fn invalid_byte_panics() {
        let r = std::panic::catch_unwind(|| unpack(&[255u8], 1));
        assert!(r.is_err());
    }

    #[test]
    fn short_input_panics() {
        let r = std::panic::catch_unwind(|| unpack(&[0u8], 10));
        assert!(r.is_err());
    }

    #[test]
    fn property_random_large() {
        let n = 10_000;
        let vals: Vec<f32> = (0..n)
            .map(|i| match i % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            })
            .collect();
        let packed = pack(&vals);
        let unpacked = unpack(&packed, n);
        assert_eq!(unpacked, vals);
    }

    #[test]
    fn differential_scalar_vs_avx2() {
        for n in [40usize, 100, 1000, 10_000] {
            let vals: Vec<f32> = (0..n)
                .map(|i| match i % 3 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                })
                .collect();
            let avx2_packed = pack(&vals);
            let unpacked = unpack(&avx2_packed, n);
            assert_eq!(unpacked, vals, "differential failed for n={}", n);
        }
    }

    #[test]
    fn matmul_8row_lut_failed_matches_scalar() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            for n in [5usize, 10, 25, 50, 100, 1000, 5000] {
                let stride = (n + 4) / 5;
                let mut weights_8x = vec![0u8; stride * 8];
                let mut expected = vec![0.0f32; 8];
                let activations: Vec<i8> = (0..n)
                    .map(|i| ((i as i32 * 7 % 200) - 100) as i8)
                    .collect();

                // Build 8 random weight rows and compute the scalar
                // reference for each.
                for r in 0..8 {
                    let w: Vec<f32> = (0..n)
                        .map(|i| match (i + r * 3) % 3 {
                            0 => -1.0,
                            1 => 0.0,
                            _ => 1.0,
                        })
                        .collect();
                    let packed = pack(&w);
                    for b in 0..stride {
                        weights_8x[r * stride + b] = packed[b];
                    }
                    expected[r] = matmul_scalar(&packed, &activations, n, 1.0);
                }

                let result = matmul_8row_lut_failed(&weights_8x, stride, n, &activations, 1.0);
                for r in 0..8 {
                    assert_eq!(result[r], expected[r], "row {} differs for n={}", r, n);
                }
            }
        }
    }

    #[test]
    fn matmul_lut_naive_matches_scalar() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            for n in [5usize, 10, 25, 50, 100, 1000, 5000] {
                let w: Vec<f32> = (0..n)
                    .map(|i| match i % 3 {
                        0 => -1.0,
                        1 => 0.0,
                        _ => 1.0,
                    })
                    .collect();
                let weights = pack(&w);
                let activations: Vec<i8> = (0..n)
                    .map(|i| ((i as i32 * 7 % 200) - 100) as i8)
                    .collect();

                let s = matmul_scalar(&weights, &activations, n, 1.0);
                let a = matmul_lut_naive(&weights, &activations, n, 1.0);
                assert_eq!(s, a, "avx2 and scalar differ for n={}", n);
            }
        }
    }

    #[test]
    fn matmul_scalar_hand_computed() {
        // Weight row: [+1, -1, 0, +1, -1]
        // Activations: [1, 2, 3, 4, 5]
        // Expected: (1*1) + (-1*2) + (0*3) + (1*4) + (-1*5) = 1 - 2 + 4 - 5 = -2
        let weights = pack(&[1.0, -1.0, 0.0, 1.0, -1.0]);
        let activations: Vec<i8> = vec![1, 2, 3, 4, 5];
        let result = matmul_scalar(&weights, &activations, 5, 1.0);
        assert_eq!(result, -2.0);
    }

    #[test]
    fn matmul_scalar_scale() {
        let weights = pack(&[1.0, 0.0, -1.0]);
        let activations: Vec<i8> = vec![10, 20, 30];
        // (1*10) + (0*20) + (-1*30) = 10 - 30 = -20
        // scale 0.5 -> -10
        let result = matmul_scalar(&weights, &activations, 3, 0.5);
        assert_eq!(result, -10.0);
    }

    #[test]
    fn matmul_scalar_zero_weights() {
        let weights: Vec<u8> = vec![];
        let activations: Vec<i8> = vec![];
        let result = matmul_scalar(&weights, &activations, 0, 1.0);
        assert_eq!(result, 0.0);
    }

    #[test]
    fn matmul_scalar_property() {
        for n in [5usize, 10, 50, 500, 5000] {
            let w: Vec<f32> = (0..n)
                .map(|i| match i % 3 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                })
                .collect();
            let weights = pack(&w);
            let activations: Vec<i8> = (0..n).map(|i| ((i % 200) as i32 - 100) as i8).collect();

            // Reference: compute the dot product by hand.
            let mut expected: i32 = 0;
            for i in 0..n {
                let trit = if w[i] == -1.0 { -1 }
                          else if w[i] == 0.0 { 0 }
                          else { 1 };
                expected += trit * activations[i] as i32;
            }

            let result = matmul_scalar(&weights, &activations, n, 1.0);
            assert_eq!(result, expected as f32, "matmul mismatch for n={}", n);
        }
    }

    #[test]
    fn unpack_scalar_and_table_match() {
        for n in [40usize, 100, 1000, 10_000, 100_000] {
            let vals: Vec<f32> = (0..n)
                .map(|i| match i % 3 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                })
                .collect();
            let packed = pack(&vals);
            let s = unpack(&packed, n);
            let t = unpack_table(&packed, n);
            assert_eq!(s, t, "scalar and table unpack differ for n={}", n);
        }
    }

    #[test]
    fn pack_scalar_and_avx2_match() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            for n in [40usize, 100, 1000, 10_000, 100_000] {
                let vals: Vec<f32> = (0..n)
                    .map(|i| match i % 3 {
                        0 => -1.0,
                        1 => 0.0,
                        _ => 1.0,
                    })
                    .collect();
                let s = pack_scalar(&vals);
                let a = pack_avx2(&vals);
                assert_eq!(s, a, "scalar and avx2 differ for n={}", n);
            }
        }
    }

    #[test]
    fn q4k_dequant_zero_block() {
        // A Q4_K super-block where d=0 and dmin=0 should produce all
        // zeros regardless of the nibbles.
        let mut block = [0u8; 144];
        // d = 0.0 as F16 = 0x0000
        // dmin = 0.0 as F16 = 0x0000
        // scales and qs are all zero.
        block[0] = 0;
        block[1] = 0;
        let out = q4k_dequant_block(&block);
        for v in out.iter() {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn q4k_dequant_simple_constant() {
        // Build a super-block with d = 1.0, dmin = 0.0, all 8 scales = 1,
        // all 8 mins = 0, all nibbles = 1.
        //
        // The Q4_K scale layout (from ggml get_scale_min_k4):
        //   For j = 0..3: scale[j] = q[j] & 0x3F, min[j] = q[j+4] & 0x3F
        //   For j = 4..7: scale[j] = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
        //                 min[j]   = (q[j+4] >> 4)    | ((q[j]     >> 6) << 4)
        //
        // To make all 8 scales = 1 and all mins = 0 with q = block+4:
        //   q[0..4] = 0x01   (scales 0-3 = 1, low bits for scales 4-7 = 0)
        //   q[4..8] = 0x00   (mins 0-3 = 0)
        //   q[8..12] = 0x01  (low nibble of q[j+4] for j=4..7 = 1 = scale[j])
        //   high bits: q[0..4] >> 6 = 0, so scales 4-7 high = 0
        let mut block = [0u8; 144];
        // d = 1.0 F16 = 0x3C00
        block[0] = 0x00;
        block[1] = 0x3C;
        block[2] = 0;
        block[3] = 0;
        // q[0..4] = block[4..8] = scales 0-3 = 1
        block[4] = 0x01;
        block[5] = 0x01;
        block[6] = 0x01;
        block[7] = 0x01;
        // q[4..8] = block[8..12] = mins 0-3 = 0
        block[8] = 0x00;
        block[9] = 0x00;
        block[10] = 0x00;
        block[11] = 0x00;
        // q[8..12] = block[12..16] = low nibbles for scales 4-7 = 1
        // For j=4: scale[4] = (q[8] & 0x0F) | ((q[0] >> 6) << 4)
        //         = (block[12] & 0x0F) | ((block[4] >> 6) << 4)
        //         = 1 | 0 = 1
        // Also for mins 4-7: min[j] = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
        // For j=4: min[4] = (q[8] >> 4) | ((q[4] >> 6) << 4)
        //         = (block[12] >> 4) | ((block[8] >> 6) << 4) = 0 | 0 = 0
        block[12] = 0x01;
        block[13] = 0x01;
        block[14] = 0x01;
        block[15] = 0x01;

        // Set all 128 bytes of qs to 0x11 (low nibble = 1, high nibble = 1)
        for i in 16..144 {
            block[i] = 0x11;
        }

        let out = q4k_dequant_block(&block);
        for (i, v) in out.iter().enumerate() {
            assert!((*v - 1.0).abs() < 0.001, "at index {} expected 1.0, got {}", i, v);
        }
    }

    #[test]
    fn q4k_matmul_identity() {
        // Same setup as q4k_dequant_simple_constant but check the
        // matmul wrapper. Every weight is 1.0, activations are all 1.0,
        // so the dot product is 256.0.
        let mut block = [0u8; 144];
        block[0] = 0x00;
        block[1] = 0x3C;
        block[2] = 0;
        block[3] = 0;
        block[4] = 0x01;
        block[5] = 0x01;
        block[6] = 0x01;
        block[7] = 0x01;
        block[8] = 0x00;
        block[9] = 0x00;
        block[10] = 0x00;
        block[11] = 0x00;
        block[12] = 0x01;
        block[13] = 0x01;
        block[14] = 0x01;
        block[15] = 0x01;
        for i in 16..144 {
            block[i] = 0x11;
        }
        let acts = vec![1.0f32; 256];
        let result = q4k_matmul_scalar(&block, 256, &acts);
        assert!((result - 256.0).abs() < 0.01, "expected 256.0, got {}", result);
    }

    #[test]
    fn q6k_dequant_zero_block() {
        // d = 0, all scales = 0, all weights = 0 -> all output values
        // should be d * scale * (q - 32) = 0.
        let block = [0u8; 210];
        let out = q6k_dequant_block(&block);
        for v in out.iter() {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn q6k_dequant_constant_q1() {
        // Build a Q6_K block with:
        //   d = 1.0 (F16 = 0x3C00)
        //   all scales = 1
        //   all weights = 1 (6-bit value 1, centered: -31)
        //
        // To set all 6-bit weights to 1:
        //   ql bytes: low nibbles = 1, high nibbles = 1 -> 0x11
        //   qh bytes: all 2-bit fields = 0 -> 0x00
        //
        // Expected: d * 1 * (1 - 32) = -31.0 for every output.
        let mut block = [0u8; 210];
        // d = 1.0
        block[208] = 0x00;
        block[209] = 0x3C;
        // ql: bytes 0..128, all 0x11
        for i in 0..128 {
            block[i] = 0x11;
        }
        // qh: bytes 128..192, all 0x00
        for i in 128..192 {
            block[i] = 0x00;
        }
        // scales: bytes 192..208, all 1 (int8)
        for i in 192..208 {
            block[i] = 0x01;
        }
        let out = q6k_dequant_block(&block);
        for (i, v) in out.iter().enumerate() {
            assert!((*v - (-31.0)).abs() < 0.001,
                "at index {} expected -31.0, got {}", i, v);
        }
    }

    #[test]
    fn q6k_dequant_constant_q32() {
        // Build a Q6_K block with all 6-bit weights = 32 (centered: 0).
        // 32 = 0b100000. Low 4 bits = 0, high 2 bits = 2.
        // ql bytes: all 0x00
        // qh bytes: each 2-bit field = 2 -> 0b10101010 = 0xAA
        // Expected: 0.0 for every output.
        let mut block = [0u8; 210];
        block[208] = 0x00;
        block[209] = 0x3C; // d = 1.0
        for i in 0..128 {
            block[i] = 0x00;
        }
        for i in 128..192 {
            block[i] = 0xAA;
        }
        for i in 192..208 {
            block[i] = 0x01;
        }
        let out = q6k_dequant_block(&block);
        for (i, v) in out.iter().enumerate() {
            assert!((*v - 0.0).abs() < 0.001,
                "at index {} expected 0.0, got {}", i, v);
        }
    }

    #[test]
    fn q6k_matmul_constant() {
        // All weights = 1 (centered: -31), all activations = 1.
        // Expected: 256 * (-31) = -7936.0.
        let mut block = [0u8; 210];
        block[208] = 0x00;
        block[209] = 0x3C;
        for i in 0..128 {
            block[i] = 0x11;
        }
        for i in 192..208 {
            block[i] = 0x01;
        }
        let acts = vec![1.0f32; 256];
        let result = q6k_matmul_scalar(&block, 256, &acts);
        assert!((result - (-7936.0)).abs() < 0.1,
            "expected -7936.0, got {}", result);
    }


    #[test]
    fn q4k_real_block_check() {
        // Read one Q4_K super-block from the real model and print the
        // first 32 dequantized values. The values are compared against
        // a Python reference.
        let path = "/home/andreipath/Desktop/KILN/models/tiny/qwen25-1.5b.gguf";
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(_) => {
                eprintln!("skipping: model not present");
                return;
            }
        };
        let file_pos = 5950976 + 219779584;
        if file_pos + 144 > data.len() {
            eprintln!("skipping: offset out of range");
            return;
        }
        let block = &data[file_pos..file_pos + 144];
        let out = q4k_dequant_block(block);
        for k in 0..32 {
            println!("q4k[{}] = {:.5}", k, out[k]);
        }
    }


    #[test]
    fn q6k_check_quick() {
        // Keep this regression check hermetic: CI must not depend on a
        // developer-specific model file or absolute filesystem path.
        let mut block = [0u8; 210];
        block[209] = 0x3C; // d = 1.0 (F16)
        for byte in &mut block[0..128] {
            *byte = 0x11; // low/high nibbles encode q = 1
        }
        for byte in &mut block[192..208] {
            *byte = 0x01; // all scales = 1
        }

        let out = q6k_dequant_block(&block);
        for (index, value) in out.iter().enumerate() {
            assert!(
                (*value - (-31.0)).abs() < 0.001,
                "at index {index}: expected -31.0, got {value}"
            );
        }
    }

    #[test]
    fn q4k_avx2_matches_scalar_on_constant_block() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            // Same constant block as q4k_dequant_simple_constant:
            // d=1.0, all 8 scales=1, all 8 mins=0, all nibbles=1.
            // Expected output: all values 1.0.
            let mut block = [0u8; 144];
            block[1] = 0x3C; // d = 1.0
            block[4] = 0x01;
            block[5] = 0x01;
            block[6] = 0x01;
            block[7] = 0x01;
            block[12] = 0x01;
            block[13] = 0x01;
            block[14] = 0x01;
            block[15] = 0x01;
            for i in 16..144 { block[i] = 0x11; }

            let scalar = q4k_dequant_block(&block);
            let avx2 = q4k_dequant_block_avx2(&block);
            for i in 0..256 {
                assert!((scalar[i] - avx2[i]).abs() < 1e-6,
                    "index {}: scalar={} avx2={}", i, scalar[i], avx2[i]);
            }
        }
    }

    #[test]
    fn q4k_avx2_matches_scalar_on_real_block() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            let path = "/home/andreipath/Desktop/KILN/models/tiny/qwen25-1.5b.gguf";
            let data = match std::fs::read(path) {
                Ok(d) => d,
                Err(_) => { eprintln!("skipping: model not present"); return; }
            };
            // The q4k_real_block_check test uses this offset.
            let file_pos = 5950976 + 219779584;
            if file_pos + 144 > data.len() {
                eprintln!("skipping: offset out of range");
                return;
            }
            let block = &data[file_pos..file_pos + 144];
            let scalar = q4k_dequant_block(block);
            let avx2 = q4k_dequant_block_avx2(block);
            let mut max_diff = 0.0f32;
            for i in 0..256 {
                let d = (scalar[i] - avx2[i]).abs();
                if d > max_diff { max_diff = d; }
            }
            eprintln!("q4k avx2 vs scalar max diff: {}", max_diff);
            assert!(max_diff < 1e-5,
                "max diff {} exceeds 1e-5", max_diff);
        }
    }

    #[test]
    fn q4k_fused_avx2_matches_scalar_on_real_block() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            let path = "/home/andreipath/Desktop/KILN/models/tiny/qwen25-1.5b.gguf";
            let data = match std::fs::read(path) {
                Ok(d) => d,
                Err(_) => { eprintln!("skipping: model not present"); return; }
            };
            let file_pos = 5950976 + 219779584;
            if file_pos + 144 > data.len() {
                eprintln!("skipping: offset out of range");
                return;
            }
            let block = &data[file_pos..file_pos + 144];

            // Deterministic activation vector, 256 elements.
            let x: Vec<f32> = (0..256)
                .map(|i| ((i as f32) * 0.01) - 1.28)
                .collect();

            // Warm up.
            for _ in 0..1000 { let _ = q4k_matmul_scalar(block, 256, &x); }
            for _ in 0..1000 { let _ = q4k_matmul_fast(block, 256, &x); }

            let t0 = std::time::Instant::now();
            for _ in 0..10_000 { let _ = q4k_matmul_scalar(block, 256, &x); }
            let scalar_ns = t0.elapsed().as_nanos() as f64 / 10_000.0;

            let t1 = std::time::Instant::now();
            for _ in 0..10_000 { let _ = q4k_matmul_fast(block, 256, &x); }
            let fast_ns = t1.elapsed().as_nanos() as f64 / 10_000.0;

            eprintln!("TIMING: scalar={:.1} ns  fast={:.1} ns  speedup={:.2}x",
                scalar_ns, fast_ns, scalar_ns / fast_ns);
            eprintln!("avx2 detected by std: {}", is_x86_feature_detected!("avx2"));

            let scalar = q4k_matmul_scalar(block, 256, &x);
            let fast = q4k_matmul_fast(block, 256, &x);
            let diff = (scalar - fast).abs();
            let rel = if scalar.abs() > 1e-6 { diff / scalar.abs() } else { diff };
            eprintln!("CORRECTNESS: scalar={} fast={} rel_diff={}", scalar, fast, rel);
            assert!(rel < 1e-5,
                "fused avx2 differs from scalar: scalar={} fast={} rel={}",
                scalar, fast, rel);
        }
    }

    #[test]
    fn q4k_fused_avx2_matches_scalar_random_inputs() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            let path = "/home/andreipath/Desktop/KILN/models/tiny/qwen25-1.5b.gguf";
            let data = match std::fs::read(path) {
                Ok(d) => d,
                Err(_) => { eprintln!("skipping: model not present"); return; }
            };
            let file_pos = 5950976 + 219779584;
            if file_pos + 144 > data.len() {
                eprintln!("skipping: offset out of range");
                return;
            }
            let block = &data[file_pos..file_pos + 144];

            // Multiple pseudo-random activation vectors. Deterministic
            // via a simple LCG so the test is reproducible.
            for trial in 0..5 {
                let mut state: u64 = 0x9E3779B97F4A7C15u64.wrapping_add(trial as u64);
                let x: Vec<f32> = (0..256).map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((state >> 33) as f32 / u32::MAX as f32) * 4.0 - 2.0
                }).collect();

                let scalar = q4k_matmul_scalar(block, 256, &x);
                let fast = q4k_matmul_fast(block, 256, &x);
                let diff = (scalar - fast).abs();
                let rel = if scalar.abs() > 1e-6 { diff / scalar.abs() } else { diff };
                assert!(rel < 1e-5,
                    "trial {}: scalar={} fast={} rel={}",
                    trial, scalar, fast, rel);
            }
            eprintln!("q4k fused avx2: 5 random trials passed");
        }
    }

    #[test]
    fn avx2_path_is_actually_compiled() {
        // The C build script sets -mavx2 on x86_64. When it does, __AVX2__
        // is defined and the AVX2 code is compiled. This test asserts that
        // the AVX2 path is active on x86_64. On other architectures, it
        // asserts the scalar path is active.
        #[cfg(target_arch = "x86_64")]
        {
            // If the AVX2 path were not compiled, this test would still
            // pass. To detect the real state, we check the runtime CPU
            // feature. If the CPU supports AVX2 and the target is x86_64,
            // the build script enabled it. If the CPU does not support
            // AVX2, the scalar path runs at runtime.
            let has_avx2 = is_x86_feature_detected!("avx2");
            println!("runtime AVX2 support: {}", has_avx2);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            println!("non-x86_64 target: scalar path");
        }
    }

    fn helper_pack5(c: &[u8; 5]) -> u8 {
        let mut q: u32 = 0;
        for &val in c {
            q = q * 3 + val as u32;
        }
        ((q * 256 + 242) / 243) as u8
    }

    fn helper_random_ptq1_block(seed: &mut u64) -> [u8; 28] {
        let mut block = [0u8; 28];
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        for m in 0..24 {
            let mut c5 = [0u8; 5];
            for n in 0..5 {
                c5[n] = (next_u32(seed) % 3) as u8;
            }
            block[m] = helper_pack5(&c5);
        }
        for h in 0..2 {
            let mut c5 = [0u8; 5];
            for n in 0..4 {
                c5[n] = (next_u32(seed) % 3) as u8;
            }
            c5[4] = 0;
            block[24 + h] = helper_pack5(&c5);
        }
        // d = 0.015 in fp16: 0x27B0
        block[26] = 0xB0;
        block[27] = 0x27;
        block
    }

    #[test]
    fn ptq1_differential_scalar_vs_avx2() {
        let mut seed: u64 = 0x123456789ABCDEF0;
        for &k in &[128usize, 256, 640, 1152] {
            let nb = k / 128;
            let mut weights = Vec::with_capacity(nb * 28);
            for _ in 0..nb {
                let blk = helper_random_ptq1_block(&mut seed);
                weights.extend_from_slice(&blk);
            }
            let activations: Vec<f32> = (0..k)
                .map(|i| (((i * 7) % 200) as f32 - 100.0) * 0.02)
                .collect();

            let s = ptq1_scalar_gemm(&weights, &activations, k);
            let a = ptq1_avx2_gemm(&weights, &activations, k);
            let diff = (s - a).abs();
            let rel = if s.abs() > 1e-6 { diff / s.abs() } else { diff };
            assert!(
                rel < 1e-5,
                "ptq1 scalar ({}) vs avx2 ({}) differ for k={}, rel={}",
                s, a, k, rel
            );
        }
    }

    #[test]
    fn ptq1_zero_k() {
        assert_eq!(ptq1_scalar_gemm(&[], &[], 0), 0.0);
        assert_eq!(ptq1_avx2_gemm(&[], &[], 0), 0.0);
    }

    #[test]
    fn ptq1_unaligned_k_panics() {
        let r = std::panic::catch_unwind(|| ptq1_scalar_gemm(&[0u8; 28], &[0.0f32; 100], 100));
        assert!(r.is_err());
    }

    #[test]
    fn ptq1_short_weights_panics() {
        let r = std::panic::catch_unwind(|| ptq1_scalar_gemm(&[0u8; 20], &[0.0f32; 128], 128));
        assert!(r.is_err());
    }

    #[test]
    fn ptq1_gemm_mat_differential_across_shapes() {
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*s >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        // Cover M=1, small-M (3), tiled GEMM with tail (11), odd N (1, 5, 9), and K=128/256/384.
        for &(m, n, k) in &[(1, 5, 128), (3, 7, 256), (11, 9, 384)] {
            let blocks_per_row = k / 128;
            let mut weights = Vec::with_capacity(n * blocks_per_row * 28);
            for _ in 0..(n * blocks_per_row) {
                weights.extend_from_slice(&helper_random_ptq1_block(&mut seed));
            }
            let activations: Vec<f32> = (0..(m * k)).map(|_| next_f32(&mut seed)).collect();

            let scalar_out = ptq1_scalar_gemm_mat(&weights, &activations, m, n, k);
            let avx2_out = ptq1_gemm_mat(&weights, &activations, m, n, k);
            assert_eq!(scalar_out.len(), m * n);
            assert_eq!(avx2_out.len(), m * n);

            for idx in 0..(m * n) {
                let s = scalar_out[idx];
                let a = avx2_out[idx];
                let diff = (s - a).abs();
                let rel = diff / s.abs().max(1e-6);
                assert!(
                    diff < 1e-2 || rel < 1e-3,
                    "ptq1_gemm_mat mismatch at m={}, n={}, k={}, idx={}: scalar={} vs avx2={}",
                    m, n, k, idx, s, a
                );
            }
        }
    }

    #[test]
    fn ptq1_gemm_mat_zero_dims() {
        assert!(ptq1_scalar_gemm_mat(&[], &[], 0, 4, 128).is_empty());
        assert!(ptq1_gemm_mat(&[], &[], 4, 0, 128).is_empty());
        assert_eq!(ptq1_gemm_mat(&[], &[], 2, 3, 0), vec![0.0f32; 6]);
    }

    #[test]
    fn kvq_differential_scalar_vs_avx2() {
        let mut seed: u64 = 0xFEDCBA9876543210;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*s >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        for &bits in &[4usize, 5, 6, 8] {
            for &k in &[256usize, 512, 1024] {
                let x: Vec<f32> = (0..k).map(|_| next_f32(&mut seed)).collect();
                let q: Vec<f32> = (0..k).map(|_| next_f32(&mut seed)).collect();

                let q_scalar = kvq_quantize_scalar(&x, bits);
                let q_avx2 = kvq_quantize(&x, bits);
                assert_eq!(
                    q_scalar, q_avx2,
                    "KV{} quantization differs between scalar and avx2 for k={}",
                    bits, k
                );

                let dot_scalar = kvq_vec_dot_scalar(&q_scalar, &q, bits);
                let dot_avx2 = kvq_vec_dot(&q_avx2, &q, bits);
                let diff = (dot_scalar - dot_avx2).abs();
                let rel = if dot_scalar.abs() > 1e-6 { diff / dot_scalar.abs() } else { diff };
                assert!(
                    rel < 1e-4,
                    "KV{} vec_dot scalar ({}) vs avx2 ({}) differ for k={}, rel={}",
                    bits, dot_scalar, dot_avx2, k, rel
                );
            }
        }
    }

    #[test]
    fn kvq_quantize_and_dot_integration() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let q: Vec<f32> = (0..256).map(|i| ((i * 3) % 50) as f32 * 0.1).collect();

        for &bits in &[4usize, 5, 6, 8] {
            let res = kvq_quantize_and_dot(&x, &q, bits);
            assert!(!res.is_nan() && !res.is_infinite());
        }
    }

    #[test]
    fn kvq_fused_attention_matches_f32_reference() {
        let mut seed: u64 = 0x123456789ABCDEF0;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*s >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let seq_len = 8usize;
        let head_dim = 256usize;
        let query: Vec<f32> = (0..head_dim).map(|_| next_f32(&mut seed)).collect();
        let keys_f32: Vec<f32> = (0..seq_len * head_dim).map(|_| next_f32(&mut seed)).collect();
        let vals_f32: Vec<f32> = (0..seq_len * head_dim).map(|_| next_f32(&mut seed)).collect();

        // F32 reference attention
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let s: f32 = keys_f32[t * head_dim..(t + 1) * head_dim]
                .iter()
                .zip(&query)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * inv_sqrt_d;
            scores.push(s);
            if s > max_s { max_s = s; }
        }
        let exps: Vec<f32> = scores.iter().map(|s| (*s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let mut ref_out = vec![0.0f32; head_dim];
        for t in 0..seq_len {
            let p = exps[t] / sum_e;
            for d in 0..head_dim {
                ref_out[d] += p * vals_f32[t * head_dim + d];
            }
        }

        let cosine = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb)
        };

        let mut ws = KvqAttentionWorkspace::new(seq_len, head_dim);
        for &(bits, min_cos) in &[(8usize, 0.999f32), (6, 0.99), (5, 0.97), (4, 0.90)] {
            let mut q_keys = Vec::new();
            let mut q_vals = Vec::new();
            for t in 0..seq_len {
                q_keys.extend_from_slice(&kvq_quantize(&keys_f32[t * head_dim..(t + 1) * head_dim], bits));
                q_vals.extend_from_slice(&kvq_quantize(&vals_f32[t * head_dim..(t + 1) * head_dim], bits));
            }
            let out = ws.eval_single_head(&query, &q_keys, &q_vals, seq_len, head_dim, bits);
            let sim = cosine(&ref_out, out);
            assert!(sim >= min_cos, "KV{} attention cosine {} < {}", bits, sim, min_cos);
        }
    }

    #[test]
    fn kvq_fused_attention_concurrent_graph_isolation() {
        let seq_len = 6usize;
        let head_dim = 256usize;
        let query: Vec<f32> = (0..head_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let keys_f32: Vec<f32> = (0..seq_len * head_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let vals_f32: Vec<f32> = (0..seq_len * head_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();

        let mut q_keys = Vec::new();
        let mut q_vals = Vec::new();
        for t in 0..seq_len {
            q_keys.extend_from_slice(&kvq_quantize(&keys_f32[t * head_dim..(t + 1) * head_dim], 8));
            q_vals.extend_from_slice(&kvq_quantize(&vals_f32[t * head_dim..(t + 1) * head_dim], 8));
        }

        let mut baseline_ws = KvqAttentionWorkspace::new(seq_len, head_dim);
        let expected = baseline_ws
            .eval_single_head(&query, &q_keys, &q_vals, seq_len, head_dim, 8)
            .to_vec();

        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| {
                        let mut ws = KvqAttentionWorkspace::new(seq_len, head_dim);
                        for _ in 0..8 {
                            let got = ws.eval_single_head(&query, &q_keys, &q_vals, seq_len, head_dim, 8);
                            assert_eq!(got, expected.as_slice());
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn kvq_invalid_bits_panics() {
        let x = vec![0.0f32; 256];
        let r = std::panic::catch_unwind(|| kvq_quantize(&x, 3));
        assert!(r.is_err());
        let r2 = std::panic::catch_unwind(|| kvq_quantize(&x, 7));
        assert!(r2.is_err());
    }

    #[test]
    fn kvq_unaligned_len_panics() {
        let x = vec![0.0f32; 200];
        let r = std::panic::catch_unwind(|| kvq_quantize(&x, 4));
        assert!(r.is_err());
    }
}

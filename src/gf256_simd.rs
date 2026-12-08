//! AVX2/SSSE3 GF(256) multiply kernels.
//!
//! GF(256) multiplication by a constant y is computed with two 16-entry
//! nibble tables and `vpshufb`: for input byte x = (h<<4)|l,
//!   y*x = lo_table[l] ^ hi_table[h]
//! where lo_table[l] = mul(y,l) and hi_table[h] = mul(y, h<<4).
//! This is exact GF(2^8) arithmetic — bit-identical to the scalar tables.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::gf256;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
fn nibble_tables(y: u8) -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for i in 0..16usize {
        lo[i] = gf256::mul(y, i as u8);
        hi[i] = gf256::mul(y, (i as u8) << 4);
    }
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn muladd_avx2(vz: &mut [u8], y: u8, vx: &[u8]) {
    let n = vz.len();
    let (lo, hi) = nibble_tables(y);
    let lo_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
    let hi_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
    let nib_mask = _mm256_set1_epi8(0x0f);

    let mut i = 0usize;
    while i + 32 <= n {
        let x = _mm256_loadu_si256(vx.as_ptr().add(i) as *const __m256i);
        let xl = _mm256_and_si256(x, nib_mask);
        let xn = _mm256_and_si256(_mm256_srli_epi16(x, 4), nib_mask);
        let r = _mm256_xor_si256(_mm256_shuffle_epi8(lo_v, xl), _mm256_shuffle_epi8(hi_v, xn));
        let z = _mm256_loadu_si256(vz.as_mut_ptr().add(i) as *const __m256i);
        _mm256_storeu_si256(vz.as_mut_ptr().add(i) as *mut __m256i, _mm256_xor_si256(z, r));
        i += 32;
    }
    while i + 16 <= n {
        let x = _mm_loadu_si128(vx.as_ptr().add(i) as *const __m128i);
        let xl = _mm_and_si128(x, _mm_set1_epi8(0x0f));
        let xn = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0f));
        let r = _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_v), xl),
                              _mm_shuffle_epi8(_mm256_castsi256_si128(hi_v), xn));
        let z = _mm_loadu_si128(vz.as_ptr().add(i) as *const __m128i);
        _mm_storeu_si128(vz.as_mut_ptr().add(i) as *mut __m128i, _mm_xor_si128(z, r));
        i += 16;
    }
    while i < n {
        vz[i] ^= gf256::mul(y, vx[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_avx2(vz: &mut [u8], y: u8, vx: &[u8]) {
    let n = vz.len();
    let (lo, hi) = nibble_tables(y);
    let lo_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
    let hi_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
    let nib_mask = _mm256_set1_epi8(0x0f);

    let mut i = 0usize;
    while i + 32 <= n {
        let x = _mm256_loadu_si256(vx.as_ptr().add(i) as *const __m256i);
        let xl = _mm256_and_si256(x, nib_mask);
        let xn = _mm256_and_si256(_mm256_srli_epi16(x, 4), nib_mask);
        let r = _mm256_xor_si256(_mm256_shuffle_epi8(lo_v, xl), _mm256_shuffle_epi8(hi_v, xn));
        _mm256_storeu_si256(vz.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 32;
    }
    while i + 16 <= n {
        let x = _mm_loadu_si128(vx.as_ptr().add(i) as *const __m128i);
        let xl = _mm_and_si128(x, _mm_set1_epi8(0x0f));
        let xn = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0f));
        let r = _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_v), xl),
                              _mm_shuffle_epi8(_mm256_castsi256_si128(hi_v), xn));
        _mm_storeu_si128(vz.as_mut_ptr().add(i) as *mut __m128i, r);
        i += 16;
    }
    while i < n {
        vz[i] = gf256::mul(y, vx[i]);
        i += 1;
    }
}

/// z[] += x[] * y  (AVX2 kernel; caller guarantees avx2 + y not in {0,1})
#[target_feature(enable = "avx2")]
pub unsafe fn muladd_mem(vz: &mut [u8], y: u8, vx: &[u8]) {
    muladd_avx2(vz, y, vx)
}

/// z[] = x[] * y  (AVX2 kernel; caller guarantees avx2 + y not in {0,1})
#[target_feature(enable = "avx2")]
pub unsafe fn mul_mem_dispatch(vz: &mut [u8], y: u8, vx: &[u8]) {
    mul_avx2(vz, y, vx)
}


//------------------------------------------------------------------------------
// 4-source XOR: z[] = a[] ^ b[] ^ c[] ^ d[]

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor4set_avx2(vz: &mut [u8], a: &[u8], b: &[u8], c: &[u8], d: &[u8]) {
    let n = vz.len();
    let mut i = 0usize;
    while i + 128 <= n {
        for k in 0..4 {
            let j = i + k * 32;
            let x0 = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
            let x1 = _mm256_loadu_si256(b.as_ptr().add(j) as *const __m256i);
            let x2 = _mm256_loadu_si256(c.as_ptr().add(j) as *const __m256i);
            let x3 = _mm256_loadu_si256(d.as_ptr().add(j) as *const __m256i);
            let r = _mm256_xor_si256(_mm256_xor_si256(x0, x1), _mm256_xor_si256(x2, x3));
            _mm256_storeu_si256(vz.as_mut_ptr().add(j) as *mut __m256i, r);
        }
        i += 128;
    }
    while i + 32 <= n {
        let x0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let x1 = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let x2 = _mm256_loadu_si256(c.as_ptr().add(i) as *const __m256i);
        let x3 = _mm256_loadu_si256(d.as_ptr().add(i) as *const __m256i);
        let r = _mm256_xor_si256(_mm256_xor_si256(x0, x1), _mm256_xor_si256(x2, x3));
        _mm256_storeu_si256(vz.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 32;
    }
    while i < n {
        vz[i] = a[i] ^ b[i] ^ c[i] ^ d[i];
        i += 1;
    }
}

/// z[] = a[] ^ b[] ^ c[] ^ d[]  (AVX2 kernel)
#[target_feature(enable = "avx2")]
pub unsafe fn xor4set_mem(vz: &mut [u8], a: &[u8], b: &[u8], c: &[u8], d: &[u8]) {
    xor4set_avx2(vz, a, b, c, d)
}

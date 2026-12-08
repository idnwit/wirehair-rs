//! GF(256) math module — port of gf256.cpp/gf256.h.
//!
//! Field polynomial: GF256_GEN_POLY[3] = 0xA6 -> poly = (0xA6 << 1) | 1 = 0x14D.
//! Addition is XOR.  Multiplication uses log/exp tables, identical to the C
//! implementation, so results are bit-identical.

/// Irreducible generator polynomials (same list as C).
const GF256_GEN_POLY: [u8; 16] = [
    0x8e, 0x95, 0x96, 0xa6, 0xaf, 0xb1, 0xb2, 0xb4,
    0xb8, 0xc3, 0xc6, 0xd4, 0xe1, 0xe7, 0xf3, 0xfa,
];

const DEFAULT_POLYNOMIAL_INDEX: usize = 3;

/// Build the full table set at compile time.
pub struct Gf256Tables {
    /// mul[y * 256 + x] = x * y   (y is the constant-multiplier row)
    pub mul: [[u8; 256]; 256],
    /// div[y * 256 + x] = x / y
    pub div: [[u8; 256]; 256],
    pub inv: [u8; 256],
    pub sqr: [u8; 256],
    pub log: [u16; 256],
    /// EXP table: 4*255+1 entries like the C code
    pub exp: [u8; 1025],
    /// Nibble tables for bulk multiply: lo[y][x] = (x * y) for x in 0..16,
    /// hi[y][x] = ((x << 4) * y).  Same layout the SSSE3 pshufb path uses.
    pub table_lo: [[u8; 16]; 256],
    pub table_hi: [[u8; 16]; 256],
    /// GFNI affine matrices (kept for parity; used by future GFNI kernels)
    pub gfni_mul_matrix: [u64; 256],
}

const fn build_tables() -> Gf256Tables {
    let polynomial = ((GF256_GEN_POLY[DEFAULT_POLYNOMIAL_INDEX] as u16) << 1) | 1;

    let mut exp = [0u8; 1025];
    let mut log = [0u16; 256];

    log[0] = 512;
    exp[0] = 1;
    let mut jj = 1usize;
    while jj < 255 {
        let mut next = (exp[jj - 1] as u16) * 2;
        if next >= 256 {
            next ^= polynomial;
        }
        exp[jj] = next as u8;
        log[next as usize] = jj as u16;
        jj += 1;
    }
    exp[255] = exp[0];
    log[exp[255] as usize] = 255;
    let mut jj = 256usize;
    while jj < 510 {
        exp[jj] = exp[jj % 255];
        jj += 1;
    }
    exp[510] = 1;
    jj = 511;
    while jj < 1020 {
        exp[jj] = 0;
        jj += 1;
    }
    // entries 1020..1024 remain zero (C leaves them zero too)

    let mut mul = [[0u8; 256]; 256];
    let mut div = [[0u8; 256]; 256];

    // y = 0 row already zeroed
    let mut y = 1usize;
    while y < 256 {
        let log_y = log[y] as u8;
        let log_yn = 255u8.wrapping_sub(log_y);
        mul[y] = [0u8; 256];
        div[y] = [0u8; 256];
        let mut x = 1usize;
        while x < 256 {
            let log_x = log[x];
            mul[y][x] = exp[(log_x + log_y as u16) as usize];
            div[y][x] = exp[(log_x + log_yn as u16) as usize];
            x += 1;
        }
        y += 1;
    }

    let mut inv = [0u8; 256];
    let mut sqr = [0u8; 256];
    let mut x = 0usize;
    while x < 256 {
        // gf256_div(1, x) == div[x * 256 + 1]
        inv[x] = div[x][1];
        sqr[x] = mul[x][x];
        x += 1;
    }

    let mut table_lo = [[0u8; 16]; 256];
    let mut table_hi = [[0u8; 16]; 256];
    let mut y = 0usize;
    while y < 256 {
        let mut x = 0usize;
        while x < 16 {
            table_lo[y][x] = mul[y][x];
            table_hi[y][x] = mul[y][x << 4];
            x += 1;
        }
        y += 1;
    }

    // GFNI affine matrices for parity with the C tables.
    let mut gfni_mul_matrix = [0u64; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut m = 0u64;
        let mut i = 0usize; // input bit index
        while i < 8 {
            let p = mul[c][1usize << i];
            let mut j = 0usize; // output bit index
            while j < 8 {
                if (p >> j) & 1 != 0 {
                    m |= 1u64 << (8 * (7 - j) + i);
                }
                j += 1;
            }
            i += 1;
        }
        gfni_mul_matrix[c] = m;
        c += 1;
    }

    Gf256Tables {
        mul,
        div,
        inv,
        sqr,
        log,
        exp,
        table_lo,
        table_hi,
        gfni_mul_matrix,
    }
}

static TABLES: Gf256Tables = build_tables();

#[inline(always)]
pub fn add(x: u8, y: u8) -> u8 {
    x ^ y
}

#[inline(always)]
pub fn mul(x: u8, y: u8) -> u8 {
    TABLES.mul[y as usize][x as usize]
}

#[inline(always)]
pub fn div(x: u8, y: u8) -> u8 {
    TABLES.div[y as usize][x as usize]
}

#[inline(always)]
pub fn inv(x: u8) -> u8 {
    TABLES.inv[x as usize]
}

#[inline(always)]
pub fn sqr(x: u8) -> u8 {
    TABLES.sqr[x as usize]
}

//------------------------------------------------------------------------------
// Bulk memory operations
//
// All of these are pure GF(256) arithmetic, so any evaluation order yields
// identical bytes.  XOR is associative/commutative; multiplication by a
// constant is deterministic.

/// Swap two memory buffers in-place (same as gf256_memswap).
#[inline]
pub fn memswap(vx: &mut [u8], vy: &mut [u8]) {
    debug_assert_eq!(vx.len(), vy.len());
    vx.swap_with_slice(vy);
}

/// z[] += y[]  (in-place XOR into first arg's buffer via two slices)
#[inline]
pub fn add_mem(vx: &mut [u8], vy: &[u8]) {
    debug_assert_eq!(vx.len(), vy.len());
    for (a, b) in vx.iter_mut().zip(vy.iter()) {
        *a ^= *b;
    }
}

/// z[] += x[] + y[]  where z aliases x or y is NOT allowed by C restrict;
/// we take three disjoint-enough slices: caller guarantees semantics.
/// In Rust we implement as: out += x ^ y.
#[inline]
pub fn add2_mem(vz: &mut [u8], vx: &[u8], vy: &[u8]) {
    debug_assert_eq!(vz.len(), vx.len());
    debug_assert_eq!(vz.len(), vy.len());
    for i in 0..vz.len() {
        vz[i] ^= vx[i] ^ vy[i];
    }
}

/// z[] += srcs[0][] + ... + srcs[src_count-1][]
#[inline]
pub fn add_multi_mem(vz: &mut [u8], srcs: &[&[u8]]) {
    let bytes = vz.len();
    for s in srcs {
        debug_assert_eq!(s.len(), bytes);
        add_mem(vz, s);
    }
}

/// z[] = x[] + y[]
#[inline]
pub fn addset_mem(vz: &mut [u8], vx: &[u8], vy: &[u8]) {
    debug_assert_eq!(vz.len(), vx.len());
    debug_assert_eq!(vz.len(), vy.len());
    for i in 0..vz.len() {
        vz[i] = vx[i] ^ vy[i];
    }
}

/// z[] = srcs[0][] + ... + srcs[src_count-1][]  (non-positive count = noop)
pub fn addset_multi_mem(vz: &mut [u8], srcs: &[&[u8]]) {
    if srcs.is_empty() {
        return;
    }
    vz.copy_from_slice(srcs[0]);
    for s in &srcs[1..] {
        add_mem(vz, s);
    }
}

/// z[] = x[] * y   (vz may alias vx)
pub fn mul_mem_scalar(vz: &mut [u8], vx: &[u8], y: u8) {
    if y == 0 {
        vz.fill(0);
        return;
    }
    if y == 1 {
        vz.copy_from_slice(vx);
        return;
    }
    let table = &TABLES.mul[y as usize];
    for (d, &s) in vz.iter_mut().zip(vx.iter()) {
        *d = table[s as usize];
    }
}

/// z[] += x[] * y
pub fn muladd_mem_scalar(vz: &mut [u8], y: u8, vx: &[u8]) {
    if y == 0 {
        return;
    }
    if y == 1 {
        add_mem(vz, vx);
        return;
    }
    let table = &TABLES.mul[y as usize];
    for (d, &s) in vz.iter_mut().zip(vx.iter()) {
        *d ^= table[s as usize];
    }
}

/// destinations[j][] += source[] * scales[j]
pub fn muladd_multi_mem(
    destinations: &mut [&mut [u8]],
    scales: &[u8],
    source: &[u8],
) {
    debug_assert_eq!(destinations.len(), scales.len());
    for (dest, &scale) in destinations.iter_mut().zip(scales.iter()) {
        muladd_mem(dest, scale, source);
    }
}

/// destination[] = sum(sources[j][] * scales[j])
///
/// All source ranges may overlap each other; destination must not overlap
/// sources.  We copy sources to a temporary only when needed — but to keep
/// zero-allocation in the common path, accumulate pairwise: first compute
/// scaled copy of source[0] into dest, then muladd the rest.
pub fn mulset_multi_mem(
    destination: &mut [u8],
    sources: &[&[u8]],
    scales: &[u8],
) {
    debug_assert_eq!(sources.len(), scales.len());
    if sources.is_empty() {
        return;
    }
    // Fast path: if the first scale is nonzero we still need a temp because
    // destination may not alias source[0]; C requires non-overlap so we can
    // write directly after zeroing via the scaled copy.
    mul_mem(destination, sources[0], scales[0]);
    for (s, &scale) in sources[1..].iter().zip(scales[1..].iter()) {
        muladd_mem(destination, scale, s);
    }
}

/// z[] /= y in place.  Equivalent to div_mem(v, v, y) without aliasing.
pub fn div_mem_inplace(v: &mut [u8], y: u8) {
    let inv_y = if y == 1 { 1 } else { TABLES.inv[y as usize] };
    let table = &TABLES.mul[inv_y as usize];
    for d in v.iter_mut() {
        *d = table[*d as usize];
    }
}

/// z[] /= y  == z[] *= 1/y  (vz may alias vx).  Implemented via slice copy
/// semantics matching gf256_div_mem.
pub fn div_mem(vz: &mut [u8], vx: &[u8], y: u8) {
    let inv_y = if y == 1 { 1 } else { TABLES.inv[y as usize] };
    // In-place safe: if vz aliases vx this still works since we read then write
    // each byte once.
    let table = &TABLES.mul[inv_y as usize];
    for (d, &s) in vz.iter_mut().zip(vx.iter()) {
        *d = table[s as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_sanity() {
        // Generator 2 should have order 255
        let mut x = 1u8;
        for i in 0..255 {
            assert_eq!(TABLES.exp[i], x);
            x = mul(x, 2);
        }
        assert_eq!(x, 1);
        // a*(b/c) == a*b/c spot checks
        for &a in &[0u8, 1, 2, 3, 57, 255] {
            for &b in &[1u8, 5, 200] {
                for &c in &[1u8, 7, 254] {
                    assert_eq!(mul(div(a, c), b), div(mul(a, b), c));
                }
            }
        }
        assert_eq!(mul(0x12, 0x34), {
            // verify against direct polynomial multiply mod 0x14D
            let mut aa = 0x12u16;
            let mut bb = 0x34u16;
            let mut r = 0u16;
            while bb != 0 {
                if bb & 1 != 0 { r ^= aa; }
                bb >>= 1;
                aa <<= 1;
                if aa & 0x100 != 0 { aa ^= 0x14d; }
            }
            r as u8
        });
    }
}

/// z[] = x[] * y  — dispatches to AVX2 kernel when available.
#[inline]
pub fn mul_mem(vz: &mut [u8], vx: &[u8], y: u8) {
    if y != 0 && y != 1 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { crate::gf256_simd::mul_mem_dispatch(vz, y, vx) };
                return;
            }
        }
    }
    mul_mem_scalar(vz, vx, y);
}

/// z[] += x[] * y — dispatches to AVX2 kernel when available.
#[inline]
pub fn muladd_mem(vz: &mut [u8], y: u8, vx: &[u8]) {
    if y != 0 && y != 1 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { crate::gf256_simd::muladd_mem(vz, y, vx) };
                return;
            }
        }
    }
    muladd_mem_scalar(vz, y, vx);
}


/// z[] = a[] ^ b[] ^ c[] ^ d[] — fused single-pass XOR (AVX2 dispatch).
#[inline]
pub fn xor4set_mem(vz: &mut [u8], a: &[u8], b: &[u8], c: &[u8], d: &[u8]) {
    debug_assert_eq!(vz.len(), a.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && vz.len() >= 128 {
            unsafe { crate::gf256_simd::xor4set_mem(vz, a, b, c, d) };
            return;
        }
    }
    for i in 0..vz.len() {
        vz[i] = a[i] ^ b[i] ^ c[i] ^ d[i];
    }
}

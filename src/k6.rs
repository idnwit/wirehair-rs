//! Rust port of `codec/WirehairK6*` — the K6 GF(256) codec with the fixed
//! 39936-byte Thue-Morse lookup table.  Byte-identical to the C reference.

use crate::gf256;
use crate::k6_lookup::K6_LOOKUP;

pub const K6_SOURCE_COUNT: usize = 6;
pub const K6_LOOKUP_BYTES: usize = 39936;
pub const K6_PROFILE_BYTES: usize = 32;
pub const K6_PROFILE_ID: u64 = 0x5748_324b_3654_4d31;
pub const K6_MAX_BLOCK_BYTES: u32 = 268_435_456 / 7;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum K6Status {
    Success = 0,
    NeedMore,
    InvalidInput,
    BufferTooSmall,
    UnsupportedProfile,
    InvalidDimensions,
    Conflict,
    OutOfMemory,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct K6Result {
    pub status: K6Status,
    pub bytes_required: u64,
    pub bytes_written: u64,
}

fn k6_result(status: K6Status, required: u64, written: u64) -> K6Result {
    K6Result { status, bytes_required: required, bytes_written: written }
}

//------------------------------------------------------------------------------
// Row generation (Map in WirehairK6Core.cpp)

fn parity(mut v: u32) -> u32 {
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    v & 1
}

fn apply_matrix(matrix: &[u8], vector: &mut [u8; 6]) {
    let mut result = [0u8; 6];
    for r in 0..6 {
        let mut value = gf256::mul(vector[0], matrix[r * 6]);
        for c in 1..6 {
            value ^= gf256::mul(vector[c], matrix[r * 6 + c]);
        }
        result[r] = value;
    }
    *vector = result;
}

fn map_row(id: u32) -> [u8; 6] {
    let mut output = [0u8; 6];
    if id < 1024 {
        output.copy_from_slice(&K6_LOOKUP[id as usize * 6..id as usize * 6 + 6]);
        return output;
    }
    let high = id >> 24;
    let mid17 = (id >> 17) & 127;
    let mid10 = (id >> 10) & 127;
    let low = id & 1023;
    let phase17 = parity(high);
    let phase10 = phase17 ^ parity(mid17);
    let phase0 = phase10 ^ parity(mid10);
    output.copy_from_slice(
        &K6_LOOKUP[phase0 as usize * 6144 + low as usize * 6
            ..phase0 as usize * 6144 + low as usize * 6 + 6],
    );
    if mid10 != 0 {
        apply_matrix(
            &K6_LOOKUP[12288 + phase10 as usize * 4608 + mid10 as usize * 36
                ..12288 + phase10 as usize * 4608 + mid10 as usize * 36 + 36],
            &mut output,
        );
    }
    if mid17 != 0 {
        apply_matrix(
            &K6_LOOKUP[21504 + phase17 as usize * 4608 + mid17 as usize * 36
                ..21504 + phase17 as usize * 4608 + mid17 as usize * 36 + 36],
            &mut output,
        );
    }
    if high != 0 {
        apply_matrix(&K6_LOOKUP[30720 + high as usize * 36
            ..30720 + high as usize * 36 + 36], &mut output);
    }
    output
}

//------------------------------------------------------------------------------
// Profile descriptor (32-byte little-endian "WHK6" record)

#[derive(Clone, Copy)]
struct Shape {
    message: u64,
    block: u32,
}

fn dimensions(shape: Shape) -> bool {
    shape.block != 0
        && shape.block <= K6_MAX_BLOCK_BYTES
        && (shape.block as u64) * 7 <= u64::MAX
        && shape.message > (shape.block as u64) * 5
        && shape.message <= (shape.block as u64) * 6
}

fn shape_tail(shape: Shape) -> u32 {
    (shape.message - (shape.block as u64) * 5) as u32
}

fn get(p: &[u8], off: usize, bytes: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..bytes {
        v |= (p[off + i] as u64) << (8 * i);
    }
    v
}

fn put(p: &mut [u8], off: usize, value: u64, bytes: usize) {
    for i in 0..bytes {
        p[off + i] = (value >> (8 * i)) as u8;
    }
}

fn parse_profile(profile: &[u8]) -> Result<Shape, K6Status> {
    if profile.len() != K6_PROFILE_BYTES {
        return Err(K6Status::InvalidInput);
    }
    if &profile[0..4] != b"WHK6"
        || get(profile, 4, 2) != 1
        || get(profile, 6, 2) != K6_PROFILE_BYTES as u64
        || get(profile, 8, 8) != K6_PROFILE_ID
        || get(profile, 28, 4) != 0
    {
        return Err(K6Status::UnsupportedProfile);
    }
    let shape = Shape { message: get(profile, 16, 8), block: get(profile, 24, 4) as u32 };
    if !dimensions(shape) {
        return Err(K6Status::InvalidDimensions);
    }
    Ok(shape)
}

fn encode_profile(shape: Shape) -> [u8; K6_PROFILE_BYTES] {
    let mut p = [0u8; K6_PROFILE_BYTES];
    p[0..4].copy_from_slice(b"WHK6");
    put(&mut p, 4, 1, 2);
    put(&mut p, 6, K6_PROFILE_BYTES as u64, 2);
    put(&mut p, 8, K6_PROFILE_ID, 8);
    put(&mut p, 16, shape.message, 8);
    put(&mut p, 24, shape.block as u64, 4);
    p
}

pub fn profile_validate(profile: &[u8]) -> K6Status {
    match parse_profile(profile) {
        Ok(_) => K6Status::Success,
        Err(s) => s,
    }
}

//------------------------------------------------------------------------------
// Encoder

enum Source<'a> {
    Owned(Vec<u8>),
    Borrowed(&'a [u8]),
}

impl<'a> Source<'a> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Source::Owned(v) => v,
            Source::Borrowed(s) => s,
        }
    }
}

pub struct Encoder<'a> {
    shape: Shape,
    tail_bytes: u32,
    source: Source<'a>,
    /// Zero-padded copy of the final (6th) block when tail < block.
    padding: Option<Vec<u8>>,
}

impl<'a> Encoder<'a> {
    /// Independent policy: copies `source`. Returns the encoder and the
    /// 32-byte profile descriptor.
    pub fn new(source: &'a [u8], block_bytes: u32) -> Result<(Self, [u8; K6_PROFILE_BYTES]), K6Status> {
        Self::create(source, block_bytes, true)
    }

    /// Borrowed-immutable policy: retains `source` without copying.
    pub fn new_borrowed(source: &'a [u8], block_bytes: u32) -> Result<(Self, [u8; K6_PROFILE_BYTES]), K6Status> {
        Self::create(source, block_bytes, false)
    }

    fn create(
        source: &'a [u8],
        block_bytes: u32,
        owned: bool,
    ) -> Result<(Self, [u8; K6_PROFILE_BYTES]), K6Status> {
        let shape = Shape { message: source.len() as u64, block: block_bytes };
        if !dimensions(shape) {
            return Err(K6Status::InvalidDimensions);
        }
        let tail = shape_tail(shape);
        let block = block_bytes as usize;
        let src5_off = 5 * block;
        let padding = if tail as usize != block {
            let mut p = vec![0u8; block];
            p[..tail as usize].copy_from_slice(&source[src5_off..src5_off + tail as usize]);
            Some(p)
        } else {
            None
        };
        let src = if owned { Source::Owned(source.to_vec()) } else { Source::Borrowed(source) };
        let enc = Encoder { shape, tail_bytes: tail, source: src, padding };
        Ok((enc, encode_profile(shape)))
    }

    pub fn encode_into(&self, id: u32, output: &mut [u8]) -> K6Result {
        let required = if id == 5 { self.tail_bytes as usize } else { self.shape.block as usize };
        if output.len() < required {
            return k6_result(K6Status::BufferTooSmall, required as u64, 0);
        }
        let src = self.source.as_slice();
        let block = self.shape.block as usize;
        if id < K6_SOURCE_COUNT as u32 {
            let off = id as usize * block;
            output[..required].copy_from_slice(&src[off..off + required]);
        } else {
            let coefficients = map_row(id);
            let block = self.shape.block as usize;
            let src5: &[u8] = match &self.padding {
                Some(p) => p,
                None => &src[5 * block..6 * block],
            };
            let sources: [&[u8]; 6] = [
                &src[0..block],
                &src[block..2 * block],
                &src[2 * block..3 * block],
                &src[3 * block..4 * block],
                &src[4 * block..5 * block],
                src5,
            ];
            gf256::mulset_multi_mem(output, &sources, &coefficients);
        }
        k6_result(K6Status::Success, required as u64, required as u64)
    }

    pub fn encode(&self, id: u32) -> (K6Status, Vec<u8>) {
        let required = if id == 5 { self.tail_bytes as usize } else { self.shape.block as usize };
        let mut out = vec![0u8; required];
        let r = self.encode_into(id, &mut out);
        (r.status, out)
    }
}

//------------------------------------------------------------------------------
// Decoder

pub struct Decoder {
    shape: Shape,
    tail_bytes: u32,
    block_bytes: usize,
    slab_bytes: usize,
    /// slab layout: rhs[0..6] each block_bytes, then scratch block_bytes.
    slab: Vec<u8>,
    coefficients: [[u8; 6]; 6],
    pivot_mask: u8,
    rank: u32,
    solved: bool,
    poisoned: bool,
}

impl Decoder {
    pub fn new(profile: &[u8]) -> Result<Self, K6Status> {
        let shape = parse_profile(profile)?;
        let block_bytes = shape.block as usize;
        let slab_bytes = block_bytes * 7;
        Ok(Decoder {
            shape,
            tail_bytes: shape_tail(shape),
            block_bytes,
            slab_bytes,
            slab: vec![0u8; slab_bytes],
            coefficients: [[0u8; 6]; 6],
            pivot_mask: 0,
            rank: 0,
            solved: false,
            poisoned: false,
        })
    }

    fn rhs(&self, i: usize) -> &[u8] {
        &self.slab[i * self.block_bytes..(i + 1) * self.block_bytes]
    }

    fn rhs_mut(&mut self, i: usize) -> &mut [u8] {
        let b = self.block_bytes;
        &mut self.slab[i * b..(i + 1) * b]
    }

    fn scratch(&self) -> &[u8] {
        &self.slab[6 * self.block_bytes..self.slab_bytes]
    }

    fn scratch_mut(&mut self) -> &mut [u8] {
        let b = self.block_bytes;
        &mut self.slab[6 * b..self.slab_bytes]
    }

    pub fn feed(&mut self, id: u32, input: &[u8]) -> K6Result {
        let required = if id == 5 { self.tail_bytes as usize } else { self.block_bytes };
        if input.len() != required {
            return k6_result(K6Status::InvalidInput, required as u64, 0);
        }
        if self.poisoned {
            return k6_result(K6Status::Conflict, required as u64, 0);
        }
        let mut row = map_row(id);

        // Copy input into scratch, zero-pad to block_bytes.
        {
            let bb = self.block_bytes;
            let s = self.scratch_mut();
            s[..required].copy_from_slice(input);
            if required < bb {
                s[required..bb].fill(0);
            }
        }

        // Eliminate against existing pivots.
        for p in 0..6 {
            if self.pivot_mask & (1 << p) == 0 || row[p] == 0 {
                continue;
            }
            let factor = row[p];
            let coeff_p = self.coefficients[p];
            for c in p..6 {
                row[c] ^= gf256::mul(coeff_p[c], factor);
            }
            // scratch ^= factor * rhs[p]
            let (rows, scratch) = self.slab.split_at_mut(6 * self.block_bytes);
            let rhs_p = &rows[p * self.block_bytes..(p + 1) * self.block_bytes];
            gf256::muladd_mem(scratch, factor, rhs_p);
        }

        // Find first nonzero pivot.
        let mut pivot = 0usize;
        while pivot < 6 && row[pivot] == 0 {
            pivot += 1;
        }
        if pivot == 6 {
            if self.scratch().iter().any(|&b| b != 0) {
                self.poisoned = true;
                return k6_result(K6Status::Conflict, required as u64, 0);
            }
            return k6_result(
                if self.rank == 6 { K6Status::Success } else { K6Status::NeedMore },
                required as u64,
                0,
            );
        }

        let inverse = gf256::inv(row[pivot]);
        for c in pivot..6 {
            row[c] = gf256::mul(row[c], inverse);
        }
        if inverse != 1 {
            let inv_bytes: Vec<u8> = self.slab[6 * self.block_bytes..self.slab_bytes].to_vec();
            let s = self.scratch_mut();
            gf256::mul_mem(s, &inv_bytes, inverse);
        }
        self.coefficients[pivot] = row;

        // Swap rhs[pivot] with scratch: rhs_[pivot] = scratch_; scratch_ = previous.
        // C swaps POINTERS; we swap slab regions by copying.
        let b = self.block_bytes;
        let pivot_off = pivot * b;
        let scratch_off = 6 * b;
        // swap regions pivot_off..pivot_off+b and scratch_off..scratch_off+b
        for i in 0..b {
            self.slab.swap(pivot_off + i, scratch_off + i);
        }
        self.pivot_mask |= 1 << pivot;
        self.rank += 1;
        k6_result(
            if self.rank == 6 { K6Status::Success } else { K6Status::NeedMore },
            required as u64,
            0,
        )
    }

    pub fn recover_into(&mut self, output: &mut [u8]) -> K6Result {
        let required = self.shape.message as usize;
        if output.len() < required {
            return k6_result(K6Status::BufferTooSmall, required as u64, 0);
        }
        if self.poisoned {
            return k6_result(K6Status::Conflict, required as u64, 0);
        }
        if self.rank != 6 {
            return k6_result(K6Status::NeedMore, required as u64, 0);
        }
        if !self.solved {
            // Back-substitution: for p = 5..0, eliminate column p from rows r<p.
            let b = self.block_bytes;
            for p in (0..6).rev() {
                for r in 0..p {
                    let factor = self.coefficients[r][p];
                    if factor == 0 {
                        continue;
                    }
                    // rhs[r] ^= factor * rhs[p]; coefficients[r][p] = 0
                    let (lo, hi) = self.slab.split_at_mut(p * b);
                    let a = &mut lo[r * b..(r + 1) * b];
                    let c = &hi[0..b];
                    gf256::muladd_mem(a, factor, c);
                    self.coefficients[r][p] = 0;
                }
            }
            self.solved = true;
        }
        for i in 0..6 {
            let n = if i == 5 { self.tail_bytes as usize } else { self.block_bytes };
            output[i * self.block_bytes..i * self.block_bytes + n]
                .copy_from_slice(&self.rhs(i)[..n]);
        }
        k6_result(K6Status::Success, required as u64, required as u64)
    }

    pub fn recover(&mut self) -> (K6Status, Vec<u8>) {
        let mut out = vec![0u8; self.shape.message as usize];
        let r = self.recover_into(&mut out);
        (r.status, out)
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }
}

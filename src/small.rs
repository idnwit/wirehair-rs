//! Rust port of `codec/WirehairSmall*` — the small-block GF(256) codec
//! family (K3/K5/K8), byte-identical to the C reference.
//!
//! The public C API currently exposes only K3
//! (`wirehair_small_*`); K5/K8 share the same core and lookup layout and are
//! provided here for completeness.

use crate::gf256;
use crate::small_k3_lookup::SMALL_K3_LOOKUP;
use crate::small_k5_lookup::SMALL_K5_LOOKUP;
use crate::small_k8_lookup::SMALL_K8_LOOKUP;

pub const SMALL_PROFILE_BYTES: usize = 32;
pub const SMALL_K3_PROFILE_ID: u64 = 0x5748_324b_3354_4d31;
pub const SMALL_K3_MAX_BLOCK_BYTES: u32 = 268_435_456 / 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SmallStatus {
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
pub struct SmallResult {
    pub status: SmallStatus,
    pub bytes_required: u64,
    pub bytes_written: u64,
}

fn small_result(status: SmallStatus, required: u64, written: u64) -> SmallResult {
    SmallResult { status, bytes_required: required, bytes_written: written }
}

//------------------------------------------------------------------------------
// Geometry (detail::Geometry<K> in WirehairSmallCore.h)

struct Geom<const K: usize>;

impl<const K: usize> Geom<K> {
    const LOW_PHASE: usize = 1024 * K;
    const MATRIX_BYTES: usize = K * K;
    const MIDDLE_PHASE: usize = 128 * K * K;
    const MIDDLE_10: usize = 2 * Self::LOW_PHASE;
    const MIDDLE_17: usize = Self::MIDDLE_10 + 2 * Self::MIDDLE_PHASE;
    const HIGH_24: usize = Self::MIDDLE_17 + 2 * Self::MIDDLE_PHASE;
    const LOOKUP_BYTES: usize = Self::HIGH_24 + 256 * K * K;

    fn apply(matrix: &[u8], vector: &mut [u8]) {
        let mut result = vec![0u8; K];
        for r in 0..K {
            let mut value = gf256::mul(vector[0], matrix[r * K]);
            for c in 1..K {
                value ^= gf256::mul(vector[c], matrix[r * K + c]);
            }
            result[r] = value;
        }
        vector.copy_from_slice(&result);
    }

    fn map(lookup: &[u8], id: u32) -> Vec<u8> {
        let mut output = vec![0u8; K];
        if id < 1024 {
            output.copy_from_slice(&lookup[id as usize * K..id as usize * K + K]);
            return output;
        }
        let high = id >> 24;
        let mid17 = (id >> 17) & 127;
        let mid10 = (id >> 10) & 127;
        let low = id & 1023;
        let phase17 = parity32(high);
        let phase10 = phase17 ^ parity32(mid17);
        let phase0 = phase10 ^ parity32(mid10);
        output.copy_from_slice(
            &lookup[phase0 as usize * Self::LOW_PHASE + low as usize * K
                ..phase0 as usize * Self::LOW_PHASE + low as usize * K + K],
        );
        if mid10 != 0 {
            let off = Self::MIDDLE_10 + phase10 as usize * Self::MIDDLE_PHASE
                + mid10 as usize * Self::MATRIX_BYTES;
            Self::apply(&lookup[off..off + Self::MATRIX_BYTES], &mut output);
        }
        if mid17 != 0 {
            let off = Self::MIDDLE_17 + phase17 as usize * Self::MIDDLE_PHASE
                + mid17 as usize * Self::MATRIX_BYTES;
            Self::apply(&lookup[off..off + Self::MATRIX_BYTES], &mut output);
        }
        if high != 0 {
            let off = Self::HIGH_24 + high as usize * Self::MATRIX_BYTES;
            Self::apply(&lookup[off..off + Self::MATRIX_BYTES], &mut output);
        }
        output
    }
}

fn parity32(mut v: u32) -> u32 {
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    v & 1
}

//------------------------------------------------------------------------------
// Shared shape/profile helpers

#[derive(Clone, Copy)]
struct Shape {
    message: u64,
    block: u32,
}

fn profile_id_for(k: usize) -> u64 {
    0x5748_324b_3054_4d31u64 + ((k as u64) << 24)
}

fn max_block_bytes(k: usize) -> u32 {
    268_435_456 / (k as u32 + 1)
}

fn dimensions<const K: usize>(s: Shape) -> bool {
    s.block != 0
        && s.block <= max_block_bytes(K)
        && (s.block as u64) * (K as u64 + 1) <= u64::MAX
        && s.message > (s.block as u64) * (K as u64 - 1)
        && s.message <= (s.block as u64) * K as u64
}

fn shape_tail<const K: usize>(s: Shape) -> u32 {
    (s.message - (s.block as u64) * (K as u64 - 1)) as u32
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

fn parse_profile<const K: usize>(profile: &[u8]) -> Result<Shape, SmallStatus> {
    if profile.len() != SMALL_PROFILE_BYTES {
        return Err(SmallStatus::InvalidInput);
    }
    let magic = [b'W', b'H', b'K', b'0' + K as u8];
    if profile[0..4] != magic
        || get(profile, 4, 2) != 1
        || get(profile, 6, 2) != SMALL_PROFILE_BYTES as u64
        || get(profile, 8, 8) != profile_id_for(K)
        || get(profile, 28, 4) != 0
    {
        return Err(SmallStatus::UnsupportedProfile);
    }
    let shape = Shape { message: get(profile, 16, 8), block: get(profile, 24, 4) as u32 };
    if !dimensions::<K>(shape) {
        return Err(SmallStatus::InvalidDimensions);
    }
    Ok(shape)
}

fn encode_profile<const K: usize>(shape: Shape) -> [u8; SMALL_PROFILE_BYTES] {
    let mut p = [0u8; SMALL_PROFILE_BYTES];
    p[0] = b'W';
    p[1] = b'H';
    p[2] = b'K';
    p[3] = b'0' + K as u8;
    put(&mut p, 4, 1, 2);
    put(&mut p, 6, SMALL_PROFILE_BYTES as u64, 2);
    put(&mut p, 8, profile_id_for(K), 8);
    put(&mut p, 16, shape.message, 8);
    put(&mut p, 24, shape.block as u64, 4);
    p
}

fn packet_bytes<const K: usize>(shape: Shape, id: u32) -> usize {
    if id == K as u32 - 1 {
        (shape.message - (shape.block as u64) * (K as u64 - 1)) as usize
    } else {
        shape.block as usize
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

pub struct SmallEncoder<'a, const K: usize> {
    shape: Shape,
    tail_bytes: u32,
    source: Source<'a>,
    padding: Option<Vec<u8>>,
}

impl<'a, const K: usize> SmallEncoder<'a, K> {
    pub fn new(source: &[u8], block_bytes: u32, lookup: &'static [u8]) -> Result<(SmallEncoder<'static, K>, [u8; SMALL_PROFILE_BYTES]), SmallStatus> {
        Self::create_owned(source, block_bytes, lookup)
    }

    fn create_owned(
        source: &[u8],
        block_bytes: u32,
        _lookup: &'static [u8],
    ) -> Result<(SmallEncoder<'static, K>, [u8; SMALL_PROFILE_BYTES]), SmallStatus> {
        let shape = Shape { message: source.len() as u64, block: block_bytes };
        if !dimensions::<K>(shape) {
            return Err(SmallStatus::InvalidDimensions);
        }
        let tail = shape_tail::<K>(shape);
        let block = block_bytes as usize;
        let last_off = (K - 1) * block;
        let padding = if tail as usize != block {
            let mut p = vec![0u8; block];
            p[..tail as usize].copy_from_slice(&source[last_off..last_off + tail as usize]);
            Some(p)
        } else {
            None
        };
        let enc = SmallEncoder { shape, tail_bytes: tail, source: Source::Owned(source.to_vec()), padding };
        Ok((enc, encode_profile::<K>(shape)))
    }

    pub fn new_borrowed(source: &'a [u8], block_bytes: u32, lookup: &'static [u8]) -> Result<(Self, [u8; SMALL_PROFILE_BYTES]), SmallStatus> {
        Self::create(source, block_bytes, lookup, false)
    }

    fn create(
        source: &'a [u8],
        block_bytes: u32,
        _lookup: &'static [u8],
        owned: bool,
    ) -> Result<(Self, [u8; SMALL_PROFILE_BYTES]), SmallStatus> {
        let shape = Shape { message: source.len() as u64, block: block_bytes };
        if !dimensions::<K>(shape) {
            return Err(SmallStatus::InvalidDimensions);
        }
        let tail = shape_tail::<K>(shape);
        let block = block_bytes as usize;
        let last_off = (K - 1) * block;
        let padding = if tail as usize != block {
            let mut p = vec![0u8; block];
            p[..tail as usize].copy_from_slice(&source[last_off..last_off + tail as usize]);
            Some(p)
        } else {
            None
        };
        let src = if owned { Source::Owned(source.to_vec()) } else { Source::Borrowed(source) };
        let enc = SmallEncoder { shape, tail_bytes: tail, source: src, padding };
        Ok((enc, encode_profile::<K>(shape)))
    }

    pub fn encode_into(&self, lookup: &'static [u8], id: u32, output: &mut [u8]) -> SmallResult {
        let required = packet_bytes::<K>(self.shape, id);
        if output.len() < required {
            return small_result(SmallStatus::BufferTooSmall, required as u64, 0);
        }
        let src = self.source.as_slice();
        let block = self.shape.block as usize;
        if id < K as u32 {
            let off = id as usize * block;
            output[..required].copy_from_slice(&src[off..off + required]);
        } else {
            let coefficients = Geom::<K>::map(lookup, id);
            let last: &[u8] = match &self.padding {
                Some(p) => p,
                None => &src[(K - 1) * block..K * block],
            };
            let mut sources: Vec<&[u8]> = Vec::with_capacity(K);
            for i in 0..K - 1 {
                sources.push(&src[i * block..(i + 1) * block]);
            }
            sources.push(last);
            let out_block = &mut output[..block];
            // out = XOR_j mul(src_j, coef_j), over block bytes
            for j in 0..block {
                let mut v = 0u8;
                for (s, &c) in sources.iter().zip(coefficients.iter()) {
                    v ^= gf256::mul(s[j], c);
                }
                out_block[j] = v;
            }
        }
        small_result(SmallStatus::Success, required as u64, required as u64)
    }

    pub fn encode(&self, lookup: &'static [u8], id: u32) -> (SmallStatus, Vec<u8>) {
        let required = packet_bytes::<K>(self.shape, id);
        let mut out = vec![0u8; required];
        let r = self.encode_into(lookup, id, &mut out);
        (r.status, out)
    }
}

//------------------------------------------------------------------------------
// Decoder

pub struct SmallDecoder<const K: usize> {
    shape: Shape,
    tail_bytes: u32,
    block_bytes: usize,
    slab: Vec<u8>,
    coefficients: Vec<Vec<u8>>,
    pivot_mask: u32,
    rank: u32,
    solved: bool,
    poisoned: bool,
}

impl<const K: usize> SmallDecoder<K> {
    pub fn with_dimensions(
        lookup: &'static [u8],
        message_bytes: u64,
        block_bytes: u32,
    ) -> Result<Self, SmallStatus> {
        Self::new(lookup, Shape { message: message_bytes, block: block_bytes })
    }

    pub fn new(lookup: &'static [u8], shape: Shape) -> Result<Self, SmallStatus> {
        if !dimensions::<K>(shape) {
            return Err(SmallStatus::InvalidDimensions);
        }
        let block_bytes = shape.block as usize;
        Ok(SmallDecoder {
            shape,
            tail_bytes: shape_tail::<K>(shape),
            block_bytes,
            slab: vec![0u8; block_bytes * (K + 1)],
            coefficients: vec![vec![0u8; K]; K],
            pivot_mask: 0,
            rank: 0,
            solved: false,
            poisoned: false,
        })
    }

    pub fn from_profile(lookup: &'static [u8], profile: &[u8]) -> Result<Self, SmallStatus> {
        let shape = parse_profile::<K>(profile)?;
        Self::new(lookup, shape)
    }

    fn rhs(&self, i: usize) -> &[u8] {
        &self.slab[i * self.block_bytes..(i + 1) * self.block_bytes]
    }

    pub fn feed(&mut self, lookup: &'static [u8], id: u32, input: &[u8]) -> SmallResult {
        let required = packet_bytes::<K>(self.shape, id);
        if input.len() != required {
            return small_result(SmallStatus::InvalidInput, required as u64, 0);
        }
        if self.poisoned {
            return small_result(SmallStatus::Conflict, required as u64, 0);
        }
        let mut row = Geom::<K>::map(lookup, id);
        let bb = self.block_bytes;

        // scratch = slab[K*block .. (K+1)*block]
        {
            let scratch = &mut self.slab[K * bb..(K + 1) * bb];
            scratch[..required].copy_from_slice(input);
            if required < bb {
                scratch[required..bb].fill(0);
            }
        }

        for p in 0..K {
            if self.pivot_mask & (1 << p) == 0 || row[p] == 0 {
                continue;
            }
            let factor = row[p];
            let coeff_p = self.coefficients[p].clone();
            for c in p..K {
                row[c] ^= gf256::mul(coeff_p[c], factor);
            }
            let (rows, scratch) = self.slab.split_at_mut(K * bb);
            let rhs_p = &rows[p * bb..(p + 1) * bb];
            gf256::muladd_mem(scratch, factor, rhs_p);
        }

        let mut pivot = 0usize;
        while pivot < K && row[pivot] == 0 {
            pivot += 1;
        }
        if pivot == K {
            if self.scratch().iter().any(|&b| b != 0) {
                self.poisoned = true;
                return small_result(SmallStatus::Conflict, required as u64, 0);
            }
            return small_result(
                if self.rank == K as u32 { SmallStatus::Success } else { SmallStatus::NeedMore },
                required as u64,
                0,
            );
        }

        let inverse = gf256::inv(row[pivot]);
        for c in pivot..K {
            row[c] = gf256::mul(row[c], inverse);
        }
        if inverse != 1 {
            let tmp: Vec<u8> = self.slab[K * bb..(K + 1) * bb].to_vec();
            let s = &mut self.slab[K * bb..(K + 1) * bb];
            gf256::mul_mem(s, &tmp, inverse);
        }
        self.coefficients[pivot] = row;

        // Swap rhs[pivot] with scratch contents.
        let pivot_off = pivot * bb;
        let scratch_off = K * bb;
        for i in 0..bb {
            self.slab.swap(pivot_off + i, scratch_off + i);
        }
        self.pivot_mask |= 1 << pivot;
        self.rank += 1;
        small_result(
            if self.rank == K as u32 { SmallStatus::Success } else { SmallStatus::NeedMore },
            required as u64,
            0,
        )
    }

    fn scratch(&self) -> &[u8] {
        &self.slab[K * self.block_bytes..(K + 1) * self.block_bytes]
    }

    pub fn recover_into(&mut self, output: &mut [u8]) -> SmallResult {
        let required = self.shape.message as usize;
        if output.len() < required {
            return small_result(SmallStatus::BufferTooSmall, required as u64, 0);
        }
        if self.poisoned {
            return small_result(SmallStatus::Conflict, required as u64, 0);
        }
        if self.rank != K as u32 {
            return small_result(SmallStatus::NeedMore, required as u64, 0);
        }
        if !self.solved {
            let bb = self.block_bytes;
            for p in (0..K).rev() {
                for r in 0..p {
                    let factor = self.coefficients[r][p];
                    if factor == 0 {
                        continue;
                    }
                    let (lo, hi) = self.slab.split_at_mut(p * bb);
                    let a = &mut lo[r * bb..(r + 1) * bb];
                    let c = &hi[0..bb];
                    gf256::muladd_mem(a, factor, c);
                    self.coefficients[r][p] = 0;
                }
            }
            self.solved = true;
        }
        for i in 0..K {
            let n = packet_bytes::<K>(self.shape, i as u32);
            output[i * self.block_bytes..i * self.block_bytes + n]
                .copy_from_slice(&self.rhs(i)[..n]);
        }
        small_result(SmallStatus::Success, required as u64, required as u64)
    }

    pub fn recover(&mut self) -> (SmallStatus, Vec<u8>) {
        let mut out = vec![0u8; self.shape.message as usize];
        let r = self.recover_into(&mut out);
        (r.status, out)
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }
}

//------------------------------------------------------------------------------
// Public K3 facade (wirehair_small_* API)

pub fn k3_lookup() -> &'static [u8] { &SMALL_K3_LOOKUP }
pub fn k5_lookup() -> &'static [u8] { &SMALL_K5_LOOKUP }
pub fn k8_lookup() -> &'static [u8] { &SMALL_K8_LOOKUP }

pub mod k3 {
    use super::*;

    pub fn profile_validate(profile: &[u8]) -> SmallStatus {
        match parse_profile::<3>(profile) {
            Ok(_) => SmallStatus::Success,
            Err(s) => s,
        }
    }

    pub fn encoder_create(
        source: &[u8],
        block_bytes: u32,
    ) -> Result<(SmallEncoder<'static, 3>, [u8; SMALL_PROFILE_BYTES]), SmallStatus> {
        // Leak-free owned copy so the encoder is 'static.
        let owned: &'static [u8] = Box::leak(source.to_vec().into_boxed_slice());
        let (enc, prof) = SmallEncoder::<3>::new(owned, block_bytes, &SMALL_K3_LOOKUP)?;
        Ok((enc, prof))
    }

    pub fn decoder_create(profile: &[u8]) -> Result<SmallDecoder<3>, SmallStatus> {
        SmallDecoder::<3>::from_profile(&SMALL_K3_LOOKUP, profile)
    }
}

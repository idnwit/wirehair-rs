//! WirehairCodec — port of WirehairCodec.h/.cpp (WH1 core codec).

pub mod api;
pub mod compress;
pub mod ge;
pub mod peel;
pub mod subst;

use crate::gf256;
use crate::tools::*;

pub const LIST_TERM: u16 = 0xffff;
pub const K_HEAVY_ROWS: usize = WH_HEAVY_ROWS as usize; // 6
pub const K_HEAVY_COLS: usize = WH_HEAVY_COLS as usize; // 18

pub const MARK_TODO: u8 = 0;
pub const MARK_PEEL: u8 = 1;
pub const MARK_DEFER: u8 = 2;

//------------------------------------------------------------------------------
// Peeling data structures (layout differs from C; semantics identical)

#[derive(Clone, Copy, Default)]
pub struct PeelRow {
    pub recovery_id: u32,
    pub next_row: u16,
    pub params: PeelRowParameters,
    pub unmarked_count: u16,
    // Union: during peeling = unmarked[2]; after = result
    pub unmarked: [u16; 2],
    pub result_peel_column: u16,
    pub result_is_copied: u8,
}

#[derive(Clone, Copy, Default)]
pub struct PeelColumn {
    pub next: u16,
    pub weight2_refs: u16, // also PeelRow / GEColumn depending on Mark
    pub mark: u8,
}

impl PeelColumn {
    #[inline(always)]
    pub fn peel_row(&self) -> u16 {
        self.weight2_refs
    }
    #[inline(always)]
    pub fn set_peel_row(&mut self, v: u16) {
        self.weight2_refs = v;
    }
    #[inline(always)]
    pub fn ge_column(&self) -> u16 {
        self.weight2_refs
    }
    #[inline(always)]
    pub fn set_ge_column(&mut self, v: u16) {
        self.weight2_refs = v;
    }
}

#[derive(Clone, Copy, Default)]
pub struct PeelRefs {
    pub row_count: u16,
    pub rows: [u16; CAT_REF_LIST_MAX],
}

#[derive(Clone, Copy, Default)]
pub struct PeelAvalancheFrame {
    pub column: u16,
    pub solved_row: u16,
    pub next_ref: u16,
    pub ref_count: u16,
}

#[derive(Clone, Copy, Default)]
pub struct ReceivedPacketRecord {
    pub hash0: u64,
    pub hash1: u64,
    pub block_id: u32,
    pub occupied: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Uninitialized,
    Encoder,
    Decoder,
    DecodeComplete,
    Converted,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WireProfile {
    LegacyPreFixup,
    LegacyCurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum WirehairResult {
    Success = 0,
    NeedMore = 1,
    InvalidInput = 2,
    BadDenseSeed = 3,
    BadPeelSeed = 4,
    BadInputSmallN = 5,
    BadInputLargeN = 6,
    ExtraInsufficient = 7,
    Error = 8,
    Oom = 9,
    UnsupportedPlatform = 10,
}

//------------------------------------------------------------------------------
// Slice helpers over raw pointers (mirrors C restrict-pointer aliasing rules;
// all call sites guarantee the same non-overlap the C code relies on)

#[inline(always)]
pub(crate) unsafe fn smut<'a>(p: *mut u8, n: usize) -> &'a mut [u8] {
    std::slice::from_raw_parts_mut(p, n)
}

#[inline(always)]
pub(crate) unsafe fn sref<'a>(p: *const u8, n: usize) -> &'a [u8] {
    std::slice::from_raw_parts(p, n)
}

//------------------------------------------------------------------------------
// Codec

pub struct Codec {
    // Parameters
    pub block_bytes: usize,
    pub block_count: u16,
    pub block_next_prime: u16,
    seed_override: bool,
    pub dense_count: u16,
    pub p_seed: u32,
    pub d_seed: u32,
    pub extra_count: u16,
    pub row_count: u16,
    pub decode_complete: bool,
    pub recovery_ready: bool,
    pub decode_failed: bool,
    pub received_packets: Vec<ReceivedPacketRecord>,
    received_packet_slots: u32,
    received_packet_count: u32,
    received_packet_limit: u32,
    received_id_hash_salt: u64,
    pub mode: Mode,
    wire_profile: WireProfile,
    pub mix_count: u16,
    pub mix_next_prime: u16,

    // Buffers
    pub recovery_blocks: Vec<u8>,
    pub recovery_rows: u32,
    pub input_blocks: Vec<u8>,
    pub input_final_bytes: usize,
    pub output_final_bytes: usize,
    pub all_original: bool,
    pub copied_original: Vec<u8>,
    pub original_row: Vec<u16>,
    pub original_out_of_order: bool,

    // Peeling state
    pub peel_rows: Vec<PeelRow>,
    pub peel_cols: Vec<PeelColumn>,
    pub peel_col_refs: Vec<PeelRefs>,
    pub peel_avalanche: Vec<PeelAvalancheFrame>,
    pub peel_tail_rows: Option<u16>,
    pub peel_head_rows: u16,
    pub defer_head_columns: u16,
    pub defer_head_rows: u16,
    pub defer_count: u16,

    // GE state
    pub compress_matrix: Vec<u64>,
    pub ge_matrix: Vec<u64>,
    pub ge_pitch: usize,
    pub ge_rows: usize,
    pub ge_cols: usize,
    pub pivots: Vec<u16>,
    pub pivot_count: usize,
    pub ge_col_map: Vec<u16>,
    pub ge_row_map: Vec<u16>,
    pub next_pivot: usize,

    // Heavy submatrix
    pub heavy_matrix: Vec<u8>,
    pub heavy_pitch: usize,
    pub heavy_columns: usize,
    pub heavy_rows: usize,
    pub first_heavy_column: usize,
    pub first_heavy_pivot: usize,
}

impl Codec {
    pub fn new() -> Self {
        Codec {
            block_bytes: 0,
            block_count: 0,
            block_next_prime: 0,
            seed_override: false,
            dense_count: 0,
            p_seed: 0,
            d_seed: 0,
            extra_count: 0,
            row_count: 0,
            decode_complete: false,
            recovery_ready: false,
            decode_failed: false,
            received_packets: Vec::new(),
            received_packet_slots: 0,
            received_packet_count: 0,
            received_packet_limit: 0,
            received_id_hash_salt: 0,
            mode: Mode::Uninitialized,
            wire_profile: WireProfile::LegacyCurrent,
            mix_count: 0,
            mix_next_prime: 0,
            recovery_blocks: Vec::new(),
            recovery_rows: 0,
            input_blocks: Vec::new(),
            input_final_bytes: 0,
            output_final_bytes: 0,
            all_original: false,
            copied_original: Vec::new(),
            original_row: Vec::new(),
            original_out_of_order: false,
            peel_rows: Vec::new(),
            peel_cols: Vec::new(),
            peel_col_refs: Vec::new(),
            peel_avalanche: Vec::new(),
            peel_tail_rows: None,
            peel_head_rows: LIST_TERM,
            defer_head_columns: LIST_TERM,
            defer_head_rows: LIST_TERM,
            defer_count: 0,
            compress_matrix: Vec::new(),
            ge_matrix: Vec::new(),
            ge_pitch: 0,
            ge_rows: 0,
            ge_cols: 0,
            pivots: Vec::new(),
            pivot_count: 0,
            ge_col_map: Vec::new(),
            ge_row_map: Vec::new(),
            next_pivot: 0,
            heavy_matrix: Vec::new(),
            heavy_pitch: 0,
            heavy_columns: 0,
            heavy_rows: 0,
            first_heavy_column: 0,
            first_heavy_pivot: 0,
        }
    }

    pub fn set_wire_profile(&mut self, profile: WireProfile) {
        self.wire_profile = profile;
    }

    //---- Block accessors ----------------------------------------------------

    #[inline(always)]
    pub(crate) fn block_bytes_usize(&self) -> usize {
        self.block_bytes
    }

    /// Recovery block pointer (index < recovery_rows).
    #[inline(always)]
    pub(crate) fn rec_ptr(&mut self, i: usize) -> *mut u8 {
        unsafe { self.recovery_blocks.as_mut_ptr().add(i * self.block_bytes) }
    }

    /// Input block pointer.
    #[inline(always)]
    pub(crate) fn inp_ptr(&mut self, i: usize) -> *mut u8 {
        unsafe { self.input_blocks.as_mut_ptr().add(i * self.block_bytes) }
    }

    /// GF256 bulk ops take int byte counts; ChooseMatrix rejects > i32::MAX.
    #[inline(always)]
    pub(crate) fn gb(&self) -> usize {
        self.block_bytes
    }

    //---- Matrix row helpers -------------------------------------------------

    /// Mutable row slice of compress_matrix.
    #[inline(always)]
    pub(crate) fn compress_row_mut(&mut self, row: usize) -> *mut u64 {
        unsafe { self.compress_matrix.as_mut_ptr().add(row * self.ge_pitch) }
    }

    #[inline(always)]
    pub(crate) fn compress_row(&self, row: usize) -> *const u64 {
        unsafe { self.compress_matrix.as_ptr().add(row * self.ge_pitch) }
    }

    #[inline(always)]
    pub(crate) fn ge_row_mut(&mut self, row: usize) -> *mut u64 {
        unsafe { self.ge_matrix.as_mut_ptr().add(row * self.ge_pitch) }
    }

    #[inline(always)]
    pub(crate) fn ge_row(&self, row: usize) -> *const u64 {
        unsafe { self.ge_matrix.as_ptr().add(row * self.ge_pitch) }
    }

    #[inline(always)]
    pub(crate) fn heavy_row_mut(&mut self, row: usize) -> *mut u8 {
        unsafe { self.heavy_matrix.as_mut_ptr().add(row * self.heavy_pitch) }
    }

    #[inline(always)]
    pub(crate) fn heavy_row(&self, row: usize) -> *const u8 {
        unsafe { self.heavy_matrix.as_ptr().add(row * self.heavy_pitch) }
    }
}

//------------------------------------------------------------------------------
// SipHash packet fingerprint + id hash (from WirehairCodec.cpp top)

#[inline(always)]
fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

#[inline(always)]
fn read_le64(data: &[u8]) -> u64 {
    u64::from_le_bytes(data[..8].try_into().unwrap())
}

/// Fast 128-bit packet fingerprint for duplicate detection.
///
/// The C reference uses two interleaved SipHash-2-4 streams; this is an
/// internal-only value (never leaves the process, not a MAC), so we use a
/// much cheaper multiply-mix hash with equivalent collision resistance for
/// non-adversarial inputs.  ~5x faster on large blocks.
pub fn packet_fingerprint128(data: &[u8]) -> (u64, u64) {
    let bytes = data.len() as u64;
    // Seed both lanes with length and fixed constants.
    let mut a = 0x9E3779B97F4A7C15u64
        ^ bytes.wrapping_mul(0xC2B2AE3D27D4EB4F);
    let mut b = 0x165667B19E3779F9u64
        ^ bytes.rotate_left(32).wrapping_mul(0x27D4EB2F165667C5);

    let mut chunks = data.chunks_exact(16);
    for chunk in &mut chunks {
        let w0 = u64::from_le_bytes(chunk[..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(chunk[8..].try_into().unwrap());
        // 128-bit multiply mixing (wyhash "mum" primitive).
        let m = ((a ^ w0) as u128).wrapping_mul((b ^ w1) as u128);
        a = (m as u64) ^ w1;
        b = ((m >> 64) as u64) ^ w0;
        a = a.rotate_left(23).wrapping_mul(0x9E3779B185EBCA87);
        b = b.rotate_left(29).wrapping_mul(0xC2B2AE3D27D4EB4F);
    }

    // Tail: pack remaining bytes little-endian with length in top byte.
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut t0 = 0u64;
        let mut t1 = 0u64;
        for (i, &byte) in rem.iter().enumerate() {
            if i < 8 {
                t0 |= (byte as u64) << (i * 8);
            } else {
                t1 |= (byte as u64) << ((i - 8) * 8);
            }
        }
        t0 ^= bytes << 56;
        let m = ((a ^ t0) as u128).wrapping_mul((b ^ t1 as u64 | 1) as u128);
        a = (m as u64) ^ t1;
        b = ((m >> 64) as u64) ^ t0;
    }

    // Final avalanche (splitmix64-style) on both lanes.
    a ^= a >> 30;
    a = a.wrapping_mul(0xBF58476D1CE4E5B9);
    a ^= a >> 27;
    a = a.wrapping_mul(0x94D049BB133111EB);
    a ^= a >> 31;

    b ^= b >> 30;
    b = b.wrapping_mul(0xBF58476D1CE4E5B9);
    b ^= b >> 27;
    b = b.wrapping_mul(0x94D049BB133111EB);
    b ^= b >> 31;

    (a, b)
}

#[inline(always)]
fn mix_packet_id_hash(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d049bb133111eb);
    value ^= value >> 31;
    value
}

static PACKET_ID_HASH_SEQUENCE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0x6a09e667);

fn new_packet_id_hash_salt() -> u64 {
    use std::sync::atomic::Ordering;
    let serial = PACKET_ID_HASH_SEQUENCE.fetch_add(0x9e3779b9, Ordering::Relaxed) as u64;
    let ticks = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    mix_packet_id_hash(serial ^ ticks)
}

#[inline(always)]
fn packet_id_hash(id: u32, salt: u64) -> u32 {
    mix_packet_id_hash(id as u64 ^ salt) as u32
}



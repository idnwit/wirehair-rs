//! Port of codec/WirehairV2Solve.{h,cpp}
//!
//! SIMD batching kernels are collapsed to their scalar equivalents; every
//! produced byte is identical because all variants compute the same XOR /
//! GF(256) sums.  Test-hook oracles and timing counters are omitted; the
//! diagnostic `PrecodeSolveStats` counters that affect observable behavior
//! (block op counts) are preserved.

use std::collections::BinaryHeap;
use std::time::Instant;

use crate::codec::WirehairResult;
use crate::codec::{sref, smut};
use crate::gf256;
use crate::tools::{self, next_prime16};
use crate::v2::plan::matrix_seed_from_profile;
use crate::v2::precode::{
    heavy_coefficient, heavy_coefficient_for_params, HeavyCoefficientFamily, PrecodeParams,
    PrecodeSystem,
};
use crate::v2::seeds::SeedProfile;

pub const K_PACKET_ROW_CONTRACT_VERSION: u32 = 4;
pub const K_PRECODE_CONTRACT_VERSION: u32 = 2;
pub const K_CERTIFIED_PACKET_MIX_COUNT: u32 = 3;
pub const K_MAX_PACKET_SEED_ATTEMPTS: u32 = 256;
pub const K_MAX_INACTIVE_COLUMNS: u32 = 4096;
pub const K_MIN_PACKET_PRECODE_COUNT: u32 = 2;
pub const K_MAX_PACKET_PRECODE_COUNT: u32 = 65521;
const K_DECODER_PACKED_BINARY_RESIDUAL_MIN_BLOCK_BYTES: u32 = 1280;
const K_GENERIC_PACKED_BINARY_RESIDUAL_MIN_BLOCK_BYTES: u32 = 2048;
const K_LEGACY_BYTE_QUOTIENT_MIN_BLOCK_BYTES: u32 = 2048;
const K_CACHED_PERIODIC_HEAVY_ROWS: u32 = 12;
const K_CACHED_PERIODIC_WINDOW: u32 = 256 - K_CACHED_PERIODIC_HEAVY_ROWS;
const K_CACHED_PERIODIC_WORDS: usize = ((K_CACHED_PERIODIC_HEAVY_ROWS + 7) / 8) as usize;
const K_RESIDUAL_COEFFICIENT_BULK_THRESHOLD: u32 = 16;
const K_NEVER_BATCH_RESIDUAL_RHS: u32 = u32::MAX;
const K_PROJECTED_BACKSUB_MIN_BLOCK_BYTES: u32 = 64;
const K_FUSED_BLOCK_XOR_INIT_MIN_BLOCK_BYTES: u32 = 1280;
const K_FUSED_BLOCK_XOR_INIT_MIN_BLOCK_COUNT: u32 = 10000;
const K_PACKET_TAIL_PAIR_MAX_BLOCK_BYTES: u32 = 32 * 1024;
const K_PACKET_TAIL_PAIR_MIN_TERMS: u32 = 6;
const K_PACKET_SET_XOR_MAX_TERMS: usize = 16;
const K_RESERVED_PEEL_REFERENCES_PER_PACKET: usize = 7;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PackedBinaryResidualPolicy {
    GenericCheckpoint = 0,
    DecoderReceive = 1,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PacketRowConfig {
    pub peel_seed: u32,
    pub mix_count: u32,
}

impl PacketRowConfig {
    pub fn certified() -> Self {
        Self { peel_seed: 0, mix_count: K_CERTIFIED_PACKET_MIX_COUNT }
    }
}

/// Production identity: {1, 0, 0}.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PacketRowEquationIdentity {
    pub block_id_multiplier: u32,
    pub block_id_avalanche: u32,
    pub odd_peel_seed_xor: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PacketRowRuntime {
    source_count: u32,
    precode_count: u32,
    mix_count: u32,
    source_prime: u16,
    precode_prime: u16,
}

impl PacketRowRuntime {
    pub fn initialize(source_count: u32, precode_count: u32, mix_count: u32) -> Self {
        let mut rt = Self::default();
        if !is_packet_row_domain_valid(source_count, precode_count, mix_count) {
            return rt;
        }
        let source_prime = next_prime16(source_count as u16);
        let precode_prime = next_prime16(precode_count as u16);
        if source_prime == 0 || precode_prime == 0 {
            return Self::default();
        }
        rt.source_count = source_count;
        rt.precode_count = precode_count;
        rt.mix_count = mix_count;
        rt.source_prime = source_prime;
        rt.precode_prime = precode_prime;
        rt
    }

    pub fn is_valid_for(&self, source_count: u32, precode_count: u32, mix_count: u32) -> bool {
        self.source_prime != 0
            && self.precode_prime != 0
            && self.source_count == source_count
            && self.precode_count == precode_count
            && self.mix_count == mix_count
    }

    pub fn source_prime_pub(&self) -> u16 {
        self.source_prime
    }

    pub fn precode_prime_pub(&self) -> u16 {
        self.precode_prime
    }

    fn source_prime(&self) -> u16 {
        self.source_prime
    }

    fn precode_prime(&self) -> u16 {
        self.precode_prime
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SolvePacket<'a> {
    pub block_id: u32,
    pub data: &'a [u8],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PrecodeSolveStats {
    pub packet_rows: u32,
    pub peeled_columns: u32,
    pub inactivated_columns: u32,
    pub residual_rows: u32,
    pub residual_rank: u32,
    pub binary_residual_rank: u32,
    pub binary_row_references: u64,
    pub binary_row_storage_bytes: u64,
    pub binary_adjacency_storage_bytes: u64,
    pub binary_row_storage_allocations: u32,
    pub binary_adjacency_storage_allocations: u32,
    pub block_xors: u64,
    pub block_mul_adds: u64,
    pub build_nanoseconds: u64,
    pub peel_nanoseconds: u64,
    pub project_nanoseconds: u64,
    pub residual_nanoseconds: u64,
    pub back_sub_nanoseconds: u64,
    pub packet_seed_attempt: u32,
}

#[derive(Clone, Debug, Default)]
pub struct PrecodeSolveResumeState {
    pub source_count: u32,
    pub precode_count: u32,
    pub column_count: u32,
    pub block_bytes: u32,
    pub inactive_count: u32,
    pub projection_words: u32,
    pub rank: u32,
    pub system_params: PrecodeParams,
    pub system_fingerprint0: u64,
    pub system_fingerprint1: u64,
    pub config: PacketRowConfig,
    pub packet_equation: PacketRowEquationIdentity,
    pub runtime: PacketRowRuntime,
    pub stats: PrecodeSolveStats,
    pub inactive_index: Vec<u32>,
    pub inactive_columns: Vec<u32>,
    pub projection: Vec<u64>,
    pub values: Vec<u8>,
    pub pivot_coefficients: Vec<u8>,
    pub pivot_rhs: Vec<u8>,
    pub have_pivot: Vec<u8>,
    pub coefficient_scratch: Vec<u8>,
    pub rhs_scratch: Vec<u8>,
    pub active: bool,
}

impl PrecodeSolveResumeState {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn persistent_bytes(&self) -> usize {
        let mut bytes = 0usize;
        let mut add = |count: usize, width: usize| {
            bytes = bytes.saturating_add(count.saturating_mul(width));
        };
        add(self.inactive_index.capacity(), 4);
        add(self.inactive_columns.capacity(), 4);
        add(self.projection.capacity(), 8);
        add(self.values.capacity(), 1);
        add(self.pivot_coefficients.capacity(), 1);
        add(self.pivot_rhs.capacity(), 1);
        add(self.have_pivot.capacity(), 1);
        add(self.coefficient_scratch.capacity(), 1);
        add(self.rhs_scratch.capacity(), 1);
        bytes
    }
}

//------------------------------------------------------------------------------
// System fingerprint (SipHash-2-4 variant over canonical u64 words)

fn sip_round(v: &mut [u64; 4]) {
    macro_rules! round_step {
        () => {{
            v[0] = v[0].wrapping_add(v[1]);
            v[1] = v[1].rotate_left(13);
            v[1] ^= v[0];
            v[0] = v[0].rotate_left(32);
            v[2] = v[2].wrapping_add(v[3]);
            v[3] = v[3].rotate_left(16);
            v[3] ^= v[2];
            v[0] = v[0].wrapping_add(v[3]);
            v[3] = v[3].rotate_left(21);
            v[3] ^= v[0];
            v[2] = v[2].wrapping_add(v[1]);
            v[1] = v[1].rotate_left(17);
            v[1] ^= v[2];
            v[2] = v[2].rotate_left(32);
        }};
    }
    round_step!();
}

struct FingerprintBuilder {
    a: [u64; 4],
    b: [u64; 4],
    word_count: u64,
}

impl FingerprintBuilder {
    fn new() -> Self {
        Self {
            a: [
                0x736f6d6570736575 ^ 0x0f8f4ab39d72e615,
                0x646f72616e646f6d ^ 0x6c91d20a57b438ef,
                0x6c7967656e657261 ^ 0x0f8f4ab39d72e615,
                0x7465646279746573 ^ 0x6c91d20a57b438ef,
            ],
            b: [
                0x736f6d6570736575 ^ 0xc4ceb9fe1a85ec53,
                0x646f72616e646f6d ^ 0x9e3779b97f4a7c15,
                0x6c7967656e657261 ^ 0xc4ceb9fe1a85ec53,
                0x7465646279746573 ^ 0x9e3779b97f4a7c15,
            ],
            word_count: 0,
        }
    }

    fn add(&mut self, word: u64) {
        self.a[3] ^= word;
        sip_round(&mut self.a);
        sip_round(&mut self.a);
        self.a[0] ^= word;
        self.b[3] ^= word;
        sip_round(&mut self.b);
        sip_round(&mut self.b);
        self.b[0] ^= word;
        self.word_count += 1;
    }

    fn finish(&self) -> (u64, u64) {
        let tail = (self.word_count.wrapping_mul(8)) << 56;
        let mut a = self.a;
        let mut b = self.b;
        a[3] ^= tail;
        sip_round(&mut a);
        sip_round(&mut a);
        a[0] ^= tail;
        a[2] ^= 0xff;
        for _ in 0..4 {
            sip_round(&mut a);
        }
        b[3] ^= tail;
        sip_round(&mut b);
        sip_round(&mut b);
        b[0] ^= tail;
        b[2] ^= 0xff;
        for _ in 0..4 {
            sip_round(&mut b);
        }
        (
            a[0] ^ a[1] ^ a[2] ^ a[3],
            b[0] ^ b[1] ^ b[2] ^ b[3],
        )
    }
}

fn same_precode_params(a: &PrecodeParams, b: &PrecodeParams) -> bool {
    a.block_count == b.block_count
        && a.staircase == b.staircase
        && a.dense_rows == b.dense_rows
        && a.heavy_rows == b.heavy_rows
        && a.source_hits == b.source_hits
        && a.dense_identity_corner == b.dense_identity_corner
        && a.heavy_family == b.heavy_family
        && a.dense_anchors == b.dense_anchors
        && a.seed == b.seed
}

pub fn fingerprint_precode_system(system: &PrecodeSystem) -> (u64, u64) {
    let mut builder = FingerprintBuilder::new();
    let params = &system.params;
    builder.add(0x574832535953544d); // "WH2SYSTM"
    builder.add(K_PRECODE_CONTRACT_VERSION as u64);
    builder.add(params.block_count as u64);
    builder.add(params.staircase as u64);
    builder.add(params.dense_rows as u64);
    builder.add(params.heavy_rows as u64);
    builder.add(params.source_hits as u64);
    builder.add(if params.dense_identity_corner { 1 } else { 0 });
    builder.add(params.heavy_family as u32 as u64);
    builder.add(params.dense_anchors as u32 as u64);
    builder.add(params.seed);

    builder.add(0x5354414952434153); // "STAIRCAS"
    builder.add(system.staircase_rows.len() as u64);
    for row in &system.staircase_rows {
        builder.add(row.len() as u64);
        for &column in row {
            builder.add(column as u64);
        }
    }

    builder.add(0x44454e5345424153); // "DENSEBAS"
    builder.add(system.dense_basis_row_columns.len() as u64);
    for row in &system.dense_basis_row_columns {
        builder.add(row.len() as u64);
        for &column in row {
            builder.add(column as u64);
        }
    }
    builder.finish()
}

//------------------------------------------------------------------------------
// Binary equation arena

struct BinaryEquationArena<'a> {
    row_offsets: Vec<usize>,
    row_data: Vec<Option<&'a [u8]>>,
    columns: Vec<u32>,
    next_row: usize,
}

impl<'a> BinaryEquationArena<'a> {
    fn initialize(row_count: usize, reference_count: usize) -> Self {
        Self {
            row_offsets: vec![0; row_count + 1],
            row_data: vec![None; row_count],
            columns: Vec::with_capacity(reference_count),
            next_row: 0,
        }
    }

    fn begin_row(&mut self, data: Option<&'a [u8]>) {
        self.row_data[self.next_row] = data;
    }

    fn append_column(&mut self, column: u32) {
        self.columns.push(column);
    }

    fn append_row(&mut self, columns: &[u32], data: Option<&'a [u8]>) {
        self.begin_row(data);
        self.columns.extend_from_slice(columns);
        self.end_row();
    }

    fn end_row(&mut self) {
        self.next_row += 1;
        self.row_offsets[self.next_row] = self.columns.len();
    }

    fn is_complete(&self, row_count: usize, reference_count: usize) -> bool {
        self.next_row == row_count && self.columns.len() == reference_count
    }

    fn storage_bytes(&self) -> u64 {
        self.row_offsets.capacity() as u64 * std::mem::size_of::<usize>() as u64
            + self.columns.capacity() as u64 * 4
            + self.row_data.capacity() as u64 * std::mem::size_of::<Option<&'a [u8]>>() as u64
    }

    fn storage_allocations(&self) -> u32 {
        (self.row_offsets.capacity() != 0) as u32
            + (self.columns.capacity() != 0) as u32
            + (self.row_data.capacity() != 0) as u32
    }

    #[inline]
    fn view(&self, row: usize) -> BinaryEquationView<'a, '_> {
        BinaryEquationView {
            first: self.row_offsets[row],
            last: self.row_offsets[row + 1],
            columns: &self.columns,
            data: self.row_data[row],
        }
    }

    fn move_solve_column_to_end(&mut self, row: usize, column_offset: usize) {
        let first = self.row_offsets[row];
        let last = self.row_offsets[row + 1];
        debug_assert!(first + column_offset < last);
        self.columns.swap(first + column_offset, last - 1);
    }

    fn solve_dependencies(&self, row: usize) -> BinaryEquationView<'a, '_> {
        let mut view = self.view(row);
        debug_assert!(view.first != view.last);
        view.last -= 1;
        view
    }
}

struct BinaryEquationView<'a, 'b> {
    first: usize,
    last: usize,
    columns: &'b [u32],
    data: Option<&'a [u8]>,
}

impl<'a, 'b> BinaryEquationView<'a, 'b> {
    #[inline]
    fn cols(&self) -> &'b [u32] {
        &self.columns[self.first..self.last]
    }

    #[inline]
    fn size(&self) -> usize {
        self.last - self.first
    }

    fn iter(&self) -> impl Iterator<Item = u32> + 'b {
        self.cols().iter().copied()
    }
}

//------------------------------------------------------------------------------
// Packet row generation

fn is_packet_row_domain_valid(source_count: u32, precode_count: u32, mix_count: u32) -> bool {
    source_count >= 2
        && source_count <= 64000
        && precode_count >= K_MIN_PACKET_PRECODE_COUNT
        && precode_count <= K_MAX_PACKET_PRECODE_COUNT
        && (source_count as u64 + precode_count as u64) <= u16::MAX as u64
        && mix_count >= 1
        && mix_count <= K_CERTIFIED_PACKET_MIX_COUNT
        && mix_count <= precode_count
}

fn packet_row_seed_for_block_id(block_id: u32) -> u32 {
    block_id
}

fn packet_peel_seed_for_block_id(block_id: u32, config: &PacketRowConfig) -> u32 {
    let _ = block_id;
    config.peel_seed
}

fn initialize_packet_row_parameters(
    source_count: u32,
    precode_count: u32,
    block_id: u32,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    params: &mut tools::PeelRowParameters,
) -> bool {
    if !runtime.is_valid_for(source_count, precode_count, config.mix_count) {
        return false;
    }
    params.initialize(
        packet_row_seed_for_block_id(block_id),
        packet_peel_seed_for_block_id(block_id, config),
        source_count as u16,
        precode_count as u16,
    );
    true
}

fn for_each_packet_matrix_column<FInit, FAppend>(
    source_count: u32,
    precode_count: u32,
    block_id: u32,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    mut prepare: FInit,
    mut append: FAppend,
) -> bool
where
    FInit: FnMut(usize),
    FAppend: FnMut(u32),
{
    let mut params = tools::PeelRowParameters::default();
    if !initialize_packet_row_parameters(
        source_count,
        precode_count,
        block_id,
        config,
        runtime,
        &mut params,
    ) {
        return false;
    }
    prepare(params.peel_count as usize + config.mix_count as usize);
    let mut source = tools::PeelRowIterator::new(
        &params,
        source_count as u16,
        runtime.source_prime(),
    );
    loop {
        append(source.get_column() as u32);
        if !source.iterate() {
            break;
        }
    }
    if config.mix_count == 1 {
        append(source_count + params.mix_first as u32);
        return true;
    }
    let mix = tools::RowMixIterator::new(
        &params,
        precode_count as u16,
        runtime.precode_prime(),
    );
    for i in 0..config.mix_count as usize {
        append(source_count + mix.columns[i] as u32);
    }
    true
}

pub fn is_packet_row_domain_valid_pub(
    source_count: u32,
    precode_count: u32,
    mix_count: u32,
) -> bool {
    is_packet_row_domain_valid(source_count, precode_count, mix_count)
}

pub fn generate_packet_matrix_row_with_runtime(
    source_count: u32,
    precode_count: u32,
    block_id: u32,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
) -> Vec<u32> {
    let mut row: Vec<u32> = Vec::new();
    let row_ptr = &mut row as *mut Vec<u32>;
    let generated = for_each_packet_matrix_column(
        source_count,
        precode_count,
        block_id,
        config,
        runtime,
        |count| unsafe { (*row_ptr).reserve(count) },
        |column| unsafe { (*row_ptr).push(column) },
    );
    if !generated {
        row.clear();
    }
    row
}

pub fn generate_packet_matrix_row(
    source_count: u32,
    precode_count: u32,
    block_id: u32,
    config: &PacketRowConfig,
) -> Vec<u32> {
    let runtime = PacketRowRuntime::initialize(source_count, precode_count, config.mix_count);
    generate_packet_matrix_row_with_runtime(source_count, precode_count, block_id, config, &runtime)
}

pub fn packet_peel_seed_from_profile(profile: &SeedProfile, salt: u64) -> u32 {
    let seed = matrix_seed_from_profile(profile, 0, salt);
    (seed as u32) ^ (seed >> 32) as u32
}

pub fn packet_config_for_attempt(base: &PacketRowConfig, attempt: u32) -> PacketRowConfig {
    let mut candidate = *base;
    candidate.peel_seed = candidate
        .peel_seed
        .wrapping_add(attempt.wrapping_mul(0x9e37_79b9));
    candidate
}

pub fn precode_params_for_attempt(base: &PrecodeParams, attempt: u32) -> PrecodeParams {
    let mut candidate = *base;
    candidate.seed = candidate
        .seed
        .wrapping_add((attempt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    candidate
}

//------------------------------------------------------------------------------
// Peel

struct PeelResult {
    solve_row: Vec<u32>,
    peel_order: Vec<u32>,
    inactive_order: Vec<u32>,
    used_rows: Vec<u8>,
    adjacency_storage_bytes: u64,
    adjacency_storage_allocations: u32,
}

#[derive(Clone, Copy, Default)]
struct PeelRowState {
    live: u16,
    low_degree_xor: u16,
}

fn can_use_direct_degree_two_key(column_count: u32, max_reference_count: u32) -> bool {
    column_count <= u16::MAX as u32 && max_reference_count <= u16::MAX as u32
}

fn make_direct_degree_two_key(live_references: u32, total_references: u32, column: u32) -> u64 {
    debug_assert!(live_references <= total_references);
    debug_assert!(total_references <= u16::MAX as u32);
    debug_assert!(column < u16::MAX as u32);
    ((live_references as u64) << 32)
        | ((total_references as u64) << 16)
        | ((u16::MAX as u32 - column) as u64)
}

fn direct_degree_two_key_column(key: u64) -> u32 {
    u16::MAX as u32 - (key as u16) as u32
}

fn peel_binary_rows(column_count: u32, rows: &BinaryEquationArena) -> PeelResult {
    peel_binary_rows_impl(column_count, rows)
}

fn peel_binary_rows_impl(column_count: u32, rows: &BinaryEquationArena) -> PeelResult {
    let row_count = rows.next_row;
    let mut out = PeelResult {
        solve_row: vec![u32::MAX; column_count as usize],
        peel_order: Vec::with_capacity(column_count as usize),
        inactive_order: Vec::new(),
        used_rows: vec![0; row_count],
        adjacency_storage_bytes: 0,
        adjacency_storage_allocations: 0,
    };

    let mut row_state = vec![PeelRowState::default(); row_count];
    let mut column_offsets = vec![0usize; column_count as usize + 1];
    let mut resolved = vec![0u8; column_count as usize];
    let mut queue: Vec<u32> = Vec::with_capacity(row_count);
    let mut degree_two_refs = vec![0u32; column_count as usize];
    let mut degree_two_queue: BinaryHeap<u64> = BinaryHeap::with_capacity(column_count as usize);

    for r in 0..row_count {
        let view = rows.view(r);
        debug_assert!(view.size() <= u16::MAX as usize);
        row_state[r].live = view.size() as u16;
        if row_state[r].live == 1 {
            queue.push(r as u32);
            row_state[r].low_degree_xor = view.cols()[0] as u16;
        }
        for column in view.iter() {
            debug_assert!((column as u32) < column_count);
            column_offsets[column as usize + 1] += 1;
        }
    }

    for column in 0..column_count as usize {
        column_offsets[column + 1] += column_offsets[column];
    }
    let mut column_rows = vec![0u32; column_offsets[column_count as usize]];
    out.adjacency_storage_bytes = column_offsets.capacity() as u64
        * std::mem::size_of::<usize>() as u64
        + column_rows.capacity() as u64 * 4;
    out.adjacency_storage_allocations =
        (column_offsets.capacity() != 0) as u32 + (column_rows.capacity() != 0) as u32;

    let mut degree_two_refs_cursor = vec![0u32; column_count as usize];
    for r in 0..row_count {
        for column in rows.view(r).iter() {
            let destination = column_offsets[column as usize] + degree_two_refs_cursor[column as usize] as usize;
            degree_two_refs_cursor[column as usize] += 1;
            column_rows[destination] = r as u32;
        }
    }
    degree_two_refs_cursor.fill(0);

    // reference_bucket_offsets / reference_columns: stable counting sort of
    // columns by original reference count.
    let mut max_reference_count = 0u32;
    for column in 0..column_count as usize {
        let references = (column_offsets[column + 1] - column_offsets[column]) as u32;
        max_reference_count = max_reference_count.max(references);
    }
    let mut reference_bucket_offsets = vec![0usize; max_reference_count as usize + 2];
    for column in 0..column_count as usize {
        let references = (column_offsets[column + 1] - column_offsets[column]) as u32;
        reference_bucket_offsets[references as usize + 1] += 1;
    }
    for references in 0..=max_reference_count as usize {
        reference_bucket_offsets[references + 1] += reference_bucket_offsets[references];
    }
    let mut reference_bucket_cursor = reference_bucket_offsets.clone();
    let mut reference_columns = vec![0u32; column_count as usize];
    for column in 0..column_count as usize {
        let references = (column_offsets[column + 1] - column_offsets[column]) as u32;
        reference_columns[reference_bucket_cursor[references as usize]] = column as u32;
        reference_bucket_cursor[references as usize] += 1;
    }
    reference_bucket_cursor = reference_bucket_offsets.clone();

    let use_direct_degree_two_key =
        can_use_direct_degree_two_key(column_count, max_reference_count);
    let mut degree_two_tie_rank = vec![0u32; column_count as usize];
    let mut degree_two_rank_column = vec![0u32; column_count as usize];
    if !use_direct_degree_two_key {
        let mut next_tie_rank = 0u32;
        for references in 0..=max_reference_count {
            let begin = reference_bucket_offsets[references as usize];
            let end = reference_bucket_offsets[references as usize + 1];
            let mut index = end;
            while index > begin {
                index -= 1;
                let column = reference_columns[index] as usize;
                degree_two_tie_rank[column] = next_tie_rank;
                degree_two_rank_column[next_tie_rank as usize] = column as u32;
                next_tie_rank += 1;
            }
        }
        debug_assert!(next_tie_rank as usize == column_count as usize);
    }

    // Closures over the mutable peel state.  Implemented as inline blocks to
    // keep borrow checker happy: add_degree_two / remove_degree_two / resolve
    // are invoked from two loops below.

    macro_rules! degree_two_key {
        ($column:expr) => {{
            let column = $column as usize;
            if use_direct_degree_two_key {
                let total_references = (column_offsets[column + 1] - column_offsets[column]) as u32;
                make_direct_degree_two_key(degree_two_refs[column], total_references, column as u32)
            } else {
                ((degree_two_refs[column] as u64) << 32) | degree_two_tie_rank[column] as u64
            }
        }};
    }

    macro_rules! degree_two_column {
        ($key:expr) => {{
            if use_direct_degree_two_key {
                direct_degree_two_key_column($key)
            } else {
                degree_two_rank_column[($key as u32) as usize]
            }
        }};
    }

    // add_degree_two(row)
    macro_rules! add_degree_two {
        ($row:expr) => {{
            let row = $row;
            if row_state[row].live == 2 {
                let mut pair_xor = 0u32;
                let mut pair_count = 0u32;
                for column in rows.view(row).iter() {
                    if resolved[column as usize] != 0 {
                        continue;
                    }
                    pair_xor ^= column;
                    pair_count += 1;
                    let cref = &mut degree_two_refs[column as usize];
                    *cref += 1;
                    if *cref > 0 {
                        degree_two_queue.push(degree_two_key!(column));
                    }
                }
                debug_assert!(pair_count == 2 && pair_xor <= u16::MAX as u32);
                row_state[row].low_degree_xor = pair_xor as u16;
            }
        }};
    }

    // remove_degree_two(row, resolved_column)
    macro_rules! remove_degree_two {
        ($row:expr, $resolved_column:expr) => {{
            let row = $row;
            if row_state[row].live == 2 {
                let other = (row_state[row].low_degree_xor as u32) ^ $resolved_column;
                debug_assert!(other < column_count && resolved[other as usize] == 0);
                if degree_two_refs[other as usize] > 0 {
                    degree_two_refs[other as usize] -= 1;
                }
                row_state[row].low_degree_xor = other as u16;
            }
        }};
    }

    // resolve(column)
    macro_rules! resolve {
        ($column:expr) => {{
            let column = $column as usize;
            resolved[column] = 1;
            for ref_i in column_offsets[column]..column_offsets[column + 1] {
                let row = column_rows[ref_i] as usize;
                if row_state[row].live == 0 {
                    continue;
                }
                remove_degree_two!(row, column as u32);
                row_state[row].live -= 1;
                add_degree_two!(row);
                if row_state[row].live == 1 {
                    queue.push(row as u32);
                }
            }
        }};
    }

    for r in 0..row_count {
        add_degree_two!(r);
    }

    let mut remaining = column_count;
    let mut queue_head = 0usize;
    let mut current_max_reference_count = max_reference_count;
    while remaining > 0 {
        while queue_head < queue.len() {
            let row = queue[queue_head] as usize;
            queue_head += 1;
            if row_state[row].live != 1 {
                continue;
            }
            let column = row_state[row].low_degree_xor as u32;
            debug_assert!(column < column_count && resolved[column as usize] == 0);
            out.used_rows[row] = 1;
            out.solve_row[column as usize] = row as u32;
            out.peel_order.push(column);
            resolve!(column);
            debug_assert!(row_state[row].live == 0);
            remaining -= 1;
        }
        if remaining == 0 {
            break;
        }

        let mut best = u32::MAX;
        while let Some(&candidate) = degree_two_queue.peek() {
            let column = degree_two_column!(candidate);
            if resolved[column as usize] != 0
                || degree_two_refs[column as usize] != (candidate >> 32) as u32
            {
                degree_two_queue.pop();
                continue;
            }
            best = column;
            break;
        }
        while best == u32::MAX {
            let cursor = &mut reference_bucket_cursor[current_max_reference_count as usize];
            let end = reference_bucket_offsets[current_max_reference_count as usize + 1];
            while *cursor < end && resolved[reference_columns[*cursor] as usize] != 0 {
                *cursor += 1;
            }
            if *cursor < end {
                best = reference_columns[*cursor];
                break;
            }
            if current_max_reference_count == 0 {
                break;
            }
            current_max_reference_count -= 1;
        }
        if best == u32::MAX {
            break;
        }
        out.inactive_order.push(best);
        resolve!(best);
        remaining -= 1;
    }
    out
}

//------------------------------------------------------------------------------
// Block-data helpers (raw pointers mirror the C restrict semantics)

#[inline]
fn block_ptr(base: *mut u8, index: u64, block_bytes: usize) -> *mut u8 {
    unsafe { base.add((index as usize) * block_bytes) }
}

#[inline]
fn block_ptr_const(base: *const u8, index: u64, block_bytes: usize) -> *const u8 {
    unsafe { base.add((index as usize) * block_bytes) }
}

fn row_is_zero(data: *const u8, bytes: usize) -> bool {
    unsafe { sref(data, bytes).iter().all(|&b| b == 0) }
}

fn add_scaled_block(
    dst: *mut u8,
    scale: u8,
    src: *const u8,
    block_bytes: usize,
    stats: &mut PrecodeSolveStats,
) {
    if scale == 0 {
        return;
    }
    unsafe {
        if scale == 1 {
            gf256::add_mem(smut(dst, block_bytes), sref(src, block_bytes));
            stats.block_xors += 1;
        } else {
            gf256::muladd_mem(smut(dst, block_bytes), scale, sref(src, block_bytes));
            stats.block_mul_adds += 1;
        }
    }
}

// BatchedBlockXorAccumulator: dst ^= XOR(sources), flushed in batches.
struct BlockXorBatch {
    sources: Vec<*const u8>,
    block_bytes: usize,
}

impl BlockXorBatch {
    fn new(block_bytes: usize) -> Self {
        Self { sources: Vec::with_capacity(16), block_bytes }
    }

    #[inline]
    fn add(&mut self, source: *const u8) {
        self.sources.push(source);
    }

    fn flush_into(&mut self, dst: *mut u8) {
        if self.sources.is_empty() {
            return;
        }
        unsafe {
            let srcs: Vec<&[u8]> = self
                .sources
                .iter()
                .map(|&p| sref(p, self.block_bytes))
                .collect();
            gf256::add_multi_mem(smut(dst, self.block_bytes), &srcs);
        }
        self.sources.clear();
    }
}

// BatchedBlockXorInitializer: first flush sets dst = XOR(sources), later
// flushes accumulate.
struct BlockXorInit {
    destination: *mut u8,
    block_bytes: usize,
    destination_initially_zero: bool,
    sources: Vec<*const u8>,
    initialized: bool,
}

impl BlockXorInit {
    fn new(
        destination: *mut u8,
        block_bytes: usize,
        first_source: *const u8,
        destination_initially_zero: bool,
    ) -> Self {
        let mut sources = Vec::with_capacity(16);
        if !first_source.is_null() {
            sources.push(first_source);
        }
        Self {
            destination,
            block_bytes,
            destination_initially_zero,
            sources,
            initialized: false,
        }
    }

    #[inline]
    fn add(&mut self, source: *const u8) {
        self.sources.push(source);
    }

    fn flush(&mut self) {
        unsafe {
            if !self.initialized {
                if self.sources.is_empty() {
                    if !self.destination_initially_zero {
                        smut(self.destination, self.block_bytes).fill(0);
                    }
                } else {
                    let srcs: Vec<&[u8]> = self
                        .sources
                        .iter()
                        .map(|&p| sref(p, self.block_bytes))
                        .collect();
                    gf256::addset_multi_mem(smut(self.destination, self.block_bytes), &srcs);
                }
                self.initialized = true;
            } else if !self.sources.is_empty() {
                let srcs: Vec<&[u8]> = self
                    .sources
                    .iter()
                    .map(|&p| sref(p, self.block_bytes))
                    .collect();
                gf256::add_multi_mem(smut(self.destination, self.block_bytes), &srcs);
            }
        }
        self.sources.clear();
    }
}

// BatchedProjectionXorAccumulator: accumulator[w] ^= XOR over
// projection[source_index*words + w].  Implemented word-wise.
struct ProjectionXorBatch<'a> {
    destination: &'a mut [u64],
    source_base: &'a [u64],
    words: usize,
    sources: Vec<u32>,
}

impl<'a> ProjectionXorBatch<'a> {
    fn new(destination: &'a mut [u64], source_base: &'a [u64], words: usize) -> Self {
        Self { destination, source_base, words, sources: Vec::with_capacity(12) }
    }

    #[inline]
    fn add(&mut self, source_index: u32) {
        if self.words == 0 {
            return;
        }
        self.sources.push(source_index);
    }

    fn flush(&mut self) {
        if self.sources.is_empty() || self.words == 0 {
            return;
        }
        for w in 0..self.words {
            let mut acc = self.destination[w];
            for &source in &self.sources {
                acc ^= self.source_base[source as usize * self.words + w];
            }
            self.destination[w] = acc;
        }
        self.sources.clear();
    }
}

//------------------------------------------------------------------------------
// Accumulation helpers

fn accumulate_single_word_projection_constant_impl<XAdd>(
    column: u32,
    equation: &BinaryEquationView,
    inactive_index: &[u32],
    projection: &[u64],
    values_ptr: *const u8,
    block_bytes: usize,
    accumulator: &mut u64,
    mut constant_xor: XAdd,
    stats: &mut PrecodeSolveStats,
) -> u32
where
    XAdd: FnMut(*const u8),
{
    let mut accumulated = 0u64;
    let mut solve_column_offset = u32::MAX;
    for (offset, &other) in equation.cols().iter().enumerate() {
        if other == column {
            solve_column_offset = offset as u32;
            continue;
        }
        let index = inactive_index[other as usize];
        if index != u32::MAX {
            accumulated ^= 1u64 << (index & 63);
        } else {
            accumulated ^= projection[other as usize];
            constant_xor(block_ptr_const(values_ptr, other as u64, block_bytes));
            stats.block_xors += 1;
        }
    }
    *accumulator = accumulated;
    solve_column_offset
}

fn accumulate_single_word_residual_projection(
    equation: &BinaryEquationView,
    inactive_index: &[u32],
    projection: &[u64],
    values_ptr: *const u8,
    block_bytes: usize,
    accumulator: &mut u64,
    rhs_xor: &mut BlockXorBatch,
    stats: &mut PrecodeSolveStats,
) {
    let mut accumulated = 0u64;
    for column in equation.iter() {
        let index = inactive_index[column as usize];
        if index != u32::MAX {
            accumulated ^= 1u64 << (index & 63);
        } else {
            accumulated ^= projection[column as usize];
            rhs_xor.add(block_ptr_const(values_ptr, column as u64, block_bytes));
            stats.block_xors += 1;
        }
    }
    *accumulator = accumulated;
}

fn accumulate_peeled_projection_constant<XAdd>(
    column: u32,
    equation: &BinaryEquationView,
    inactive_index: &[u32],
    words: usize,
    projection: &[u64],
    values_ptr: *const u8,
    block_bytes: usize,
    accumulator: &mut [u64],
    mut constant_xor: XAdd,
    stats: &mut PrecodeSolveStats,
) -> u32
where
    XAdd: FnMut(*const u8),
{
    // projection_xor over accumulator[0..words] using projection as base.
    let mut sources: Vec<u32> = Vec::with_capacity(12);
    let mut solve_column_offset = u32::MAX;
    for (offset, &other) in equation.cols().iter().enumerate() {
        if other == column {
            solve_column_offset = offset as u32;
            continue;
        }
        let index = inactive_index[other as usize];
        if index != u32::MAX {
            accumulator[index as usize >> 6] ^= 1u64 << (index & 63);
        } else {
            sources.push(other);
            constant_xor(block_ptr_const(values_ptr, other as u64, block_bytes));
            stats.block_xors += 1;
        }
    }
    if !sources.is_empty() && words != 0 {
        for w in 0..words {
            let mut acc = accumulator[w];
            for &source in &sources {
                acc ^= projection[source as usize * words + w];
            }
            accumulator[w] = acc;
        }
    }
    solve_column_offset
}

//------------------------------------------------------------------------------
// Residual insertion

#[derive(Clone,Copy)]
enum ResidualInsertResult {
    Dependent,
    Inserted,
    Inconsistent,
    Independent,
}

fn add_scaled_residual_coefficients(
    destination: &mut [u8],
    scale: u8,
    source: &[u8],
) {
    if source.len() >= K_RESIDUAL_COEFFICIENT_BULK_THRESHOLD as usize {
        gf256::muladd_mem(destination, scale, source);
        return;
    }
    for (d, &s) in destination.iter_mut().zip(source.iter()) {
        *d ^= gf256::mul(s, scale);
    }
}

fn scale_residual_coefficients(coefficients: &mut [u8], scale: u8) {
    if coefficients.len() >= K_RESIDUAL_COEFFICIENT_BULK_THRESHOLD as usize {
        {
            let tmp = coefficients.to_vec();
            gf256::mul_mem(coefficients, &tmp, scale);
        }
        return;
    }
    for c in coefficients.iter_mut() {
        *c = gf256::mul(*c, scale);
    }
}

fn insert_residual_row(
    coeff: &mut [u8],
    rhs: &mut [u8],
    r: usize,
    block_bytes: usize,
    pivot_coeff: &mut [u8],
    pivot_rhs: &mut [u8],
    have_pivot: &mut [u8],
    rank: &mut u32,
    stats: &mut PrecodeSolveStats,
    allow_insert: bool,
    batched_rhs_min_block_bytes: u32,
) -> ResidualInsertResult {
    let rhs_ptr = rhs.as_mut_ptr();
    let pivot_coeff_ptr = pivot_coeff.as_mut_ptr();
    let pivot_rhs_ptr = pivot_rhs.as_mut_ptr();
    if (block_bytes as u32) < batched_rhs_min_block_bytes {
        for j in 0..r {
            let scale = coeff[j];
            if scale == 0 || have_pivot[j] == 0 {
                continue;
            }
            unsafe {
                let pivot = sref(pivot_coeff_ptr.add(j * r + j), r - j);
                if scale == 1 {
                    for k in j..r {
                        coeff[k] ^= pivot[k - j];
                    }
                } else {
                    let dst = smut(coeff.as_mut_ptr().add(j), r - j);
                    add_scaled_residual_coefficients(dst, scale, pivot);
                }
                add_scaled_block(
                    rhs_ptr,
                    scale,
                    pivot_rhs_ptr.add(j * block_bytes),
                    block_bytes,
                    stats,
                );
            }
        }
    } else {
        // Batched RHS variant (unreachable with kNeverBatchResidualRhs).
        let mut rhs_xor = BlockXorBatch::new(block_bytes);
        for j in 0..r {
            let scale = coeff[j];
            if scale == 0 || have_pivot[j] == 0 {
                continue;
            }
            unsafe {
                let pivot = sref(pivot_coeff_ptr.add(j * r + j), r - j);
                if scale == 1 {
                    for k in j..r {
                        coeff[k] ^= pivot[k - j];
                    }
                } else {
                    let dst = smut(coeff.as_mut_ptr().add(j), r - j);
                    add_scaled_residual_coefficients(dst, scale, pivot);
                }
                let pivot_value = pivot_rhs_ptr.add(j * block_bytes);
                if scale == 1 {
                    rhs_xor.add(pivot_value);
                    stats.block_xors += 1;
                } else {
                    add_scaled_block(rhs_ptr, scale, pivot_value, block_bytes, stats);
                }
            }
        }
        rhs_xor.flush_into(rhs_ptr);
    }

    let mut pivot_column = r;
    for j in 0..r {
        if coeff[j] != 0 {
            pivot_column = j;
            break;
        }
    }
    if pivot_column == r {
        return if row_is_zero(rhs_ptr, block_bytes) {
            ResidualInsertResult::Dependent
        } else {
            ResidualInsertResult::Inconsistent
        };
    }
    if !allow_insert {
        return ResidualInsertResult::Independent;
    }
    if have_pivot[pivot_column] != 0 {
        return ResidualInsertResult::Inconsistent;
    }

    let pivot_value = coeff[pivot_column];
    if pivot_value != 1 {
        let inverse = gf256::inv(pivot_value);
        scale_residual_coefficients(&mut coeff[pivot_column..r], inverse);
        unsafe {
            gf256::div_mem_inplace(smut(rhs_ptr, block_bytes), pivot_value);
        }
        stats.block_mul_adds += 1;
    }

    for existing in 0..r {
        if have_pivot[existing] == 0 {
            continue;
        }
        let scale = unsafe { *pivot_coeff_ptr.add(existing * r + pivot_column) };
        if scale == 0 {
            continue;
        }
        unsafe {
            let dst = smut(pivot_coeff_ptr.add(existing * r + pivot_column), r - pivot_column);
            let src = sref(coeff.as_ptr().add(pivot_column), r - pivot_column);
            if scale == 1 {
                for k in 0..dst.len() {
                    dst[k] ^= src[k];
                }
            } else {
                add_scaled_residual_coefficients(dst, scale, src);
            }
            add_scaled_block(
                pivot_rhs_ptr.add(existing * block_bytes),
                scale,
                rhs_ptr,
                block_bytes,
                stats,
            );
        }
    }

    unsafe {
        std::ptr::copy_nonoverlapping(
            coeff.as_ptr(),
            pivot_coeff_ptr.add(pivot_column * r),
            r,
        );
        std::ptr::copy_nonoverlapping(
            rhs_ptr,
            pivot_rhs_ptr.add(pivot_column * block_bytes),
            block_bytes,
        );
    }
    have_pivot[pivot_column] = 1;
    *rank += 1;
    ResidualInsertResult::Inserted
}

//------------------------------------------------------------------------------
// Cached periodic heavy table (H=12 production profile)

fn cached_periodic_heavy_table() -> &'static [u64] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<u64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0u64; (K_CACHED_PERIODIC_WINDOW * K_CACHED_PERIODIC_WORDS as u32) as usize];
        for residue in 0..K_CACHED_PERIODIC_WINDOW {
            let packed = &mut table[residue as usize * K_CACHED_PERIODIC_WORDS..(residue as usize + 1) * K_CACHED_PERIODIC_WORDS];
            for heavy in 0..K_CACHED_PERIODIC_HEAVY_ROWS {
                packed[(heavy >> 3) as usize] |= (heavy_coefficient(heavy, residue, K_CACHED_PERIODIC_HEAVY_ROWS) as u64)
                    << ((heavy & 7) * 8);
            }
        }
        table
    })
}

fn project_cached_periodic_heavy_by_peel(
    rows: &BinaryEquationArena,
    peel: &PeelResult,
    column_count: u32,
    projected_heavy: &mut [u64],
) {
    debug_assert_eq!(K_CACHED_PERIODIC_WORDS, 2);
    debug_assert_eq!(
        peel.peel_order.len() + peel.inactive_order.len(),
        column_count as usize
    );
    debug_assert_eq!(projected_heavy.len(), peel.inactive_order.len() * K_CACHED_PERIODIC_WORDS);

    let mut propagated = vec![0u64; column_count as usize * K_CACHED_PERIODIC_WORDS];
    let periodic = cached_periodic_heavy_table();
    let mut residue = 0u32;
    for column in 0..column_count {
        let destination = &mut propagated[column as usize * K_CACHED_PERIODIC_WORDS..(column as usize + 1) * K_CACHED_PERIODIC_WORDS];
        let source = &periodic[residue as usize * K_CACHED_PERIODIC_WORDS..(residue as usize + 1) * K_CACHED_PERIODIC_WORDS];
        destination[0] = source[0];
        destination[1] = source[1];
        residue += 1;
        if residue == K_CACHED_PERIODIC_WINDOW {
            residue = 0;
        }
    }

    for &column in peel.peel_order.iter().rev() {
        let solve_row = peel.solve_row[column as usize];
        debug_assert!(solve_row != u32::MAX);
        let dependencies = rows.solve_dependencies(solve_row as usize);
        let packed_index = column as usize * K_CACHED_PERIODIC_WORDS;
        let low = propagated[packed_index];
        let high = propagated[packed_index + 1];
        for dependency in dependencies.iter() {
            let destination = &mut propagated[dependency as usize * K_CACHED_PERIODIC_WORDS..(dependency as usize + 1) * K_CACHED_PERIODIC_WORDS];
            destination[0] ^= low;
            destination[1] ^= high;
        }
    }

    for (inactive, &column) in peel.inactive_order.iter().enumerate() {
        let source = &propagated[column as usize * K_CACHED_PERIODIC_WORDS..(column as usize + 1) * K_CACHED_PERIODIC_WORDS];
        let destination = &mut projected_heavy[inactive * K_CACHED_PERIODIC_WORDS..(inactive + 1) * K_CACHED_PERIODIC_WORDS];
        destination[0] = source[0];
        destination[1] = source[1];
    }
}

// Tiny H=12, L < 244: substitute selected peel equations into heavy rows.
fn prepare_tiny_periodic_heavy_by_peel(
    rows: &BinaryEquationArena,
    peel: &PeelResult,
    column_count: u32,
    block_bytes: usize,
    projected_heavy: &mut [u64],
    heavy_rhs: &mut [u8],
    values_ptr: *const u8,
    stats: &mut PrecodeSolveStats,
) {
    debug_assert_eq!(K_CACHED_PERIODIC_WORDS, 2);
    let r = peel.inactive_order.len() as u32;
    debug_assert!((column_count as usize) < K_CACHED_PERIODIC_WINDOW as usize);
    debug_assert_eq!(peel.peel_order.len() + peel.inactive_order.len(), column_count as usize);
    debug_assert_eq!(projected_heavy.len(), r as usize * K_CACHED_PERIODIC_WORDS);
    debug_assert_eq!(heavy_rhs.len(), K_CACHED_PERIODIC_HEAVY_ROWS as usize * block_bytes);

    let mut propagated = vec![0u64; column_count as usize * K_CACHED_PERIODIC_WORDS];
    for column in 0..column_count {
        let x = K_CACHED_PERIODIC_HEAVY_ROWS + column;
        let packed = &mut propagated[column as usize * K_CACHED_PERIODIC_WORDS..(column as usize + 1) * K_CACHED_PERIODIC_WORDS];
        for heavy in 0..K_CACHED_PERIODIC_HEAVY_ROWS {
            packed[(heavy >> 3) as usize] |=
                (gf256::inv((x ^ heavy) as u8) as u64) << ((heavy & 7) * 8);
        }
    }

    // heavy destinations as raw pointers into heavy_rhs
    let heavy_base = heavy_rhs.as_mut_ptr();
    let heavy_destinations: Vec<*mut u8> = (0..K_CACHED_PERIODIC_HEAVY_ROWS as usize)
        .map(|heavy| block_ptr(heavy_base, heavy as u64, block_bytes))
        .collect();

    for &column in peel.peel_order.iter().rev() {
        let solve_row = peel.solve_row[column as usize];
        debug_assert!(solve_row != u32::MAX);
        let equation = rows.solve_dependencies(solve_row as usize);
        let packed_index = column as usize * K_CACHED_PERIODIC_WORDS;
        let low = propagated[packed_index];
        let high = propagated[packed_index + 1];
        if let Some(data) = equation.data {
            let mut heavy_scales = [0u8; K_CACHED_PERIODIC_HEAVY_ROWS as usize];
            for heavy in 0..K_CACHED_PERIODIC_HEAVY_ROWS as usize {
                heavy_scales[heavy] = ((if heavy < 8 { low } else { high }) >> ((heavy & 7) * 8)) as u8;
            }
            let src = data.as_ptr();
            for heavy in 0..K_CACHED_PERIODIC_HEAVY_ROWS as usize {
                add_scaled_block(
                    heavy_destinations[heavy],
                    heavy_scales[heavy],
                    src,
                    block_bytes,
                    stats,
                );
            }
        }
        for dependency in equation.iter() {
            let destination = &mut propagated[dependency as usize * K_CACHED_PERIODIC_WORDS..(dependency as usize + 1) * K_CACHED_PERIODIC_WORDS];
            destination[0] ^= low;
            destination[1] ^= high;
        }
    }

    for (inactive, &column) in peel.inactive_order.iter().enumerate() {
        let source = &propagated[column as usize * K_CACHED_PERIODIC_WORDS..(column as usize + 1) * K_CACHED_PERIODIC_WORDS];
        let destination = &mut projected_heavy[inactive * K_CACHED_PERIODIC_WORDS..(inactive + 1) * K_CACHED_PERIODIC_WORDS];
        destination[0] = source[0];
        destination[1] = source[1];
    }
}

//------------------------------------------------------------------------------
// Packed binary residual row insertion

#[inline(always)]
fn nonzero_lowest_bit_index64(x: u64) -> u32 {
    x.trailing_zeros()
}

fn packed_word_count(bit_count: u32) -> usize {
    (bit_count / 64 + if bit_count & 63 != 0 { 1 } else { 0 }) as usize
}

fn insert_packed_binary_residual_row(
    coeff: &mut [u64],
    rhs: &mut [u8],
    r: usize,
    words: usize,
    block_bytes: usize,
    pivot_coeff: &mut [u64],
    pivot_rhs: &mut [u8],
    have_pivot: &mut [u8],
    rank: &mut u32,
    stats: &mut PrecodeSolveStats,
) -> ResidualInsertResult {
    debug_assert!(r > 0 && words == packed_word_count(r as u32));
    debug_assert_eq!(coeff.len(), words);
    debug_assert_eq!(pivot_coeff.len(), (r + 1) * words);
    debug_assert_eq!(pivot_rhs.len(), r * block_bytes);
    debug_assert_eq!(have_pivot.len(), r);

    if (r & 63) != 0 {
        coeff[words - 1] &= (1u64 << (r & 63)) - 1;
    }

    // Reduce in ascending pivot order using occupied-pivot candidates.
    for word in 0..words {
        let mut minimum_bit = 0u32;
        loop {
            let candidates = coeff[word] & pivot_coeff[r * words + word];
            let candidates = if minimum_bit != 0 {
                candidates & (u64::MAX << minimum_bit)
            } else {
                candidates
            };
            if candidates == 0 {
                break;
            }
            let bit = nonzero_lowest_bit_index64(candidates);
            let column = (word << 6) + bit as usize;
            debug_assert!(column < r && have_pivot[column] != 0);
            for pivot_word in word..words {
                coeff[pivot_word] ^= pivot_coeff[column * words + pivot_word];
            }
            unsafe {
                add_scaled_block(
                    rhs.as_mut_ptr(),
                    1,
                    pivot_rhs.as_ptr().add(column * block_bytes),
                    block_bytes,
                    stats,
                );
            }
            if bit == 63 {
                break;
            }
            minimum_bit = bit + 1;
        }
    }

    let mut pivot_column = r;
    for word in 0..words {
        if coeff[word] != 0 {
            pivot_column = (word << 6) + nonzero_lowest_bit_index64(coeff[word]) as usize;
            break;
        }
    }
    if pivot_column >= r {
        return if row_is_zero(rhs.as_ptr(), block_bytes) {
            ResidualInsertResult::Dependent
        } else {
            ResidualInsertResult::Inconsistent
        };
    }
    if have_pivot[pivot_column] != 0 {
        return ResidualInsertResult::Inconsistent;
    }

    // Eliminate the new pivot from every established row (RREF).
    let pivot_word = pivot_column >> 6;
    let pivot_bit = 1u64 << (pivot_column & 63);
    for occupied_word in 0..words {
        let mut occupied = pivot_coeff[r * words + occupied_word];
        while occupied != 0 {
            let bit = nonzero_lowest_bit_index64(occupied);
            let existing = (occupied_word << 6) + bit as usize;
            debug_assert!(existing < r && have_pivot[existing] != 0);
            if pivot_coeff[existing * words + pivot_word] & pivot_bit != 0 {
                for word in pivot_word..words {
                    pivot_coeff[existing * words + word] ^= coeff[word];
                }
                unsafe {
                    add_scaled_block(
                        pivot_rhs.as_mut_ptr().add(existing * block_bytes),
                        1,
                        rhs.as_ptr(),
                        block_bytes,
                        stats,
                    );
                }
            }
            occupied &= occupied - 1;
        }
    }

    pivot_coeff[pivot_column * words..(pivot_column + 1) * words].copy_from_slice(&coeff[..words]);
    pivot_rhs[pivot_column * block_bytes..(pivot_column + 1) * block_bytes]
        .copy_from_slice(&rhs[..block_bytes]);
    have_pivot[pivot_column] = 1;
    pivot_coeff[r * words + pivot_word] |= pivot_bit;
    *rank += 1;
    ResidualInsertResult::Inserted
}

//------------------------------------------------------------------------------
// Packet block evaluation

fn evaluate_packet_tail_paired(
    params: &tools::PeelRowParameters,
    source_count: u32,
    precode_count: u32,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    intermediate_ptr: *const u8,
    block_bytes: usize,
    block_out: *mut u8,
) {
    let mut source = tools::PeelRowIterator::new(
        &params,
        source_count as u16,
        runtime.source_prime(),
    );
    unsafe {
        let first_source = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
        let _ = source.iterate();
        let second = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
        gf256::addset_mem(smut(block_out, block_bytes), sref(first_source, block_bytes), sref(second, block_bytes));

        let mut pending: *const u8 = std::ptr::null();
        macro_rules! consume {
            ($term:expr) => {{
                let term = $term;
                if !pending.is_null() {
                    gf256::add2_mem(
                        smut(block_out, block_bytes),
                        sref(pending, block_bytes),
                        sref(term, block_bytes),
                    );
                    pending = std::ptr::null();
                } else {
                    pending = term;
                }
            }};
        }
        while source.iterate() {
            consume!(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes));
        }
        if config.mix_count == 1 {
            consume!(block_ptr_const(
                intermediate_ptr,
                (source_count + params.mix_first as u32) as u64,
                block_bytes
            ));
        } else {
            let mix = tools::RowMixIterator::new(
                params,
                precode_count as u16,
                runtime.precode_prime(),
            );
            for i in 0..config.mix_count as usize {
                consume!(block_ptr_const(
                    intermediate_ptr,
                    (source_count + mix.columns[i] as u32) as u64,
                    block_bytes
                ));
            }
        }
        if !pending.is_null() {
            gf256::add_mem(smut(block_out, block_bytes), sref(pending, block_bytes));
        }
    }
}

fn evaluate_packet_set_xor(
    params: &tools::PeelRowParameters,
    source_count: u32,
    precode_count: u32,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    intermediate_ptr: *const u8,
    block_bytes: usize,
    block_out: *mut u8,
) {
    let mut source = tools::PeelRowIterator::new(
        &params,
        source_count as u16,
        runtime.source_prime(),
    );
    let mut sources: Vec<*const u8> = Vec::with_capacity(K_PACKET_SET_XOR_MAX_TERMS);
    loop {
        sources.push(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes));
        if !source.iterate() {
            break;
        }
    }
    if config.mix_count == 1 {
        sources.push(block_ptr_const(
            intermediate_ptr,
            (source_count + params.mix_first as u32) as u64,
            block_bytes,
        ));
    } else {
        let mix = tools::RowMixIterator::new(
            params,
            precode_count as u16,
            runtime.precode_prime(),
        );
        for i in 0..config.mix_count as usize {
            sources.push(block_ptr_const(
                intermediate_ptr,
                (source_count + mix.columns[i] as u32) as u64,
                block_bytes,
            ));
        }
    }
    unsafe {
        let srcs: Vec<&[u8]> = sources.iter().map(|&p| sref(p, block_bytes)).collect();
        gf256::addset_multi_mem(smut(block_out, block_bytes), &srcs);
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_packet_block_impl(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    intermediate_ptr: *const u8,
    block_bytes: usize,
    block_id: u32,
    block_out: *mut u8,
    block_ops_out: Option<&mut u64>,
    _validate_system: bool,
) -> bool {
    let k = system.params.block_count;
    let p_wide = system.params.staircase as u64
        + system.params.dense_rows as u64
        + system.params.heavy_rows as u64;
    if intermediate_ptr.is_null()
        || block_out.is_null()
        || block_bytes == 0
        || block_bytes > 0x7fff_ffff
        || p_wide > u32::MAX as u64
        || !runtime.is_valid_for(k, p_wide as u32, config.mix_count)
    {
        return false;
    }
    let p = p_wide as u32;
    let mut params = tools::PeelRowParameters::default();
    params.initialize(
        packet_row_seed_for_block_id(block_id),
        packet_peel_seed_for_block_id(block_id, config),
        k as u16,
        p as u16,
    );
    let mut operations = 1u64;
    let packet_terms = params.peel_count as u32 + config.mix_count;
    if block_bytes <= K_PACKET_TAIL_PAIR_MAX_BLOCK_BYTES as usize
        && packet_terms >= K_PACKET_TAIL_PAIR_MIN_TERMS
    {
        if k >= 10000 && block_bytes >= 1280 && packet_terms as usize <= K_PACKET_SET_XOR_MAX_TERMS {
            evaluate_packet_set_xor(
                &params, k, p, config, runtime, intermediate_ptr, block_bytes, block_out,
            );
        } else {
            evaluate_packet_tail_paired(
                &params, k, p, config, runtime, intermediate_ptr, block_bytes, block_out,
            );
        }
        if let Some(ops) = block_ops_out {
            *ops = packet_terms as u64;
        }
        return true;
    }

    let mut source = tools::PeelRowIterator::new(
        &params,
        k as u16,
        runtime.source_prime(),
    );
    unsafe {
        let first_source = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
        if config.mix_count == K_CERTIFIED_PACKET_MIX_COUNT {
            let mix = tools::RowMixIterator::new(
                &params,
                p as u16,
                runtime.precode_prime(),
            );
            if source.iterate() {
                let second = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
                gf256::addset_mem(smut(block_out, block_bytes), sref(first_source, block_bytes), sref(second, block_bytes));
                operations += 1;
                while source.iterate() {
                    gf256::add_mem(
                        smut(block_out, block_bytes),
                        sref(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes), block_bytes),
                    );
                    operations += 1;
                }
                gf256::add_mem(
                    smut(block_out, block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[0] as u32) as u64, block_bytes), block_bytes),
                );
                operations += 1;
            } else {
                gf256::addset_mem(
                    smut(block_out, block_bytes),
                    sref(first_source, block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[0] as u32) as u64, block_bytes), block_bytes),
                );
                operations += 1;
            }
            gf256::add2_mem(
                smut(block_out, block_bytes),
                sref(block_ptr_const(intermediate_ptr, (k + mix.columns[1] as u32) as u64, block_bytes), block_bytes),
                sref(block_ptr_const(intermediate_ptr, (k + mix.columns[2] as u32) as u64, block_bytes), block_bytes),
            );
            operations += 2;
        } else if config.mix_count == 2 {
            let mix = tools::RowMixIterator::new(
                &params,
                p as u16,
                runtime.precode_prime(),
            );
            if source.iterate() {
                let second = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
                gf256::addset_mem(smut(block_out, block_bytes), sref(first_source, block_bytes), sref(second, block_bytes));
                operations += 1;
                while source.iterate() {
                    gf256::add_mem(
                        smut(block_out, block_bytes),
                        sref(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes), block_bytes),
                    );
                    operations += 1;
                }
                gf256::add2_mem(
                    smut(block_out, block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[0] as u32) as u64, block_bytes), block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[1] as u32) as u64, block_bytes), block_bytes),
                );
                operations += 2;
            } else {
                gf256::addset_mem(
                    smut(block_out, block_bytes),
                    sref(first_source, block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[0] as u32) as u64, block_bytes), block_bytes),
                );
                operations += 1;
                gf256::add_mem(
                    smut(block_out, block_bytes),
                    sref(block_ptr_const(intermediate_ptr, (k + mix.columns[1] as u32) as u64, block_bytes), block_bytes),
                );
                operations += 1;
            }
        } else {
            // MixCount == 1
            let mix_source = block_ptr_const(
                intermediate_ptr,
                (k + params.mix_first as u32) as u64,
                block_bytes,
            );
            if params.peel_count == 1 {
                gf256::addset_mem(smut(block_out, block_bytes), sref(first_source, block_bytes), sref(mix_source, block_bytes));
                operations += 1;
            } else {
                let _ = source.iterate();
                let second = block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes);
                gf256::addset_mem(smut(block_out, block_bytes), sref(first_source, block_bytes), sref(second, block_bytes));
                operations += 1;
                if params.peel_count == 2 {
                    gf256::add_mem(smut(block_out, block_bytes), sref(mix_source, block_bytes));
                    operations += 1;
                } else {
                    let mut source_index = 2u32;
                    while source_index + 1 < params.peel_count as u32 {
                        let _ = source.iterate();
                        gf256::add_mem(
                            smut(block_out, block_bytes),
                            sref(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes), block_bytes),
                        );
                        operations += 1;
                        source_index += 1;
                    }
                    let _ = source.iterate();
                    gf256::add2_mem(
                        smut(block_out, block_bytes),
                        sref(block_ptr_const(intermediate_ptr, source.get_column() as u64, block_bytes), block_bytes),
                        sref(mix_source, block_bytes),
                    );
                    operations += 2;
                }
            }
        }
    }
    if let Some(ops) = block_ops_out {
        *ops = operations;
    }
    true
}

pub fn evaluate_packet_block(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    intermediate: &[u8],
    block_bytes: usize,
    block_id: u32,
    block_out: &mut [u8],
    block_ops_out: Option<&mut u64>,
) -> bool {
    let p_wide = system.params.staircase as u64
        + system.params.dense_rows as u64
        + system.params.heavy_rows as u64;
    let mut runtime = PacketRowRuntime::default();
    if p_wide > u32::MAX as u64
        || {
            runtime = PacketRowRuntime::initialize(system.params.block_count, p_wide as u32, config.mix_count);
            runtime.source_prime() == 0
        }
        || !has_valid_shape(system)
    {
        return false;
    }
    if !validate_precode_system_pub(system) {
        return false;
    }

    evaluate_packet_block_impl(
        system,
        config,
        &runtime,
        intermediate.as_ptr(),
        block_bytes,
        block_id,
        block_out.as_mut_ptr(),
        block_ops_out,
        true,
    )
}

pub fn evaluate_packet_block_for_validated_system_with_runtime(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    intermediate: &[u8],
    block_bytes: usize,
    block_id: u32,
    block_out: &mut [u8],
    block_ops_out: Option<&mut u64>,
) -> bool {
    evaluate_packet_block_impl(
        system,
        config,
        runtime,
        intermediate.as_ptr(),
        block_bytes,
        block_id,
        block_out.as_mut_ptr(),
        block_ops_out,
        false,
    )
}

fn has_valid_shape(system: &PrecodeSystem) -> bool {
    super::precode::has_valid_precode_system_shape(system)
}

fn validate_precode_system_pub(system: &PrecodeSystem) -> bool {
    super::precode::validate_precode_system(system)
}

//------------------------------------------------------------------------------
// Cold solve

fn checked_block_storage(block_count: u32, block_bytes: u32) -> Option<usize> {
    if block_count == 0 || block_bytes == 0 || block_bytes > 0x7fff_ffff {
        return None;
    }
    let bytes = block_count as u64 * block_bytes as u64;
    if bytes > usize::MAX as u64 {
        return None;
    }
    Some(bytes as usize)
}

fn solve_output_aliases_resume_state(
    output_len: usize,
    state: &PrecodeSolveResumeState,
) -> bool {
    // In Rust the output is a separate Vec; aliasing is impossible by
    // construction.  Kept for API parity.
    let _ = (output_len, state);
    false
}

#[allow(clippy::too_many_arguments)]
fn solve_precode_system_impl(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    packets: &[SolvePacket],
    block_bytes: u32,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    resume_state: Option<&mut PrecodeSolveResumeState>,
    resume_persistent_byte_limit: usize,
    packed_residual_policy: PackedBinaryResidualPolicy,
    validate_system: bool,
) -> WirehairResult {
    if packed_residual_policy != PackedBinaryResidualPolicy::GenericCheckpoint
        && packed_residual_policy != PackedBinaryResidualPolicy::DecoderReceive
    {
        return WirehairResult::InvalidInput;
    }
    // Rust cannot express the C stats/stats-member alias; callers pass
    // independent objects by construction.
    let mut st = PrecodeSolveStats::default();
    let k = system.params.block_count;
    let s = system.params.staircase;
    let d2 = system.params.dense_rows;
    let h = system.params.heavy_rows;
    let p_wide = s as u64 + d2 as u64 + h as u64;
    if p_wide > u32::MAX as u64
        || !runtime.is_valid_for(k, p_wide as u32, config.mix_count)
        || (validate_system && !has_valid_shape(system))
    {
        return WirehairResult::InvalidInput;
    }
    let p = p_wide as u32;
    let l = k + p;
    let value_bytes = match checked_block_storage(l, block_bytes) {
        Some(v) => v,
        None => return WirehairResult::InvalidInput,
    };
    for packet in packets {
        if packet.data.is_empty() {
            return WirehairResult::InvalidInput;
        }
    }
    if validate_system && !validate_precode_system_pub(system) {
        return WirehairResult::InvalidInput;
    }
    if packets.len() < k as usize {
        return WirehairResult::NeedMore;
    }


    let mut stats_slot = stats;
    macro_rules! publish_stats {
        () => {
            if let Some(s) = stats_slot.as_deref_mut() {
                *s = st;
            }
        };
    }
    macro_rules! terminal_error {
        () => {{
            publish_stats!();
            return WirehairResult::Error;
        }};
    }

    let bb = block_bytes as usize;
    let phase_start = Instant::now();

    // Build the binary equation arena.
    let row_count_wide = s as u64 + d2 as u64 + packets.len() as u64;
    if row_count_wide > u32::MAX as u64 {
        publish_stats!();
        return WirehairResult::Oom;
    }
    let row_count = row_count_wide as usize;
    let dense_basis_rows = &system.dense_basis_row_columns;

    let reference_count_cell = std::cell::Cell::new(0usize);
    let mut add_references = |count: usize| -> bool {
        let reference_count = reference_count_cell.get();
        if count > usize::MAX - reference_count {
            return false;
        }
        reference_count_cell.set(reference_count + count);
        true
    };
    for columns in &system.staircase_rows {
        if !add_references(columns.len()) {
            publish_stats!();
            return WirehairResult::Oom;
        }
    }
    for columns in dense_basis_rows {
        if !add_references(columns.len()) {
            publish_stats!();
            return WirehairResult::Oom;
        }
    }
    let reserve_per_packet = K_RESERVED_PEEL_REFERENCES_PER_PACKET + config.mix_count as usize;
    if packets.len() > (usize::MAX - reference_count_cell.get()) / reserve_per_packet {
        publish_stats!();
        return WirehairResult::Oom;
    }
    let reserved_reference_count = reference_count_cell.get() + packets.len() * reserve_per_packet;

    let mut rows = BinaryEquationArena::initialize(row_count, reserved_reference_count);
    for columns in &system.staircase_rows {
        rows.append_row(columns, None);
        st.binary_row_references += columns.len() as u64;
    }
    for columns in dense_basis_rows {
        rows.append_row(columns, None);
        st.binary_row_references += columns.len() as u64;
    }
    for (packet_index, packet) in packets.iter().enumerate() {
        let mut packet_references = 0usize;
        rows.begin_row(Some(packet.data));
        let packet_data: &[u8] = packet.data;
        let generated = for_each_packet_matrix_column(
            k,
            p,
            packet.block_id,
            config,
            runtime,
            |count| packet_references = count,
            |column| rows.append_column(column),
        );
        let _ = packet_data;
        if !generated || packet_references == 0 {
            return WirehairResult::InvalidInput;
        }
        if !add_references(packet_references) {
            publish_stats!();
            return WirehairResult::Oom;
        }
        rows.end_row();
        st.binary_row_references += packet_references as u64;
        let _ = packet_index;
    }
    if !rows.is_complete(row_count, reference_count_cell.get()) {
        publish_stats!();
        return WirehairResult::Error;
    }
    st.binary_row_storage_bytes = rows.storage_bytes();
    st.binary_row_storage_allocations = rows.storage_allocations();
    st.packet_rows = packets.len() as u32;
    let build_ns = phase_start.elapsed().as_nanos() as u64;
    st.build_nanoseconds = build_ns;

    // Peel.
    let peel_start = Instant::now();
    let mut peel = peel_binary_rows(l, &rows);
    st.binary_adjacency_storage_bytes = peel.adjacency_storage_bytes;
    st.binary_adjacency_storage_allocations = peel.adjacency_storage_allocations;
    if peel.peel_order.len() + peel.inactive_order.len() != l as usize {
        terminal_error!();
    }
    let r = peel.inactive_order.len() as u32;
    st.peeled_columns = peel.peel_order.len() as u32;
    st.inactivated_columns = r;
    st.peel_nanoseconds = peel_start.elapsed().as_nanos() as u64;
    if r > K_MAX_INACTIVE_COLUMNS {
        publish_stats!();
        return WirehairResult::NeedMore;
    }

    let project_start = Instant::now();
    let words = packed_word_count(r);
    let mut inactive_index = vec![u32::MAX; l as usize];
    for (i, &column) in peel.inactive_order.iter().enumerate() {
        inactive_index[column as usize] = i as u32;
    }
    let projection_words = (l as usize) * words;
    let mut projection = vec![0u64; projection_words];
    let mut values = vec![0u8; value_bytes];
    let values_ptr = values.as_mut_ptr();
    let values_const = values.as_ptr();
    let mut accumulator = vec![0u64; words];
    let enable_fused_block_initialization = k >= K_FUSED_BLOCK_XOR_INIT_MIN_BLOCK_COUNT
        && block_bytes >= K_FUSED_BLOCK_XOR_INIT_MIN_BLOCK_BYTES;
    let single_word_projection = words == 1;

    // Affine projection of peeled columns onto inactive variables.
    if !single_word_projection {
        for &column in &peel.peel_order {
            accumulator.fill(0);
            let constant = block_ptr(values_ptr, column as u64, bb);
            let solve_row = peel.solve_row[column as usize];
            let equation = rows.view(solve_row as usize);
            if equation.size() == 0 {
                terminal_error!();
            }
            let initialization_sources = equation.size() - 1 + if equation.data.is_some() { 1 } else { 0 };
            let solve_column_offset;
            if enable_fused_block_initialization && initialization_sources <= 16 {
                let mut constant_xor = BlockXorInit::new(
                    constant,
                    bb,
                    equation.data.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                    true,
                );
                solve_column_offset = accumulate_peeled_projection_constant(
                    column,
                    &equation,
                    &inactive_index,
                    words,
                    &projection,
                    values_const,
                    bb,
                    &mut accumulator,
                    |p| constant_xor.add(p),
                    &mut st,
                );
                constant_xor.flush();
            } else {
                if let Some(data) = equation.data {
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), constant, bb);
                    }
                }
                let mut constant_xor = BlockXorBatch::new(bb);
                solve_column_offset = accumulate_peeled_projection_constant(
                    column,
                    &equation,
                    &inactive_index,
                    words,
                    &projection,
                    values_const,
                    bb,
                    &mut accumulator,
                    |p| constant_xor.add(p),
                    &mut st,
                );
                constant_xor.flush_into(constant);
            }
            if solve_column_offset == u32::MAX {
                terminal_error!();
            }
            rows.move_solve_column_to_end(solve_row as usize, solve_column_offset as usize);
            for w in 0..words {
                projection[column as usize * words + w] = accumulator[w];
            }
        }
    } else {
        for &column in &peel.peel_order {
            let mut accumulated_word = 0u64;
            let constant = block_ptr(values_ptr, column as u64, bb);
            let solve_row = peel.solve_row[column as usize];
            let equation = rows.view(solve_row as usize);
            if equation.size() == 0 {
                terminal_error!();
            }
            let initialization_sources = equation.size() - 1 + if equation.data.is_some() { 1 } else { 0 };
            let solve_column_offset;
            if enable_fused_block_initialization && initialization_sources <= 16 {
                let mut constant_xor = BlockXorInit::new(
                    constant,
                    bb,
                    equation.data.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                    true,
                );
                solve_column_offset = accumulate_single_word_projection_constant_impl(
                    column,
                    &equation,
                    &inactive_index,
                    &projection,
                    values_const,
                    bb,
                    &mut accumulated_word,
                    |p| constant_xor.add(p),
                    &mut st,
                );
                constant_xor.flush();
            } else {
                if let Some(data) = equation.data {
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), constant, bb);
                    }
                }
                let mut constant_xor = BlockXorBatch::new(bb);
                solve_column_offset = accumulate_single_word_projection_constant_impl(
                    column,
                    &equation,
                    &inactive_index,
                    &projection,
                    values_const,
                    bb,
                    &mut accumulated_word,
                    |p| constant_xor.add(p),
                    &mut st,
                );
                constant_xor.flush_into(constant);
            }
            if solve_column_offset == u32::MAX {
                terminal_error!();
            }
            rows.move_solve_column_to_end(solve_row as usize, solve_column_offset as usize);
            projection[column as usize] = accumulated_word;
        }
    }
    st.project_nanoseconds = project_start.elapsed().as_nanos() as u64;

    let residual_start = Instant::now();

    if r == 0 {
        // No residual variables: every unused binary row must reduce to zero.
        for row_i in 0..rows.next_row {
            if peel.used_rows[row_i] != 0 {
                continue;
            }
            let mut rhs = vec![0u8; bb];
            let equation = rows.view(row_i);
            if let Some(data) = equation.data {
                rhs.copy_from_slice(&data[..bb]);
            }
            let mut rhs_xor = BlockXorBatch::new(bb);
            for column in equation.iter() {
                rhs_xor.add(block_ptr_const(values_const, column as u64, bb));
            }
            rhs_xor.flush_into(rhs.as_mut_ptr());
            if !row_is_zero(rhs.as_ptr(), bb) {
                terminal_error!();
            }
        }
        if !verify_precode_solution_impl(system, config, packets, values_const, block_bytes) {
            terminal_error!();
        }
        intermediate_blocks_out.clear();
        intermediate_blocks_out.extend_from_slice(&values);
        st.residual_nanoseconds = residual_start.elapsed().as_nanos() as u64;
        publish_stats!();
        return WirehairResult::Success;
    }

    // Packed-vs-byte residual decision.
    let mut legacy_resume_min_bytes = 0usize;
    let mut add_legacy_resume_min = |count: usize, width: usize| {
        legacy_resume_min_bytes = legacy_resume_min_bytes.saturating_add(count.saturating_mul(width));
    };
    if resume_state.is_some() {
        let st_ref = resume_state.as_ref().unwrap();
        add_legacy_resume_min(st_ref.inactive_index.capacity(), 4);
        add_legacy_resume_min(peel.inactive_order.capacity(), 4);
        add_legacy_resume_min(projection.capacity(), 8);
        add_legacy_resume_min(values.capacity(), 1);
        add_legacy_resume_min(r as usize, r as usize);
        add_legacy_resume_min(r as usize, bb);
        add_legacy_resume_min(r as usize, 1);
        add_legacy_resume_min(r as usize, 1);
        add_legacy_resume_min(bb, 1);
    }
    let legacy_resume_cannot_fit = resume_state.is_some()
        && legacy_resume_min_bytes > resume_persistent_byte_limit;

    let packed_residual_min_block_bytes =
        if packed_residual_policy == PackedBinaryResidualPolicy::DecoderReceive {
            K_DECODER_PACKED_BINARY_RESIDUAL_MIN_BLOCK_BYTES
        } else {
            K_GENERIC_PACKED_BINARY_RESIDUAL_MIN_BLOCK_BYTES
        };
    let mut use_packed_binary_residual = resume_state.is_none()
        || block_bytes >= packed_residual_min_block_bytes
        || legacy_resume_cannot_fit;

    let r_usize = r as usize;
    if (!use_packed_binary_residual && (r as u64) * (r as u64) > usize::MAX as u64)
        || (use_packed_binary_residual
            && ((r as u64) + 1) * words as u64 > usize::MAX as u64 / 8)
    {
        publish_stats!();
        return WirehairResult::Oom;
    }
    let mut pivot_coeff = if use_packed_binary_residual {
        Vec::new()
    } else {
        vec![0u8; r_usize * r_usize]
    };
    let mut binary_pivot_coeff = if use_packed_binary_residual {
        vec![0u64; (r_usize + 1) * words]
    } else {
        Vec::new()
    };
    let residual_value_bytes = match checked_block_storage(r, block_bytes) {
        Some(v) => v,
        None => {
            publish_stats!();
            return WirehairResult::Oom;
        }
    };
    let mut pivot_rhs = vec![0u8; residual_value_bytes];
    let mut have_pivot = vec![0u8; r_usize];
    let mut coeff = if use_packed_binary_residual {
        Vec::new()
    } else {
        vec![0u8; r_usize]
    };
    let mut rhs = vec![0u8; bb];
    let mut rank = 0u32;
    let batched_rhs_min_block_bytes = K_NEVER_BATCH_RESIDUAL_RHS;

    // Project every unused binary row.
    for row_i in 0..rows.next_row {
        if peel.used_rows[row_i] != 0 {
            continue;
        }
        st.residual_rows += 1;
        rhs.fill(0);
        let equation = rows.view(row_i);
        if let Some(data) = equation.data {
            rhs.copy_from_slice(&data[..bb]);
        }
        let mut rhs_xor = BlockXorBatch::new(bb);
        if single_word_projection {
            let mut acc = 0u64;
            accumulate_single_word_residual_projection(
                &equation,
                &inactive_index,
                &projection,
                values_const,
                bb,
                &mut acc,
                &mut rhs_xor,
                &mut st,
            );
            accumulator[0] = acc;
        } else {
            accumulator.fill(0);
            let mut sources: Vec<u32> = Vec::new();
            for column in equation.iter() {
                let index = inactive_index[column as usize];
                if index != u32::MAX {
                    accumulator[(index >> 6) as usize] ^= 1u64 << (index & 63);
                } else {
                    sources.push(column);
                    rhs_xor.add(block_ptr_const(values_const, column as u64, bb));
                    st.block_xors += 1;
                }
            }
            if !sources.is_empty() && words != 0 {
                for w in 0..words {
                    let mut acc = accumulator[w];
                    for &source in &sources {
                        acc ^= projection[source as usize * words + w];
                    }
                    accumulator[w] = acc;
                }
            }
        }
        rhs_xor.flush_into(rhs.as_mut_ptr());

        let insertion = if use_packed_binary_residual {
            insert_packed_binary_residual_row(
                &mut accumulator,
                &mut rhs,
                r_usize,
                words,
                bb,
                &mut binary_pivot_coeff,
                &mut pivot_rhs,
                &mut have_pivot,
                &mut rank,
                &mut st,
            )
        } else {
            coeff.fill(0);
            for w in 0..words {
                let mut word = accumulator[w];
                while word != 0 {
                    let bit = nonzero_lowest_bit_index64(word);
                    let projected = (w << 6) + bit as usize;
                    if projected < r_usize {
                        coeff[projected] = 1;
                    }
                    word &= word - 1;
                }
            }
            insert_residual_row(
                &mut coeff,
                &mut rhs,
                r_usize,
                bb,
                &mut pivot_coeff,
                &mut pivot_rhs,
                &mut have_pivot,
                &mut rank,
                &mut st,
                true,
                batched_rhs_min_block_bytes,
            )
        };
        if matches!(insertion, ResidualInsertResult::Inconsistent) {
            terminal_error!();
        }
    }

    // Heavy projection + RHS.  The peel-schedule and cached-table variants
    // in C are performance-only; the projection-bit scan and residue bucket
    // below compute identical heavy coefficients and RHS values.
    st.binary_residual_rank = rank;
    let window = 256u32 - h;
    let heavy_words = ((h + 7) / 8) as usize;
    if heavy_words != 0 && (r as u64) * heavy_words as u64 > usize::MAX as u64 / 8 {
        publish_stats!();
        return WirehairResult::Oom;
    }
    let mut projected_heavy = vec![0u64; r_usize * heavy_words];

    // project_heavy_legacy: for each column, XOR its packed heavy coefficient
    // vector into projected_heavy at the inactive index or at every set bit
    // of its projection row.
    {
        let mut packed_heavy = vec![0u64; heavy_words];
        if h != 0 {
            for column in 0..l {
                packed_heavy.fill(0);
                for heavy in 0..h as usize {
                    packed_heavy[heavy >> 3] |=
                        (heavy_coefficient_for_params(&system.params, heavy as u32, column) as u64)
                            << ((heavy & 7) * 8);
                }
                let inactive = inactive_index[column as usize];
                if inactive != u32::MAX {
                    let destination = &mut projected_heavy[inactive as usize * heavy_words
                        ..(inactive as usize + 1) * heavy_words];
                    for w in 0..heavy_words {
                        destination[w] ^= packed_heavy[w];
                    }
                    continue;
                }
                for w in 0..words {
                    let mut word = projection[column as usize * words + w];
                    while word != 0 {
                        let bit = nonzero_lowest_bit_index64(word);
                        let projected = (w << 6) + bit as usize;
                        if projected < r_usize {
                            let destination = &mut projected_heavy[projected * heavy_words
                                ..(projected + 1) * heavy_words];
                            for hw in 0..heavy_words {
                                destination[hw] ^= packed_heavy[hw];
                            }
                        }
                        word &= word - 1;
                    }
                }
            }
        }
    }

    let h_usize = h as usize;
    let mut heavy_rhs = vec![0u8; h_usize * bb];
    let heavy_base = heavy_rhs.as_mut_ptr();
    let heavy_destinations: Vec<*mut u8> = (0..h_usize)
        .map(|heavy| block_ptr(heavy_base, heavy as u64, bb))
        .collect();
    let mut heavy_scales = vec![0u8; h_usize];

    if system.params.heavy_family == HeavyCoefficientFamily::PeriodicCauchy {
        let mut residue_bucket = vec![0u8; bb];
        let populated_residues = window.min(l);
        for residue in 0..populated_residues {
            residue_bucket.fill(0);
            let mut bucket_xor = BlockXorBatch::new(bb);
            let mut column = residue;
            while column < l {
                if inactive_index[column as usize] == u32::MAX {
                    bucket_xor.add(block_ptr_const(values_const, column as u64, bb));
                    st.block_xors += 1;
                }
                column += window;
            }
            bucket_xor.flush_into(residue_bucket.as_mut_ptr());
            for heavy in 0..h_usize {
                heavy_scales[heavy] = heavy_coefficient_for_params(
                    &system.params, heavy as u32, residue,
                );
            }
            // AddScaledBlocks over H destinations
            for heavy in 0..h_usize {
                let scale = heavy_scales[heavy];
                if scale == 0 {
                    continue;
                }
                unsafe {
                    if scale == 1 {
                        gf256::add_mem(
                            smut(heavy_destinations[heavy], bb),
                            sref(residue_bucket.as_ptr(), bb),
                        );
                        st.block_xors += 1;
                    } else {
                        gf256::muladd_mem(
                            smut(heavy_destinations[heavy], bb),
                            scale,
                            sref(residue_bucket.as_ptr(), bb),
                        );
                        st.block_mul_adds += 1;
                    }
                }
            }
        }
    } else {
        for column in 0..l {
            if inactive_index[column as usize] != u32::MAX {
                continue;
            }
            for heavy in 0..h_usize {
                heavy_scales[heavy] = heavy_coefficient_for_params(
                    &system.params, heavy as u32, column,
                );
            }
            let src = block_ptr_const(values_const, column as u64, bb);
            for heavy in 0..h_usize {
                let scale = heavy_scales[heavy];
                if scale == 0 {
                    continue;
                }
                unsafe {
                    if scale == 1 {
                        gf256::add_mem(smut(heavy_destinations[heavy], bb), sref(src, bb));
                        st.block_xors += 1;
                    } else {
                        gf256::muladd_mem(smut(heavy_destinations[heavy], bb), scale, sref(src, bb));
                        st.block_mul_adds += 1;
                    }
                }
            }
        }
    }

    // Binary quotient over GF(256).
    let binary_rank = rank;
    let use_binary_quotient = use_packed_binary_residual || block_bytes >= K_LEGACY_BYTE_QUOTIENT_MIN_BLOCK_BYTES;
    let mut free_columns: Vec<u32> = Vec::new();
    if use_binary_quotient {
        free_columns.reserve((r_usize - binary_rank as usize) as usize);
        for column in 0..r_usize {
            if have_pivot[column] == 0 {
                free_columns.push(column as u32);
            }
        }
    }
    let quotient_columns = free_columns.len();
    if use_binary_quotient && binary_rank as usize + quotient_columns != r_usize {
        terminal_error!();
    }

    let mut quotient_pivot_coeff = vec![0u8; quotient_columns * quotient_columns];
    let quotient_value_bytes = if quotient_columns != 0 {
        match checked_block_storage(quotient_columns as u32, block_bytes) {
            Some(v) => v,
            None => {
                publish_stats!();
                return WirehairResult::Oom;
            }
        }
    } else {
        0
    };
    let mut quotient_pivot_rhs = vec![0u8; quotient_value_bytes];
    let mut quotient_have_pivot = vec![0u8; quotient_columns];
    let mut quotient_coeff = vec![0u8; quotient_columns];
    let mut quotient_rhs = if use_binary_quotient { vec![0u8; bb] } else { Vec::new() };
    let mut quotient_rank = 0u32;

    if use_binary_quotient {
        for heavy in 0..h_usize {
            st.residual_rows += 1;
            rhs.copy_from_slice(&heavy_rhs[heavy * bb..(heavy + 1) * bb]);

            if use_packed_binary_residual {
                // Q = C_F + C_P B ; d' = d + C_P r  (B binary => XOR updates)
                for i in 0..quotient_columns {
                    let free_column = free_columns[i] as usize;
                    quotient_coeff[i] = (projected_heavy[free_column * heavy_words + (heavy >> 3)]
                        >> ((heavy & 7) * 8)) as u8;
                }
                for pivot in 0..r_usize {
                    if have_pivot[pivot] == 0 {
                        continue;
                    }
                    let scale = (projected_heavy[pivot * heavy_words + (heavy >> 3)]
                        >> ((heavy & 7) * 8)) as u8;
                    if scale == 0 {
                        continue;
                    }
                    for i in 0..quotient_columns {
                        let free_column = free_columns[i] as usize;
                        if binary_pivot_coeff[pivot * words + (free_column >> 6)]
                            & (1u64 << (free_column & 63))
                            != 0
                        {
                            quotient_coeff[i] ^= scale;
                        }
                    }
                    unsafe {
                        add_scaled_block(
                            rhs.as_mut_ptr(),
                            scale,
                            pivot_rhs.as_ptr().add(pivot * bb),
                            bb,
                            &mut st,
                        );
                    }
                }
            } else {
                coeff.fill(0);
                for index in 0..r_usize {
                    coeff[index] = (projected_heavy[index * heavy_words + (heavy >> 3)]
                        >> ((heavy & 7) * 8)) as u8;
                }
                let reduced = insert_residual_row(
                    &mut coeff,
                    &mut rhs,
                    r_usize,
                    bb,
                    &mut pivot_coeff,
                    &mut pivot_rhs,
                    &mut have_pivot,
                    &mut rank,
                    &mut st,
                    false,
                    batched_rhs_min_block_bytes,
                );
                if matches!(reduced, ResidualInsertResult::Inconsistent) {
                    terminal_error!();
                }
                for i in 0..quotient_columns {
                    quotient_coeff[i] = coeff[free_columns[i] as usize];
                }
            }
            quotient_rhs.copy_from_slice(&rhs[..bb]);
            let q_result = insert_residual_row(
                &mut quotient_coeff,
                &mut quotient_rhs,
                quotient_columns,
                bb,
                &mut quotient_pivot_coeff,
                &mut quotient_pivot_rhs,
                &mut quotient_have_pivot,
                &mut quotient_rank,
                &mut st,
                true,
                batched_rhs_min_block_bytes,
            );
            if matches!(q_result, ResidualInsertResult::Inconsistent) {
                terminal_error!();
            }
        }
        rank = binary_rank + quotient_rank;
    } else {
        for heavy in 0..h_usize {
            st.residual_rows += 1;
            coeff.fill(0);
            rhs.copy_from_slice(&heavy_rhs[heavy * bb..(heavy + 1) * bb]);
            for index in 0..r_usize {
                coeff[index] = (projected_heavy[index * heavy_words + (heavy >> 3)]
                    >> ((heavy & 7) * 8)) as u8;
            }
            let ins = insert_residual_row(
                &mut coeff,
                &mut rhs,
                r_usize,
                bb,
                &mut pivot_coeff,
                &mut pivot_rhs,
                &mut have_pivot,
                &mut rank,
                &mut st,
                true,
                batched_rhs_min_block_bytes,
            );
            if matches!(ins, ResidualInsertResult::Inconsistent) {
                terminal_error!();
            }
        }
    }
    st.residual_rank = rank;

    // Resume checkpoint publication on rank deficiency.
    let mut resume_state = resume_state;
    if rank < r_usize as u32 && legacy_resume_cannot_fit {
        resume_state = None;
    }
    if rank < r_usize as u32 && resume_state.is_some() && use_binary_quotient {
        let expected_rank = rank;
        if use_packed_binary_residual {
            // Materialize byte pivot form for the checkpoint.
            quotient_pivot_coeff = Vec::new();
            quotient_pivot_rhs = Vec::new();
            quotient_have_pivot = Vec::new();
            quotient_coeff = Vec::new();
            quotient_rhs = Vec::new();
            free_columns = Vec::new();

            let mut materialized_pivot_coeff = vec![0u8; r_usize * r_usize];
            let mut materialized_coeff = vec![0u8; r_usize];
            if h == 0 && st.residual_rows != 0 {
                for word in 0..words {
                    let mut bits = accumulator[word];
                    while bits != 0 {
                        let bit = nonzero_lowest_bit_index64(bits);
                        let column = (word << 6) + bit as usize;
                        if column < r_usize {
                            materialized_coeff[column] = 1;
                        }
                        bits &= bits - 1;
                    }
                }
            }
            for pivot in 0..r_usize {
                if have_pivot[pivot] == 0 {
                    continue;
                }
                let relation = &binary_pivot_coeff[pivot * words..(pivot + 1) * words];
                let expanded = &mut materialized_pivot_coeff[pivot * r_usize..(pivot + 1) * r_usize];
                for word in 0..words {
                    let mut bits = relation[word];
                    while bits != 0 {
                        let bit = nonzero_lowest_bit_index64(bits);
                        let column = (word << 6) + bit as usize;
                        if column < r_usize {
                            expanded[column] = 1;
                        }
                        bits &= bits - 1;
                    }
                }
            }
            pivot_coeff = materialized_pivot_coeff;
            coeff = materialized_coeff;
            binary_pivot_coeff = Vec::new();
        }
        rank = binary_rank;
        for heavy in 0..h_usize {
            coeff.fill(0);
            rhs.copy_from_slice(&heavy_rhs[heavy * bb..(heavy + 1) * bb]);
            for index in 0..r_usize {
                coeff[index] = (projected_heavy[index * heavy_words + (heavy >> 3)]
                    >> ((heavy & 7) * 8)) as u8;
            }
            let ins = insert_residual_row(
                &mut coeff,
                &mut rhs,
                r_usize,
                bb,
                &mut pivot_coeff,
                &mut pivot_rhs,
                &mut have_pivot,
                &mut rank,
                &mut st,
                true,
                batched_rhs_min_block_bytes,
            );
            if matches!(ins, ResidualInsertResult::Inconsistent) {
                terminal_error!();
            }
        }
        st.residual_rank = rank;
        if rank != expected_rank {
            terminal_error!();
        }
    }

    st.residual_nanoseconds = residual_start.elapsed().as_nanos() as u64;
    if (rank as usize) < r_usize {
        if let Some(state) = resume_state.as_deref_mut() {
            let fingerprint = fingerprint_precode_system(system);
            let mut checkpoint = PrecodeSolveResumeState {
                source_count: k,
                precode_count: p,
                column_count: l,
                block_bytes,
                inactive_count: r,
                projection_words: words as u32,
                rank,
                system_params: system.params,
                system_fingerprint0: fingerprint.0,
                system_fingerprint1: fingerprint.1,
                config: *config,
                packet_equation: PacketRowEquationIdentity::default(),
                runtime: *runtime,
                stats: st,
                inactive_index: std::mem::take(&mut inactive_index),
                inactive_columns: std::mem::take(&mut peel.inactive_order),
                projection: std::mem::take(&mut projection),
                values: std::mem::take(&mut values),
                pivot_coefficients: std::mem::take(&mut pivot_coeff),
                pivot_rhs: std::mem::take(&mut pivot_rhs),
                have_pivot: std::mem::take(&mut have_pivot),
                coefficient_scratch: std::mem::take(&mut coeff),
                rhs_scratch: std::mem::take(&mut rhs),
                active: true,
            };
            if checkpoint.persistent_bytes() <= resume_persistent_byte_limit {
                std::mem::swap(state, &mut checkpoint);
            }
        }
        publish_stats!();
        return WirehairResult::NeedMore;
    }

    // Full rank: reconstruct inactive values then back-substitute.
    if !use_binary_quotient {
        for i in 0..r_usize {
            if have_pivot[i] == 0 {
                publish_stats!();
                return WirehairResult::NeedMore;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pivot_rhs.as_ptr().add(i * bb),
                    block_ptr(values_ptr, peel.inactive_order[i] as u64, bb),
                    bb,
                );
            }
        }
    } else {
        for i in 0..quotient_columns {
            if quotient_have_pivot[i] == 0 {
                publish_stats!();
                return WirehairResult::NeedMore;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    quotient_pivot_rhs.as_ptr().add(i * bb),
                    block_ptr(
                        values_ptr,
                        peel.inactive_order[free_columns[i] as usize] as u64,
                        bb,
                    ),
                    bb,
                );
            }
        }
        for pivot in 0..r_usize {
            if have_pivot[pivot] == 0 {
                continue;
            }
            let value = block_ptr(values_ptr, peel.inactive_order[pivot] as u64, bb);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pivot_rhs.as_ptr().add(pivot * bb),
                    value,
                    bb,
                );
            }
            if use_packed_binary_residual {
                for i in 0..quotient_columns {
                    let free_column = free_columns[i] as usize;
                    if binary_pivot_coeff[pivot * words + (free_column >> 6)]
                        & (1u64 << (free_column & 63))
                        == 0
                    {
                        continue;
                    }
                    unsafe {
                        add_scaled_block(
                            value,
                            1,
                            block_ptr_const(
                                values_const,
                                peel.inactive_order[free_column] as u64,
                                bb,
                            ),
                            bb,
                            &mut st,
                        );
                    }
                }
            } else {
                for i in 0..quotient_columns {
                    let scale = pivot_coeff[pivot * r_usize + free_columns[i] as usize];
                    unsafe {
                        add_scaled_block(
                            value,
                            scale,
                            block_ptr_const(
                                values_const,
                                peel.inactive_order[free_columns[i] as usize] as u64,
                                bb,
                            ),
                            bb,
                            &mut st,
                        );
                    }
                }
            }
        }
    }

    // Forward chronological substitution over peeled columns.
    for &column in &peel.peel_order {
        let value = block_ptr(values_ptr, column as u64, bb);
        let equation = rows.solve_dependencies(peel.solve_row[column as usize] as usize);
        let sparse_xors = equation.size() as u32;

        let mut projected_xors = 0u32;
        if block_bytes >= K_PROJECTED_BACKSUB_MIN_BLOCK_BYTES
            && words != 0
            && sparse_xors != 0
        {
            let relation = &projection[column as usize * words..(column as usize + 1) * words];
            'outer: for word_i in 0..words {
                let mut word = relation[word_i];
                while word != 0 {
                    projected_xors += 1;
                    if projected_xors >= sparse_xors {
                        break 'outer;
                    }
                    word &= word - 1;
                }
            }
            if projected_xors < sparse_xors {
                let mut value_xor = BlockXorBatch::new(bb);
                for word_i in 0..words {
                    let mut word = relation[word_i];
                    while word != 0 {
                        let bit = nonzero_lowest_bit_index64(word);
                        let index = (word_i << 6) + bit as usize;
                        if index < r_usize {
                            value_xor.add(block_ptr_const(
                                values_const,
                                peel.inactive_order[index] as u64,
                                bb,
                            ));
                            st.block_xors += 1;
                        }
                        word &= word - 1;
                    }
                }
                value_xor.flush_into(value);
                continue;
            }
        }
        let initialization_sources = equation.size() + if equation.data.is_some() { 1 } else { 0 };
        if enable_fused_block_initialization && initialization_sources <= 16 {
            let mut value_xor = BlockXorInit::new(
                value,
                bb,
                equation.data.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                false,
            );
            for other in equation.iter() {
                value_xor.add(block_ptr_const(values_const, other as u64, bb));
                st.block_xors += 1;
            }
            value_xor.flush();
        } else {
            if let Some(data) = equation.data {
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), value, bb);
                }
            } else {
                unsafe {
                    smut(value, bb).fill(0);
                }
            }
            let mut value_xor = BlockXorBatch::new(bb);
            for other in equation.iter() {
                value_xor.add(block_ptr_const(values_const, other as u64, bb));
                st.block_xors += 1;
            }
            value_xor.flush_into(value);
        }
    }
    st.back_sub_nanoseconds = project_start.elapsed().as_nanos() as u64;

    intermediate_blocks_out.clear();
    intermediate_blocks_out.extend_from_slice(&values);
    publish_stats!();
    WirehairResult::Success
}

//------------------------------------------------------------------------------
// Public entry points

pub fn solve_precode_system(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    packets: &[SolvePacket],
    block_bytes: u32,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    resume_state: Option<&mut PrecodeSolveResumeState>,
) -> WirehairResult {
    let p_wide = system.params.staircase as u64
        + system.params.dense_rows as u64
        + system.params.heavy_rows as u64;
    let mut runtime = PacketRowRuntime::default();
    if p_wide > u32::MAX as u64
        || {
            runtime = PacketRowRuntime::initialize(
                system.params.block_count,
                p_wide as u32,
                config.mix_count,
            );
            runtime.source_prime() == 0
        }
    {
        return WirehairResult::InvalidInput;
    }
    solve_precode_system_with_runtime(
        system,
        config,
        &runtime,
        packets,
        block_bytes,
        intermediate_blocks_out,
        stats,
        resume_state,
    )
}

pub fn solve_precode_system_with_runtime(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    packets: &[SolvePacket],
    block_bytes: u32,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    resume_state: Option<&mut PrecodeSolveResumeState>,
) -> WirehairResult {
    solve_precode_system_impl(
        system,
        config,
        runtime,
        packets,
        block_bytes,
        intermediate_blocks_out,
        stats,
        resume_state,
        usize::MAX,
        PackedBinaryResidualPolicy::GenericCheckpoint,
        true,
    )
}

pub fn solve_precode_system_for_validated_system_with_runtime(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    packets: &[SolvePacket],
    block_bytes: u32,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    resume_state: Option<&mut PrecodeSolveResumeState>,
    resume_persistent_byte_limit: usize,
    packed_residual_policy: PackedBinaryResidualPolicy,
) -> WirehairResult {
    solve_precode_system_impl(
        system,
        config,
        runtime,
        packets,
        block_bytes,
        intermediate_blocks_out,
        stats,
        resume_state,
        resume_persistent_byte_limit,
        packed_residual_policy,
        false,
    )
}

fn resume_precode_system_impl(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    block_id: u32,
    block_data: &[u8],
    block_bytes: u32,
    state: &mut PrecodeSolveResumeState,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    allow_insert: bool,
    verify_system_fingerprint: bool,
) -> WirehairResult {
    let k = system.params.block_count;
    let p_wide = system.params.staircase as u64
        + system.params.dense_rows as u64
        + system.params.heavy_rows as u64;
    if block_data.is_empty()
        || !state.active
        || p_wide > u32::MAX as u64
        || state.source_count != k
        || state.precode_count != p_wide as u32
        || state.column_count != k + p_wide as u32
        || state.block_bytes != block_bytes
        || block_bytes == 0
        || !same_precode_params(&state.system_params, &system.params)
        || state.config.peel_seed != config.peel_seed
        || state.config.mix_count != config.mix_count
        || state.packet_equation != PacketRowEquationIdentity::default()
        || !state.runtime.is_valid_for(k, p_wide as u32, config.mix_count)
        || state.inactive_count == 0
        || state.rank >= state.inactive_count
        || state.projection_words != packed_word_count(state.inactive_count) as u32
        || state.inactive_index.len() != state.column_count as usize
        || state.inactive_columns.len() != state.inactive_count as usize
        || state.projection.len() != state.column_count as usize * state.projection_words as usize
        || state.values.len() != state.column_count as usize * block_bytes as usize
        || state.pivot_coefficients.len()
            != state.inactive_count as usize * state.inactive_count as usize
        || state.pivot_rhs.len() != state.inactive_count as usize * block_bytes as usize
        || state.have_pivot.len() != state.inactive_count as usize
        || state.coefficient_scratch.len() != state.inactive_count as usize
        || state.rhs_scratch.len() != block_bytes as usize
    {
        return WirehairResult::InvalidInput;
    }

    if verify_system_fingerprint {
        let fingerprint = fingerprint_precode_system(system);
        if state.system_fingerprint0 != fingerprint.0 || state.system_fingerprint1 != fingerprint.1 {
            return WirehairResult::InvalidInput;
        }
    }
    let columns = generate_packet_matrix_row_with_runtime(
        k,
        p_wide as u32,
        block_id,
        config,
        &state.runtime,
    );
    if columns.is_empty() {
        return WirehairResult::InvalidInput;
    }

    let bb = block_bytes as usize;
    let r = state.inactive_count as usize;
    let words = state.projection_words as usize;
    let column_count = state.column_count as usize;

    // Duplicate check is non-mutating: use local scratch.
    let mut checked_coeff;
    let mut checked_rhs;
    let (coeff_ptr, rhs_ptr);
    if allow_insert {
        checked_coeff = Vec::new();
        checked_rhs = Vec::new();
        coeff_ptr = state.coefficient_scratch.as_mut_ptr();
        rhs_ptr = state.rhs_scratch.as_mut_ptr();
    } else {
        checked_coeff = vec![0u8; r];
        checked_rhs = vec![0u8; bb];
        coeff_ptr = checked_coeff.as_mut_ptr();
        rhs_ptr = checked_rhs.as_mut_ptr();
    }

    unsafe {
        // Consume the caller's packet before touching reusable scratch.
        std::ptr::copy_nonoverlapping(block_data.as_ptr(), rhs_ptr, bb);
        std::ptr::write_bytes(coeff_ptr, 0, r);
    }

    let values_ptr = state.values.as_ptr();
    let projection_ptr = state.projection.as_ptr();
    for &column in &columns {
        if column as usize >= column_count {
            return WirehairResult::InvalidInput;
        }
        let inactive = state.inactive_index[column as usize];
        unsafe {
            if inactive != u32::MAX {
                *coeff_ptr.add(inactive as usize) ^= 1;
            } else {
                let bits = projection_ptr.add(column as usize * words);
                for word_i in 0..words {
                    let mut word = *bits.add(word_i);
                    while word != 0 {
                        let bit = nonzero_lowest_bit_index64(word);
                        let index = (word_i << 6) + bit as usize;
                        if index < r {
                            *coeff_ptr.add(index) ^= 1;
                        }
                        word &= word - 1;
                    }
                }
            }
            gf256::add_mem(
                smut(rhs_ptr, bb),
                sref(block_ptr_const(values_ptr, column as u64, bb), bb),
            );
        }
    }

    // Split borrows for insertion: operate through raw pointers to avoid
    // fighting the borrow checker across state fields.
    let pivot_coeff_ptr = state.pivot_coefficients.as_mut_ptr();
    let pivot_rhs_ptr = state.pivot_rhs.as_mut_ptr();
    let have_pivot_ptr = state.have_pivot.as_mut_ptr();
    let mut checked_rank = state.rank;

    // C uses a local stats copy for the non-mutating duplicate check.
    let mut local_stats_holder;
    let stats_ref: &mut PrecodeSolveStats = if allow_insert {
        &mut state.stats
    } else {
        local_stats_holder = state.stats;
        &mut local_stats_holder
    };

    let insertion = unsafe {
        insert_residual_row_raw(
            coeff_ptr,
            rhs_ptr,
            r,
            bb,
            pivot_coeff_ptr,
            pivot_rhs_ptr,
            have_pivot_ptr,
            &mut checked_rank,
            stats_ref,
            allow_insert,
            K_NEVER_BATCH_RESIDUAL_RHS,
        )
    };

    if !allow_insert {
        return if matches!(insertion, ResidualInsertResult::Dependent) {
            WirehairResult::NeedMore
        } else {
            WirehairResult::Error
        };
    }
    state.rank = checked_rank;
    state.stats.packet_rows += 1;
    state.stats.binary_row_references += columns.len() as u64;
    state.stats.residual_rows += 1;

    if matches!(insertion, ResidualInsertResult::Inconsistent)
        || matches!(insertion, ResidualInsertResult::Independent)
    {
        if let Some(s) = stats {
            *s = state.stats;
        }
        return WirehairResult::Error;
    }
    if state.rank < state.inactive_count {
        if let Some(s) = stats {
            *s = state.stats;
        }
        return WirehairResult::NeedMore;
    }

    // Full rank: reconstruct.
    for i in 0..state.inactive_count as usize {
        if state.have_pivot[i] == 0 {
            return WirehairResult::Error;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                state.pivot_rhs.as_ptr().add(i * bb),
                block_ptr(state.values.as_mut_ptr(), state.inactive_columns[i] as u64, bb),
                bb,
            );
        }
    }
    let values_mut = state.values.as_mut_ptr();
    let values_const = state.values.as_ptr();
    for column in 0..column_count {
        if state.inactive_index[column] != u32::MAX {
            continue;
        }
        let value = block_ptr(values_mut, column as u64, bb);
        let bits = unsafe { state.projection.as_ptr().add(column * words) };
        unsafe {
            for word_i in 0..words {
                let mut word = *bits.add(word_i);
                while word != 0 {
                    let bit = nonzero_lowest_bit_index64(word);
                    let index = (word_i << 6) + bit as usize;
                    if index < r {
                        gf256::add_mem(
                            smut(value, bb),
                            sref(
                                block_ptr_const(
                                    values_const,
                                    state.inactive_columns[index] as u64,
                                    bb,
                                ),
                                bb,
                            ),
                        );
                        state.stats.block_xors += 1;
                    }
                    word &= word - 1;
                }
            }
        }
    }
    let completed_stats = state.stats;
    intermediate_blocks_out.clear();
    intermediate_blocks_out.extend_from_slice(&state.values);
    state.clear();
    if let Some(s) = stats {
        *s = completed_stats;
    }
    WirehairResult::Success
}

/// Raw-pointer variant of insert_residual_row for resume (avoids reborrowing
/// state fields).  Semantics identical to insert_residual_row.
unsafe fn insert_residual_row_raw(
    coeff: *mut u8,
    rhs: *mut u8,
    r: usize,
    block_bytes: usize,
    pivot_coeff: *mut u8,
    pivot_rhs: *mut u8,
    have_pivot: *mut u8,
    rank: &mut u32,
    stats: &mut PrecodeSolveStats,
    allow_insert: bool,
    batched_rhs_min_block_bytes: u32,
) -> ResidualInsertResult {
    let coeff = std::slice::from_raw_parts_mut(coeff, r);
    let rhs = std::slice::from_raw_parts_mut(rhs, block_bytes);
    let pivot_coeff = std::slice::from_raw_parts_mut(pivot_coeff, r * r);
    let pivot_rhs = std::slice::from_raw_parts_mut(pivot_rhs, r * block_bytes);
    let have_pivot = std::slice::from_raw_parts_mut(have_pivot, r);
    insert_residual_row(
        coeff,
        rhs,
        r,
        block_bytes,
        pivot_coeff,
        pivot_rhs,
        have_pivot,
        rank,
        stats,
        allow_insert,
        batched_rhs_min_block_bytes,
    )
}

pub fn resume_precode_system(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    block_id: u32,
    block_data: &[u8],
    block_bytes: u32,
    state: &mut PrecodeSolveResumeState,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    allow_insert: bool,
) -> WirehairResult {
    resume_precode_system_impl(
        system,
        config,
        block_id,
        block_data,
        block_bytes,
        state,
        intermediate_blocks_out,
        stats,
        allow_insert,
        true,
    )
}

pub fn resume_precode_system_for_validated_system(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    block_id: u32,
    block_data: &[u8],
    block_bytes: u32,
    state: &mut PrecodeSolveResumeState,
    intermediate_blocks_out: &mut Vec<u8>,
    stats: Option<&mut PrecodeSolveStats>,
    allow_insert: bool,
) -> WirehairResult {
    resume_precode_system_impl(
        system,
        config,
        block_id,
        block_data,
        block_bytes,
        state,
        intermediate_blocks_out,
        stats,
        allow_insert,
        false,
    )
}

pub fn select_systematic_packet_config(
    system: &PrecodeSystem,
    base_config: &PacketRowConfig,
    selected_config: &mut PacketRowConfig,
    attempt_out: Option<&mut u32>,
) -> WirehairResult {
    let k = system.params.block_count;
    let p_wide = system.params.staircase as u64
        + system.params.dense_rows as u64
        + system.params.heavy_rows as u64;
    if p_wide > u32::MAX as u64
        || !is_packet_row_domain_valid(k, p_wide as u32, base_config.mix_count)
        || !has_valid_shape(system)
    {
        return WirehairResult::InvalidInput;
    }
    if !validate_precode_system_pub(system) {
        return WirehairResult::InvalidInput;
    }
    let zero = [0u8; 1];
    let packets: Vec<SolvePacket> = (0..k)
        .map(|block_id| SolvePacket { block_id, data: &zero[..] })
        .collect();
    for attempt in 0..K_MAX_PACKET_SEED_ATTEMPTS {
        let candidate = packet_config_for_attempt(base_config, attempt);
        let mut intermediate = Vec::new();
        let result = solve_precode_system(system, &candidate, &packets, 1, &mut intermediate, None, None);
        if result == WirehairResult::Success {
            *selected_config = candidate;
            if let Some(a) = attempt_out {
                *a = attempt;
            }
            return WirehairResult::Success;
        }
        if result != WirehairResult::NeedMore {
            return result;
        }
    }
    WirehairResult::BadPeelSeed
}

pub fn select_systematic_configuration(
    base_params: &PrecodeParams,
    base_config: &PacketRowConfig,
    selected_system: &mut PrecodeSystem,
    selected_config: &mut PacketRowConfig,
    attempt_out: Option<&mut u32>,
) -> WirehairResult {
    let k = base_params.block_count;
    let p_wide = base_params.staircase as u64
        + base_params.dense_rows as u64
        + base_params.heavy_rows as u64;
    if p_wide > u32::MAX as u64
        || !is_packet_row_domain_valid(k, p_wide as u32, base_config.mix_count)
    {
        return WirehairResult::InvalidInput;
    }
    let zero = [0u8; 1];
    let packets: Vec<SolvePacket> = (0..k)
        .map(|block_id| SolvePacket { block_id, data: &zero[..] })
        .collect();
    for attempt in 0..K_MAX_PACKET_SEED_ATTEMPTS {
        let mut system = PrecodeSystem::default();
        if !super::precode::build_precode_system(
            &precode_params_for_attempt(base_params, attempt),
            &mut system,
        ) {
            return WirehairResult::InvalidInput;
        }
        let config = packet_config_for_attempt(base_config, attempt);
        let mut intermediate = Vec::new();
        let result = solve_precode_system(&system, &config, &packets, 1, &mut intermediate, None, None);
        if result == WirehairResult::Success {
            *selected_system = system;
            *selected_config = config;
            if let Some(a) = attempt_out {
                *a = attempt;
            }
            return WirehairResult::Success;
        }
        if result != WirehairResult::NeedMore {
            return result;
        }
    }
    WirehairResult::BadPeelSeed
}

pub fn classify_exact_systematic_construction_failure(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    runtime: &PacketRowRuntime,
    solve_result: WirehairResult,
) -> WirehairResult {
    if solve_result == WirehairResult::NeedMore {
        return WirehairResult::BadPeelSeed;
    }
    if solve_result != WirehairResult::Error {
        return solve_result;
    }
    let k = system.params.block_count;
    let zero = [0u8; 1];
    let packets: Vec<SolvePacket> = (0..k)
        .map(|block_id| SolvePacket { block_id, data: &zero[..] })
        .collect();
    let mut intermediate = Vec::new();
    let probe = solve_precode_system_for_validated_system_with_runtime(
        system,
        config,
        runtime,
        &packets,
        1,
        &mut intermediate,
        None,
        None,
        usize::MAX,
        PackedBinaryResidualPolicy::GenericCheckpoint,
    );
    if probe == WirehairResult::NeedMore {
        return WirehairResult::BadPeelSeed;
    }
    if probe == WirehairResult::Success {
        WirehairResult::Error
    } else {
        probe
    }
}

fn verify_precode_solution_impl(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    packets: &[SolvePacket],
    intermediate_blocks: *const u8,
    block_bytes: u32,
) -> bool {
    if intermediate_blocks.is_null() || block_bytes == 0 || block_bytes > 0x7fff_ffff {
        return false;
    }
    let k = system.params.block_count;
    let s = system.params.staircase;
    let d2 = system.params.dense_rows;
    let h = system.params.heavy_rows;
    let p_wide = s as u64 + d2 as u64 + h as u64;
    if p_wide > u32::MAX as u64
        || !is_packet_row_domain_valid(k, p_wide as u32, config.mix_count)
        || !has_valid_shape(system)
    {
        return false;
    }
    let p = p_wide as u32;
    let l = k + p;
    if (l as u64) * block_bytes as u64 > usize::MAX as u64 {
        return false;
    }
    for packet in packets {
        if packet.data.is_empty() {
            return false;
        }
    }
    if !validate_precode_system_pub(system) {
        return false;
    }
    let bb = block_bytes as usize;
    let mut value = vec![0u8; bb];

    let mut verify_binary = |columns: &[u32], expected: Option<&[u8]>| -> bool {
        value.fill(0);
        unsafe {
            for &column in columns {
                gf256::add_mem(
                    value.as_mut_slice(),
                    sref(
                        block_ptr_const(intermediate_blocks, column as u64, bb),
                        bb,
                    ),
                );
            }
        }
        match expected {
            Some(e) => value[..bb] == e[..bb],
            None => row_is_zero(value.as_ptr(), bb),
        }
    };

    for row in &system.staircase_rows {
        if !verify_binary(row, None) {
            return false;
        }
    }
    for row in &system.dense_basis_row_columns {
        if !verify_binary(row, None) {
            return false;
        }
    }
    for packet in packets {
        let row = generate_packet_matrix_row(k, p, packet.block_id, config);
        if row.is_empty() || !verify_binary(&row, Some(packet.data)) {
            return false;
        }
    }
    for heavy in 0..h {
        value.fill(0);
        unsafe {
            for column in 0..l {
                let scale = heavy_coefficient_for_params(&system.params, heavy, column);
                let src = block_ptr_const(intermediate_blocks, column as u64, bb);
                if scale == 1 {
                    gf256::add_mem(value.as_mut_slice(), sref(src, bb));
                } else {
                    gf256::muladd_mem(value.as_mut_slice(), scale, sref(src, bb));
                }
            }
        }
        if !row_is_zero(value.as_ptr(), bb) {
            return false;
        }
    }
    true
}

pub fn verify_precode_solution(
    system: &PrecodeSystem,
    config: &PacketRowConfig,
    packets: &[SolvePacket],
    intermediate_blocks: &[u8],
    block_bytes: u32,
) -> bool {
    verify_precode_solution_impl(
        system,
        config,
        packets,
        intermediate_blocks.as_ptr(),
        block_bytes,
    )
}

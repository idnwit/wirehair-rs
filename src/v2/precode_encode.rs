//! Encoder value phase for the certified V2 precode.
//!
//! Port of codec/WirehairV2PrecodeEncode.cpp (production paths only; test
//! hooks and allocation-failure injection omitted).

use crate::codec::{WirehairResult, sref, smut};
use crate::gf256;
use crate::tools::{self, K_MAX_DENSE_COUNT, K_TINY_TABLE_COUNT};

use super::peel::generate_recovery_matrix_row;
use super::policy::PeelingCodec;
use super::plan::matrix_seed_from_profile;
use super::precode::{
    DenseAnchorLayout, PrecodeParams, PrecodeSystem, build_precode_system,
    has_valid_precode_system_shape, heavy_coefficient, validate_precode_system,
};
use super::seeds::SeedProfile;
use super::solve::{
    K_CERTIFIED_PACKET_MIX_COUNT, K_MAX_PACKET_SEED_ATTEMPTS, PacketRowConfig,
    PacketRowRuntime, PrecodeSolveStats, SolvePacket,
    classify_exact_systematic_construction_failure,
    evaluate_packet_block_for_validated_system_with_runtime,
    is_packet_row_domain_valid_pub, packet_config_for_attempt,
    packet_peel_seed_from_profile, precode_params_for_attempt,
    select_systematic_configuration,
    solve_precode_system_for_validated_system_with_runtime,
};

pub const K_DEFAULT_RECOVERY_MIX_COUNT: u32 = K_CERTIFIED_PACKET_MIX_COUNT;
pub const K_TWO07_MIX2_GRAPH_SEED_BLOCK_BYTES: u32 = 2;
pub const K_MESSAGE_PRECODE_SEED_SALT: u64 = 0x7632_6370_7265_636f;
pub const K_MESSAGE_RECOVERY_ROW_SEED_SALT: u64 = 0x7632_7265_636f_7665;
const K_DENSE_IDENTITY_CORNER_SALT: u64 = 0x4f6e_ecb2_8d4a_9137;
const K_HEAVY_BUCKET_STORAGE_LIMIT: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, Default)]
pub struct PrecodeEncodeStats {
    pub staircase_block_ops: u64,
    pub dense_known_block_ops: u64,
    pub dense_solve_block_ops: u64,
    pub heavy_bucket_xors: u64,
    pub heavy_mul_adds: u64,
    pub heavy_solve_block_ops: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseAnchorLayoutOpt {
    Disabled,
    Two07,
    Four0369,
}

/// Block accumulator: first term is a copy, later terms XOR, an empty sum
/// zero-fills.  Copies count as ops, zero-fill does not.
struct BlockAccumulator<'a> {
    dst: *mut u8,
    bytes: usize,
    ops: &'a mut u64,
    any: bool,
}

impl<'a> BlockAccumulator<'a> {
    fn new(dst: *mut u8, bytes: usize, ops: &'a mut u64) -> Self {
        Self { dst, bytes, ops, any: false }
    }

    fn add(&mut self, src: *const u8) {
        unsafe {
            if self.any {
                gf256::add_mem(smut(self.dst, self.bytes), sref(src, self.bytes));
            } else {
                std::ptr::copy_nonoverlapping(src, self.dst, self.bytes);
                self.any = true;
            }
        }
        *self.ops += 1;
    }

    fn finish(&mut self) {
        if !self.any {
            unsafe { std::ptr::write_bytes(self.dst, 0, self.bytes) };
        }
    }
}

fn message_block_count(message_bytes: u64, block_bytes: u32) -> Option<u32> {
    if message_bytes == 0 || block_bytes == 0 || block_bytes > 0x7fff_ffff {
        return None;
    }
    let count = message_bytes / block_bytes as u64
        + u64::from(message_bytes % block_bytes as u64 != 0);
    if !(tools::CAT_WIREHAIR_MIN_N as u64..=tools::CAT_WIREHAIR_MAX_N as u64).contains(&count) {
        return None;
    }
    Some(count as u32)
}

fn source_block_bytes(
    message_bytes: u64,
    block_bytes: u32,
    block_count: u32,
    block_id: u32,
) -> u32 {
    if block_id + 1 < block_count {
        return block_bytes;
    }
    let offset = block_id as u64 * block_bytes as u64;
    let remaining = message_bytes - offset;
    if remaining < block_bytes as u64 { remaining as u32 } else { block_bytes }
}

/// GF(2) rank of up to 64-wide bit-mask rows (destructive)
fn mask_rank(masks: &mut [u64], width: u32) -> u32 {
    let mut rank = 0usize;
    for col in 0..width {
        let bit = 1u64 << col;
        let mut pivot = rank;
        while pivot < masks.len() && masks[pivot] & bit == 0 {
            pivot += 1;
        }
        if pivot >= masks.len() {
            continue;
        }
        masks.swap(rank, pivot);
        for r in 0..masks.len() {
            if r != rank && masks[r] & bit != 0 {
                masks[r] ^= masks[rank];
            }
        }
        rank += 1;
    }
    rank as u32
}

/// Dense-column bit mask of one dense row (bits over [K + S, K + S + D2))
fn dense_column_mask(
    row_columns: &[u32],
    dense_base: u32,
    dense_rows: u32,
    mask_out: &mut u64,
) -> bool {
    let mut mask = 0u64;
    for &col in row_columns {
        if col < dense_base {
            continue;
        }
        if col - dense_base >= dense_rows {
            return false;
        }
        mask ^= 1u64 << (col - dense_base);
    }
    *mask_out = mask;
    true
}

pub fn dense_corner_invertible(system: &PrecodeSystem) -> bool {
    let d2 = system.params.dense_rows;
    if !has_valid_precode_system_shape(system) {
        return false;
    }
    if !validate_precode_system(system) {
        return false;
    }
    if d2 == 0 {
        return true;
    }
    let dense_base = system.params.block_count + system.params.staircase;
    let mut masks = vec![0u64; d2 as usize];
    for r in 0..d2 as usize {
        if !dense_column_mask(
            &system.dense_basis_row_columns[r],
            dense_base,
            d2,
            &mut masks[r],
        ) {
            return false;
        }
    }
    mask_rank(&mut masks, d2) == d2
}

#[allow(clippy::too_many_arguments)]
fn compute_precode_values_impl(
    system: &PrecodeSystem,
    source_blocks: *const u8,
    block_bytes: usize,
    parity_blocks: *mut u8,
    stats: Option<&mut PrecodeEncodeStats>,
) -> bool {
    let mut local_stats = PrecodeEncodeStats::default();
    let st = stats.unwrap_or(&mut local_stats);
    *st = PrecodeEncodeStats::default();

    if source_blocks.is_null() || parity_blocks.is_null()
        || block_bytes == 0
        || block_bytes > 0x7fff_ffff
        || system.params.heavy_family != super::precode::HeavyCoefficientFamily::PeriodicCauchy
        || !has_valid_precode_system_shape(system)
    {
        return false;
    }

    let k = system.params.block_count;
    let s = system.params.staircase;
    let d2 = system.params.dense_rows;
    let h = system.params.heavy_rows;
    let dense_base = k + s;
    let heavy_base = dense_base + d2;

    if !validate_precode_system(system) {
        return false;
    }

    let bb = block_bytes;
    let column_value = |c: u32| -> *const u8 {
        unsafe {
            if c < k {
                source_blocks.add(c as usize * bb)
            } else {
                parity_blocks.add((c - k) as usize * bb)
            }
        }
    };

    // --- Staircase forward pass ---
    for j in 0..s {
        let own = k + j;
        let mut ops = st.staircase_block_ops;
        let mut acc = BlockAccumulator::new(
            unsafe { parity_blocks.add(j as usize * bb) },
            bb,
            &mut ops,
        );
        for &col in &system.staircase_rows[j as usize] {
            if col == own {
                continue;
            }
            if col > own || (col >= k && col + 1 != own) {
                return false;
            }
            acc.add(column_value(col));
        }
        acc.finish();
        st.staircase_block_ops = ops;
    }

    // --- Shuffle-2 dense rows ---
    if d2 > 0 {
        let mut rhs = vec![0u8; d2 as usize * bb];
        let mut masks = vec![0u64; d2 as usize];

        for r in 0..d2 as usize {
            let row = &system.dense_basis_row_columns[r];
            let mut mask = 0u64;
            let mut ops = st.dense_known_block_ops;
            {
                let (before, rest) = rhs.split_at_mut(r * bb);
                let _ = before;
                let dst = rest.as_mut_ptr();
                let mut acc = BlockAccumulator::new(dst, bb, &mut ops);
                for &col in row {
                    if col >= dense_base + d2 {
                        return false;
                    }
                    if col >= dense_base {
                        mask ^= 1u64 << (col - dense_base);
                    } else {
                        acc.add(column_value(col));
                    }
                }
                acc.finish();
            }
            masks[r] = mask;
            st.dense_known_block_ops = ops;
        }

        // GF(2) Gauss-Jordan over the D2 x D2 corner with block RHS.
        let mut pivot_row = vec![0u32; d2 as usize];
        let mut used = vec![0u8; d2 as usize];
        for j in 0..d2 as usize {
            let bit = 1u64 << j;
            let mut p = d2 as usize;
            for r in 0..d2 as usize {
                if used[r] == 0 && masks[r] & bit != 0 {
                    p = r;
                    break;
                }
            }
            if p >= d2 as usize {
                return false; // singular dense corner
            }
            used[p] = 1;
            pivot_row[j] = p as u32;
            for r in 0..d2 as usize {
                if r != p && masks[r] & bit != 0 {
                    masks[r] ^= masks[p];
                    unsafe {
                        let dst = smut(rhs.as_mut_ptr().add(r * bb), bb);
                        let src = sref(rhs.as_ptr().add(p * bb), bb);
                        gf256::add_mem(dst, src);
                    }
                    st.dense_solve_block_ops += 1;
                }
            }
        }
        for j in 0..d2 as usize {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rhs.as_ptr().add(pivot_row[j] as usize * bb),
                    parity_blocks.add((s + j as u32) as usize * bb),
                    bb,
                );
            }
            st.dense_solve_block_ops += 1;
        }
    }

    // --- Cauchy heavy rows ---
    if h > 0 {
        let window = 256u32 - h;
        let mut coef = vec![0u8; h as usize * window as usize];
        for r in 0..h as usize {
            for m in 0..window as usize {
                coef[r * window as usize + m] =
                    heavy_coefficient(r as u32, m as u32, h);
            }
        }

        let mut rhs = vec![0u8; h as usize * bb];
        let use_residue_buckets = heavy_base >= 2 * window;
        let use_full_bucket_storage =
            use_residue_buckets && (window as u64) * (bb as u64) <= K_HEAVY_BUCKET_STORAGE_LIMIT;

        if use_full_bucket_storage {
            let mut bucket = vec![0u8; window as usize * bb];
            let mut m = 0usize;
            for c in 0..heavy_base {
                unsafe {
                    let dst = smut(bucket.as_mut_ptr().add(m * bb), bb);
                    let src = sref(column_value(c), bb);
                    gf256::add_mem(dst, src);
                }
                st.heavy_bucket_xors += 1;
                m += 1;
                if m >= window as usize {
                    m = 0;
                }
            }
            for mm in 0..window as usize {
                let mut scales = vec![0u8; h as usize];
                for r in 0..h as usize {
                    scales[r] = coef[r * window as usize + mm];
                }
                let mut dests: Vec<&mut [u8]> = rhs
                    .chunks_mut(bb)
                    .take(h as usize)
                    .collect();
                let src = unsafe {
                    sref(bucket.as_ptr().add(mm * bb), bb)
                };
                gf256::muladd_multi_mem(&mut dests, &scales, src);
                st.heavy_mul_adds += h as u64;
            }
        } else if use_residue_buckets {
            let mut bucket = vec![0u8; bb];
            for m in 0..window as usize {
                bucket.fill(0);
                let mut c = m as u32;
                while c < heavy_base {
                    unsafe {
                        gf256::add_mem(
                            smut(bucket.as_mut_ptr(), bb),
                            sref(column_value(c), bb),
                        );
                    }
                    st.heavy_bucket_xors += 1;
                    c += window;
                }
                let mut scales = vec![0u8; h as usize];
                for r in 0..h as usize {
                    scales[r] = coef[r * window as usize + m];
                }
                let mut dests: Vec<&mut [u8]> =
                    rhs.chunks_mut(bb).take(h as usize).collect();
                let src = unsafe { sref(bucket.as_ptr(), bb) };
                gf256::muladd_multi_mem(&mut dests, &scales, src);
                st.heavy_mul_adds += h as u64;
            }
        } else {
            let mut m = 0usize;
            for c in 0..heavy_base {
                let v = column_value(c);
                let mut scales = vec![0u8; h as usize];
                for r in 0..h as usize {
                    scales[r] = coef[r * window as usize + m];
                }
                let mut dests: Vec<&mut [u8]> =
                    rhs.chunks_mut(bb).take(h as usize).collect();
                let src = unsafe { sref(v, bb) };
                gf256::muladd_multi_mem(&mut dests, &scales, src);
                st.heavy_mul_adds += h as u64;
                m += 1;
                if m >= window as usize {
                    m = 0;
                }
            }
        }

        // H x H Cauchy corner over heavy columns heavy_base + j.
        let mut corner = vec![0u8; h as usize * h as usize];
        for r in 0..h as usize {
            for j in 0..h as usize {
                corner[r * h as usize + j] = coef
                    [r * window as usize + ((heavy_base + j as u32) % window) as usize];
            }
        }

        let mut pivot_row = vec![0u32; h as usize];
        let mut used = vec![0u8; h as usize];
        for j in 0..h as usize {
            let mut p = h as usize;
            for r in 0..h as usize {
                if used[r] == 0 && corner[r * h as usize + j] != 0 {
                    p = r;
                    break;
                }
            }
            if p >= h as usize {
                return false; // cannot happen for a true Cauchy corner
            }
            used[p] = 1;
            pivot_row[j] = p as u32;

            let pivot_value = corner[p * h as usize + j];
            if pivot_value != 1 {
                let inv = gf256::inv(pivot_value);
                for kk in 0..h as usize {
                    corner[p * h as usize + kk] =
                        gf256::mul(corner[p * h as usize + kk], inv);
                }
                unsafe {
                    let dst = smut(rhs.as_mut_ptr().add(p * bb), bb);
                    let src = sref(rhs.as_ptr().add(p * bb), bb);
                    gf256::div_mem(dst, src, pivot_value);
                }
                st.heavy_solve_block_ops += 1;
            }

            for r in 0..h as usize {
                let scale = corner[r * h as usize + j];
                if r == p || scale == 0 {
                    continue;
                }
                for kk in 0..h as usize {
                    corner[r * h as usize + kk] = corner[r * h as usize + kk]
                        ^ gf256::mul(scale, corner[p * h as usize + kk]);
                }
                unsafe {
                    let dst = smut(rhs.as_mut_ptr().add(r * bb), bb);
                    let src = sref(rhs.as_ptr().add(p * bb), bb);
                    if scale == 1 {
                        gf256::add_mem(dst, src);
                    } else {
                        gf256::muladd_mem(dst, scale, src);
                    }
                }
                st.heavy_solve_block_ops += 1;
            }
        }
        for j in 0..h as usize {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rhs.as_ptr().add(pivot_row[j] as usize * bb),
                    parity_blocks.add((s + d2 + j as u32) as usize * bb),
                    bb,
                );
            }
            st.heavy_solve_block_ops += 1;
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
pub fn compute_precode_values(
    system: &PrecodeSystem,
    source_blocks: &[u8],
    block_bytes: u32,
    parity_blocks: &mut [u8],
    stats: Option<&mut PrecodeEncodeStats>,
) -> bool {
    compute_precode_values_impl(
        system,
        source_blocks.as_ptr(),
        block_bytes as usize,
        parity_blocks.as_mut_ptr(),
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_recovery_block_impl(
    system: &PrecodeSystem,
    source_blocks: *const u8,
    parity_blocks: *const u8,
    block_bytes: usize,
    row_columns: &[u32],
    block_out: *mut u8,
    block_ops_out: Option<&mut u64>,
    validate_system: bool,
) -> bool {
    let k = system.params.block_count;
    let s = system.params.staircase;
    let d2 = system.params.dense_rows;
    let h = system.params.heavy_rows;
    let precode_count = s as u64 + d2 as u64 + h as u64;
    let total_columns = k as u64 + precode_count;

    let mut local_ops = 0u64;
    let ops = block_ops_out.unwrap_or(&mut local_ops);
    *ops = 0;

    if source_blocks.is_null()
        || parity_blocks.is_null()
        || block_out.is_null()
        || block_bytes == 0
        || block_bytes > 0x7fff_ffff
        || (validate_system && !has_valid_precode_system_shape(system))
    {
        return false;
    }
    for &col in row_columns {
        if col as u64 >= total_columns {
            return false;
        }
    }
    if validate_system && !validate_precode_system(system) {
        return false;
    }

    let bb = block_bytes;
    let mut acc = BlockAccumulator::new(block_out, bb, ops);
    for &col in row_columns {
        let v = unsafe {
            if col < k {
                source_blocks.add(col as usize * bb)
            } else {
                parity_blocks.add((col - k) as usize * bb)
            }
        };
        acc.add(v);
    }
    acc.finish();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn compute_recovery_block(
    system: &PrecodeSystem,
    source_blocks: &[u8],
    parity_blocks: &[u8],
    block_bytes: u32,
    row_columns: &[u32],
    block_out: &mut [u8],
    block_ops_out: Option<&mut u64>,
) -> bool {
    compute_recovery_block_impl(
        system,
        source_blocks.as_ptr(),
        parity_blocks.as_ptr(),
        block_bytes as usize,
        row_columns,
        block_out.as_mut_ptr(),
        block_ops_out,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_encoded_block_impl(
    system: &PrecodeSystem,
    codec: &PeelingCodec,
    row_seed: u64,
    mix_count: u32,
    source_blocks: *const u8,
    parity_blocks: *const u8,
    block_bytes: usize,
    block_id: u32,
    block_out: *mut u8,
    block_ops_out: Option<&mut u64>,
    validate_system: bool,
) -> bool {
    let k = system.params.block_count;
    let s = system.params.staircase;
    let d2 = system.params.dense_rows;
    let h = system.params.heavy_rows;
    let precode_count = s as u64 + d2 as u64 + h as u64;

    let mut local_ops = 0u64;
    let ops = block_ops_out.unwrap_or(&mut local_ops);
    *ops = 0;

    if source_blocks.is_null()
        || block_out.is_null()
        || block_bytes == 0
        || block_bytes > 0x7fff_ffff
        || (block_id >= k && parity_blocks.is_null())
        || (validate_system && !has_valid_precode_system_shape(system))
    {
        return false;
    }
    if validate_system && !validate_precode_system(system) {
        return false;
    }

    let bb = block_bytes;
    if block_id < k {
        unsafe {
            std::ptr::copy_nonoverlapping(
                source_blocks.add(block_id as usize * bb),
                block_out,
                bb,
            );
        }
        *ops = 1;
        return true;
    }

    let recovery_index = block_id - k;
    let row = generate_recovery_matrix_row(
        codec,
        k,
        precode_count as u32,
        recovery_index,
        mix_count,
        row_seed,
        None,
    );
    if row.is_empty() {
        return false;
    }
    compute_recovery_block_impl(
        system,
        source_blocks,
        parity_blocks,
        bb,
        &row,
        block_out,
        Some(ops),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_encoded_block(
    system: &PrecodeSystem,
    codec: &PeelingCodec,
    row_seed: u64,
    mix_count: u32,
    source_blocks: &[u8],
    parity_blocks: &[u8],
    block_bytes: u32,
    block_id: u32,
    block_out: &mut [u8],
    block_ops_out: Option<&mut u64>,
) -> bool {
    compute_encoded_block_impl(
        system,
        codec,
        row_seed,
        mix_count,
        source_blocks.as_ptr(),
        parity_blocks.as_ptr(),
        block_bytes as usize,
        block_id,
        block_out.as_mut_ptr(),
        block_ops_out,
        true,
    )
}

#[derive(Clone, Debug)]
pub struct PrecodeEncoder {
    pub system: PrecodeSystem,
    pub codec: PeelingCodec,
    pub row_seed: u64,
    pub mix_count: u32,
    pub source_blocks: *const u8,
    pub block_bytes: u32,
    pub parity_block_storage: Vec<u8>,
    pub solved_intermediate_storage: Vec<u8>,
    pub packet_config: PacketRowConfig,
    pub packet_runtime: PacketRowRuntime,
    pub stats: PrecodeEncodeStats,
    pub uses_packet_contract: bool,
    pub initialized: bool,
}

impl Default for PrecodeEncoder {
    fn default() -> Self {
        Self {
            system: PrecodeSystem::default(),
            codec: PeelingCodec::default(),
            row_seed: 0,
            mix_count: 0,
            source_blocks: std::ptr::null(),
            block_bytes: 0,
            parity_block_storage: Vec::new(),
            solved_intermediate_storage: Vec::new(),
            packet_config: PacketRowConfig::default(),
            packet_runtime: PacketRowRuntime::default(),
            stats: PrecodeEncodeStats::default(),
            uses_packet_contract: false,
            initialized: false,
        }
    }
}

impl PrecodeEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn source_block_count(&self) -> u32 {
        if self.initialized { self.system.params.block_count } else { 0 }
    }

    pub fn parity_block_count(&self) -> u32 {
        if self.initialized {
            self.system.params.staircase
                + self.system.params.dense_rows
                + self.system.params.heavy_rows
        } else {
            0
        }
    }

    pub fn block_bytes(&self) -> u32 {
        if self.initialized { self.block_bytes } else { 0 }
    }

    pub fn recovery_row_seed(&self) -> u64 {
        if self.initialized { self.row_seed } else { 0 }
    }

    pub fn recovery_mix_count(&self) -> u32 {
        if self.initialized { self.mix_count } else { 0 }
    }

    pub fn parity_blocks(&self) -> &[u8] {
        if !self.initialized {
            return &[];
        }
        if self.uses_packet_contract {
            let k = self.system.params.block_count as usize;
            let bb = self.block_bytes as usize;
            return &self.solved_intermediate_storage[k * bb..];
        }
        &self.parity_block_storage
    }

    pub fn intermediate_blocks(&self) -> &[u8] {
        if self.initialized && self.uses_packet_contract {
            &self.solved_intermediate_storage
        } else {
            &[]
        }
    }

    pub fn has_complete_system(&self) -> bool {
        self.initialized && !self.uses_packet_contract
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize_solved_system(
        &mut self,
        system: &PrecodeSystem,
        packet_config: PacketRowConfig,
        intermediate_blocks: Vec<u8>,
        block_bytes: u32,
    ) -> WirehairResult {
        let precode_count_wide = system.params.staircase as u64
            + system.params.dense_rows as u64
            + system.params.heavy_rows as u64;
        let column_count_wide = system.params.block_count as u64 + precode_count_wide;
        if precode_count_wide > u32::MAX as u64
            || !is_packet_row_domain_valid_pub(
                system.params.block_count,
                precode_count_wide as u32,
                packet_config.mix_count,
            )
            || !has_valid_precode_system_shape(system)
            || block_bytes == 0
            || block_bytes > 0x7fff_ffff
            || column_count_wide * block_bytes as u64 > usize::MAX as u64
            || intermediate_blocks.len() != column_count_wide as usize * block_bytes as usize
        {
            return WirehairResult::InvalidInput;
        }
        if !validate_precode_system(system) {
            return WirehairResult::InvalidInput;
        }

        let mut next = PrecodeEncoder::new();
        next.system.params = system.params;
        next.row_seed = packet_config.peel_seed as u64;
        next.mix_count = packet_config.mix_count;
        next.block_bytes = block_bytes;
        next.packet_config = packet_config;
        next.packet_runtime = PacketRowRuntime::initialize(
            system.params.block_count,
            precode_count_wide as u32,
            packet_config.mix_count,
        );
        if next.packet_runtime.source_prime_pub() == 0 {
            return WirehairResult::InvalidInput;
        }
        next.solved_intermediate_storage = intermediate_blocks;
        next.source_blocks = next.solved_intermediate_storage.as_ptr();
        next.uses_packet_contract = true;
        next.initialized = true;
        *self = next;
        WirehairResult::Success
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize_result(
        &mut self,
        system: &PrecodeSystem,
        codec: &PeelingCodec,
        row_seed: u64,
        mix_count: u32,
        source_blocks: &[u8],
        block_bytes: u32,
    ) -> WirehairResult {
        if source_blocks.is_empty()
            || block_bytes == 0
            || block_bytes > 0x7fff_ffff
        {
            return WirehairResult::InvalidInput;
        }
        if !validate_precode_system(system) {
            return WirehairResult::InvalidInput;
        }
        let parity_count_wide = system.params.staircase as u64
            + system.params.dense_rows as u64
            + system.params.heavy_rows as u64;
        if system.params.block_count as u64 * block_bytes as u64 > usize::MAX as u64
            || parity_count_wide == 0
            || parity_count_wide > usize::MAX as u64 / block_bytes as u64
        {
            return WirehairResult::InvalidInput;
        }

        let mut parity = vec![0u8; parity_count_wide as usize * block_bytes as usize];
        let mut stats = PrecodeEncodeStats::default();
        if !compute_precode_values_impl(
            system,
            source_blocks.as_ptr(),
            block_bytes as usize,
            parity.as_mut_ptr(),
            Some(&mut stats),
        ) {
            return WirehairResult::BadDenseSeed;
        }

        let mut next = PrecodeEncoder::new();
        next.system = system.clone();
        next.codec = codec.clone();
        next.row_seed = row_seed;
        next.mix_count = mix_count;
        next.source_blocks = source_blocks.as_ptr();
        next.block_bytes = block_bytes;
        next.parity_block_storage = parity;
        next.stats = stats;
        next.initialized = true;
        *self = next;
        WirehairResult::Success
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_result(
        &self,
        block_id: u32,
        block_out: &mut [u8],
        block_ops_out: Option<&mut u64>,
    ) -> WirehairResult {
        if !self.initialized || block_out.is_empty() {
            return WirehairResult::InvalidInput;
        }
        let mut local_ops = 0u64;
        let ops = block_ops_out.unwrap_or(&mut local_ops);
        *ops = 0;

        if self.uses_packet_contract {
            if !evaluate_packet_block_for_validated_system_with_runtime(
                &self.system,
                &self.packet_config,
                &self.packet_runtime,
                &self.solved_intermediate_storage,
                self.block_bytes as usize,
                block_id,
                block_out,
                Some(ops),
            ) {
                return WirehairResult::InvalidInput;
            }
            return WirehairResult::Success;
        }
        if !compute_encoded_block_impl(
            &self.system,
            &self.codec,
            self.row_seed,
            self.mix_count,
            self.source_blocks,
            self.parity_block_storage.as_ptr(),
            self.block_bytes as usize,
            block_id,
            block_out.as_mut_ptr(),
            Some(ops),
            false,
        ) {
            return WirehairResult::InvalidInput;
        }
        WirehairResult::Success
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MessagePrecodeEncoderOptions {
    pub recovery_mix_count: u32,
    pub dense_anchors: DenseAnchorLayout,
    pub dense_identity_corner: bool,
    pub precode_seed_salt: u64,
    pub recovery_row_seed_salt: u64,
    pub cache_systematic_source: bool,
    pub cache_received_systematic_packets: bool,
}

impl Default for MessagePrecodeEncoderOptions {
    fn default() -> Self {
        Self {
            recovery_mix_count: K_DEFAULT_RECOVERY_MIX_COUNT,
            dense_anchors: DenseAnchorLayout::Disabled,
            dense_identity_corner: false,
            precode_seed_salt: K_MESSAGE_PRECODE_SEED_SALT,
            recovery_row_seed_salt: K_MESSAGE_RECOVERY_ROW_SEED_SALT,
            cache_systematic_source: false,
            cache_received_systematic_packets: false,
        }
    }
}

fn is_supported_message_precode_contract(
    dense_anchors: DenseAnchorLayout,
    recovery_mix_count: u32,
    dense_identity_corner: bool,
) -> bool {
    (dense_anchors == DenseAnchorLayout::Disabled
        && recovery_mix_count == K_CERTIFIED_PACKET_MIX_COUNT)
        || (dense_anchors == DenseAnchorLayout::Two07
            && recovery_mix_count == 2
            && !dense_identity_corner)
}

fn select_message_graph_seed_profile(
    payload_profile: &SeedProfile,
    options: &MessagePrecodeEncoderOptions,
) -> SeedProfile {
    if options.dense_anchors == DenseAnchorLayout::Two07
        && options.recovery_mix_count == 2
    {
        return super::seeds::select_seed_profile(
            payload_profile.block_count,
            K_TWO07_MIX2_GRAPH_SEED_BLOCK_BYTES,
        );
    }
    payload_profile.clone()
}

pub fn make_message_precode_configuration(
    payload_profile: &SeedProfile,
    options: &MessagePrecodeEncoderOptions,
    params: &mut PrecodeParams,
    packet_config: &mut PacketRowConfig,
) {
    let graph_profile = select_message_graph_seed_profile(payload_profile, options);
    let mut salt = options.precode_seed_salt;
    if options.dense_identity_corner {
        salt ^= K_DENSE_IDENTITY_CORNER_SALT;
    }
    *params = super::precode::make_certified_params(
        payload_profile.block_count,
        matrix_seed_from_profile(&graph_profile, 0, salt),
    );
    params.dense_anchors = options.dense_anchors;
    params.dense_identity_corner = options.dense_identity_corner;
    packet_config.peel_seed = packet_peel_seed_from_profile(
        &graph_profile,
        options.recovery_row_seed_salt,
    ) as u32;
    packet_config.mix_count = options.recovery_mix_count;
}

pub fn has_message_precode_contract_state(profile: &SeedProfile) -> bool {
    profile.v2_seed_selected
        || profile.v2_seed_attempt != 0
        || profile.v2_precode_contract_version != 0
        || profile.v2_packet_row_contract_version != 0
        || profile.v2_staircase_count != 0
        || profile.v2_dense_row_count != 0
        || profile.v2_heavy_row_count != 0
        || profile.v2_source_hits != 0
        || profile.v2_precode_seed != 0
        || profile.v2_packet_peel_seed != 0
        || profile.v2_recovery_mix_count != 0
        || profile.v2_dense_anchor_layout != 0
        || profile.v2_dense_identity_corner
        || profile.v2_precode_seed_salt != 0
        || profile.v2_recovery_row_seed_salt != 0
}

pub fn resolve_message_precode_options(
    profile: &SeedProfile,
    requested_options: Option<&MessagePrecodeEncoderOptions>,
    resolved_options: &mut MessagePrecodeEncoderOptions,
) -> bool {
    if !profile.v2_seed_selected {
        if has_message_precode_contract_state(profile) {
            return false;
        }
        *resolved_options = requested_options.copied().unwrap_or_default();
        return is_supported_message_precode_contract(
            resolved_options.dense_anchors,
            resolved_options.recovery_mix_count,
            resolved_options.dense_identity_corner,
        );
    }

    if profile.v2_seed_attempt >= K_MAX_PACKET_SEED_ATTEMPTS
        || profile.v2_precode_contract_version
            != super::solve::K_PRECODE_CONTRACT_VERSION
        || profile.v2_packet_row_contract_version
            != super::solve::K_PACKET_ROW_CONTRACT_VERSION
        || profile.v2_staircase_count == 0
        || profile.v2_staircase_count != profile.dense_count as u32
        || profile.v2_dense_row_count == 0
        || profile.v2_heavy_row_count == 0
        || profile.v2_source_hits == 0
        || !is_supported_message_precode_contract(
            dense_anchor_layout_from_u32(profile.v2_dense_anchor_layout),
            profile.v2_recovery_mix_count,
            profile.v2_dense_identity_corner,
        )
    {
        return false;
    }

    let mut bound = MessagePrecodeEncoderOptions {
        recovery_mix_count: profile.v2_recovery_mix_count,
        dense_anchors: dense_anchor_layout_from_u32(profile.v2_dense_anchor_layout),
        dense_identity_corner: profile.v2_dense_identity_corner,
        precode_seed_salt: profile.v2_precode_seed_salt,
        recovery_row_seed_salt: profile.v2_recovery_row_seed_salt,
        cache_systematic_source: false,
        cache_received_systematic_packets: false,
    };
    if let Some(req) = requested_options {
        if req.recovery_mix_count != bound.recovery_mix_count
            || req.dense_anchors != bound.dense_anchors
            || req.dense_identity_corner != bound.dense_identity_corner
            || req.precode_seed_salt != bound.precode_seed_salt
            || req.recovery_row_seed_salt != bound.recovery_row_seed_salt
        {
            return false;
        }
        bound.cache_systematic_source = req.cache_systematic_source;
        bound.cache_received_systematic_packets = req.cache_received_systematic_packets;
    }
    *resolved_options = bound;
    true
}

fn dense_anchor_layout_from_u32(v: u32) -> DenseAnchorLayout {
    match v {
        1 => DenseAnchorLayout::Two07,
        2 => DenseAnchorLayout::Four0369,
        _ => DenseAnchorLayout::Disabled,
    }
}

pub fn resolve_message_precode_configuration(
    profile: &SeedProfile,
    options: &MessagePrecodeEncoderOptions,
    params: &mut PrecodeParams,
    packet_config: &mut PacketRowConfig,
) -> bool {
    let mut validated_options = MessagePrecodeEncoderOptions::default();
    if !resolve_message_precode_options(profile, Some(options), &mut validated_options) {
        return false;
    }
    if profile.dense_count == 0
        || profile.dense_count as u32 > K_MAX_DENSE_COUNT as u32
        || (profile.block_count >= K_TINY_TABLE_COUNT as u32
            && profile.dense_count as u32 % 4 != 2)
    {
        return false;
    }
    if validated_options.dense_anchors == DenseAnchorLayout::Two07
        && profile.dense_count as u32
            != super::precode::make_certified_params(profile.block_count, 0).staircase
    {
        return false;
    }
    if profile.v2_seed_selected {
        let mut expected = PrecodeParams::default();
        let mut expected_packet = PacketRowConfig::default();
        make_message_precode_configuration(profile, &validated_options, &mut expected, &mut expected_packet);
        expected.staircase = profile.dense_count as u32;
        expected = precode_params_for_attempt(&expected, profile.v2_seed_attempt);
        expected_packet = packet_config_for_attempt(&expected_packet, profile.v2_seed_attempt);

        if profile.v2_staircase_count != expected.staircase
            || profile.v2_dense_row_count != expected.dense_rows
            || profile.v2_heavy_row_count != expected.heavy_rows
            || profile.v2_source_hits != expected.source_hits
            || profile.v2_precode_seed != expected.seed
            || profile.v2_packet_peel_seed != expected_packet.peel_seed
            || profile.v2_recovery_mix_count != expected_packet.mix_count
            || profile.v2_dense_anchor_layout != expected.dense_anchors as u32
            || profile.v2_dense_identity_corner != expected.dense_identity_corner
        {
            return false;
        }
        *params = expected;
        *packet_config = expected_packet;
    } else {
        make_message_precode_configuration(profile, &validated_options, params, packet_config);
        params.staircase = profile.dense_count as u32;
    }

    let precode_count_wide = params.staircase as u64
        + params.dense_rows as u64
        + params.heavy_rows as u64;
    precode_count_wide <= u32::MAX as u64
        && is_packet_row_domain_valid_pub(
            params.block_count,
            precode_count_wide as u32,
            packet_config.mix_count,
        )
}

pub fn bind_message_precode_profile(
    profile: &mut SeedProfile,
    options: &MessagePrecodeEncoderOptions,
    system: &PrecodeSystem,
    packet_config: &PacketRowConfig,
    packet_seed_attempt: u32,
) {
    profile.dense_count = system.params.staircase as u16;
    profile.v2_seed_selected = true;
    profile.v2_seed_attempt = packet_seed_attempt;
    profile.v2_precode_contract_version = super::solve::K_PRECODE_CONTRACT_VERSION;
    profile.v2_packet_row_contract_version = super::solve::K_PACKET_ROW_CONTRACT_VERSION;
    profile.v2_staircase_count = system.params.staircase;
    profile.v2_dense_row_count = system.params.dense_rows;
    profile.v2_heavy_row_count = system.params.heavy_rows;
    profile.v2_source_hits = system.params.source_hits;
    profile.v2_precode_seed = system.params.seed;
    profile.v2_packet_peel_seed = packet_config.peel_seed;
    profile.v2_recovery_mix_count = packet_config.mix_count;
    profile.v2_dense_anchor_layout = system.params.dense_anchors as u32;
    profile.v2_dense_identity_corner = system.params.dense_identity_corner;
    profile.v2_precode_seed_salt = options.precode_seed_salt;
    profile.v2_recovery_row_seed_salt = options.recovery_row_seed_salt;
}

#[derive(Default)]
pub struct MessagePrecodeEncoder {
    pub profile: SeedProfile,
    pub options: MessagePrecodeEncoderOptions,
    pub encoder: PrecodeEncoder,
    pub solve_stats: PrecodeSolveStats,
    pub message_bytes: u64,
    pub block_bytes: u32,
    pub systematic_source_cache: Vec<u8>,
    pub initialized: bool,
}

impl MessagePrecodeEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn message_bytes(&self) -> u64 {
        if self.initialized { self.message_bytes } else { 0 }
    }

    pub fn source_block_count(&self) -> u32 {
        if self.initialized { self.profile.block_count } else { 0 }
    }

    pub fn block_bytes(&self) -> u32 {
        if self.initialized { self.block_bytes } else { 0 }
    }

    pub fn release_systematic_source_cache(&mut self) {
        self.systematic_source_cache = Vec::new();
        self.options.cache_systematic_source = false;
    }

    pub fn has_systematic_source_cache(&self) -> bool {
        !self.systematic_source_cache.is_empty()
    }

    pub fn systematic_source_cache_bytes(&self) -> usize {
        self.systematic_source_cache.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize_result(
        &mut self,
        message: &[u8],
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
        options: Option<&MessagePrecodeEncoderOptions>,
    ) -> WirehairResult {
        let block_count = match message_block_count(message_bytes, block_bytes) {
            Some(c) => c,
            None => return WirehairResult::InvalidInput,
        };

        let profile = match seed_override {
            Some(p) => p.clone(),
            None => super::seeds::select_seed_profile(block_count, block_bytes),
        };
        if profile.block_count != block_count || profile.block_bytes != block_bytes {
            return WirehairResult::InvalidInput;
        }
        let mut opts = MessagePrecodeEncoderOptions::default();
        if !resolve_message_precode_options(&profile, options, &mut opts) {
            return WirehairResult::InvalidInput;
        }

        let padded_source_bytes = block_count as u64 * block_bytes as u64;
        if padded_source_bytes > usize::MAX as u64 {
            return WirehairResult::InvalidInput;
        }

        let mut systematic_source_cache = Vec::new();
        if opts.cache_systematic_source {
            systematic_source_cache = message[..message_bytes as usize].to_vec();
        }
        let final_bytes = (message_bytes % block_bytes as u64) as u32;
        let mut padded_final_block: Vec<u8> = Vec::new();
        if final_bytes != 0 {
            padded_final_block = vec![0u8; block_bytes as usize];
            let start = (block_count - 1) as usize * block_bytes as usize;
            padded_final_block[..final_bytes as usize]
                .copy_from_slice(&message[start..start + final_bytes as usize]);
        }

        let mut base_params = PrecodeParams::default();
        let mut base_config = PacketRowConfig::default();
        if !resolve_message_precode_configuration(
            &profile, &opts, &mut base_params, &mut base_config,
        ) {
            return WirehairResult::InvalidInput;
        }
        let mut packet_seed_attempt = if profile.v2_seed_selected {
            profile.v2_seed_attempt
        } else {
            0
        };
        let mut params = base_params;
        let mut packet_config = base_config;

        let mut system = PrecodeSystem::default();
        if !build_precode_system(&params, &mut system) {
            return WirehairResult::InvalidInput;
        }
        let precode_count_wide = params.staircase as u64
            + params.dense_rows as u64
            + params.heavy_rows as u64;
        let solve_runtime = PacketRowRuntime::initialize(
            block_count,
            precode_count_wide as u32,
            packet_config.mix_count,
        );
        if precode_count_wide > u32::MAX as u64 || solve_runtime.source_prime_pub() == 0 {
            return WirehairResult::InvalidInput;
        }

        // Solve consumes every packet synchronously; borrow complete blocks
        // and own only a zero-padded partial final block.
        let packets: Vec<SolvePacket> = (0..block_count)
            .map(|block_id| {
                let data: &[u8] = if final_bytes != 0 && block_id + 1 == block_count {
                    &padded_final_block
                } else {
                    let start = block_id as usize * block_bytes as usize;
                    &message[start..start + block_bytes as usize]
                };
                SolvePacket { block_id, data }
            })
            .collect();

        let mut intermediate_blocks: Vec<u8> = Vec::new();
        let mut solve_stats = PrecodeSolveStats::default();
        let mut solve_result = solve_precode_system_for_validated_system_with_runtime(
            &system,
            &packet_config,
            &solve_runtime,
            &packets,
            block_bytes,
            &mut intermediate_blocks,
            Some(&mut solve_stats),
            None,
            usize::MAX,
            super::solve::PackedBinaryResidualPolicy::GenericCheckpoint,
        );
        if solve_result == WirehairResult::NeedMore || solve_result == WirehairResult::Error {
            if profile.v2_seed_selected {
                return classify_exact_systematic_construction_failure(
                    &system, &packet_config, &solve_runtime, solve_result,
                );
            }
            let mut selected_system = PrecodeSystem::default();
            let mut selected_config = PacketRowConfig::default();
            let select_result = select_systematic_configuration(
                &base_params,
                &base_config,
                &mut selected_system,
                &mut selected_config,
                Some(&mut packet_seed_attempt),
            );
            if select_result != WirehairResult::Success {
                return select_result;
            }
            if packet_seed_attempt == 0 {
                return WirehairResult::Error;
            }
            intermediate_blocks.clear();
            system = selected_system;
            solve_result = solve_precode_system_for_validated_system_with_runtime(
                &system,
                &selected_config,
                &solve_runtime,
                &packets,
                block_bytes,
                &mut intermediate_blocks,
                Some(&mut solve_stats),
                None,
                usize::MAX,
                super::solve::PackedBinaryResidualPolicy::GenericCheckpoint,
            );
            packet_config = selected_config;
        }
        if solve_result != WirehairResult::Success {
            return solve_result;
        }
        solve_stats.packet_seed_attempt = packet_seed_attempt;

        let mut next_encoder = PrecodeEncoder::new();
        let encoder_result = next_encoder.initialize_solved_system(
            &system,
            packet_config,
            intermediate_blocks,
            block_bytes,
        );
        if encoder_result != WirehairResult::Success {
            return encoder_result;
        }

        self.encoder = next_encoder;
        self.profile = profile;
        bind_message_precode_profile(
            &mut self.profile,
            &opts,
            &system,
            &packet_config,
            packet_seed_attempt,
        );
        self.options = opts;
        self.solve_stats = solve_stats;
        self.message_bytes = message_bytes;
        self.block_bytes = block_bytes;
        self.systematic_source_cache = systematic_source_cache;
        self.initialized = true;
        WirehairResult::Success
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_result(
        &self,
        block_id: u32,
        block_out: &mut [u8],
        out_bytes: u32,
        data_bytes_out: &mut u32,
        block_ops_out: Option<&mut u64>,
    ) -> WirehairResult {
        if !self.initialized || block_out.is_empty() {
            return WirehairResult::InvalidInput;
        }
        let k = self.profile.block_count;
        if block_id < k {
            let bytes = source_block_bytes(
                self.message_bytes,
                self.block_bytes,
                k,
                block_id,
            ) as usize;
            if (out_bytes as usize) < bytes {
                return WirehairResult::InvalidInput;
            }
            if !self.systematic_source_cache.is_empty() {
                let start = block_id as usize * self.block_bytes as usize;
                block_out[..bytes].copy_from_slice(
                    &self.systematic_source_cache[start..start + bytes],
                );
                if let Some(ops) = block_ops_out {
                    *ops = 0;
                }
                *data_bytes_out = bytes as u32;
                return WirehairResult::Success;
            }
            if bytes == self.block_bytes as usize {
                let r = self.encoder.encode_result(block_id, block_out, block_ops_out);
                if r != WirehairResult::Success { return r; }
            } else {
                let mut full_block = vec![0u8; self.block_bytes as usize];
                let mut ops = 0u64;
                let r = self.encoder.encode_result(block_id, &mut full_block, Some(&mut ops));
                if r != WirehairResult::Success { return r; }
                block_out[..bytes].copy_from_slice(&full_block[..bytes]);
                if let Some(o) = block_ops_out {
                    *o = ops;
                }
            }
            *data_bytes_out = bytes as u32;
            return WirehairResult::Success;
        }

        if (out_bytes as usize) < self.block_bytes as usize {
            return WirehairResult::InvalidInput;
        }
        let r = self.encoder.encode_result(block_id, block_out, block_ops_out);
        if r != WirehairResult::Success { return r; }
        *data_bytes_out = self.block_bytes;
        WirehairResult::Success
    }
}

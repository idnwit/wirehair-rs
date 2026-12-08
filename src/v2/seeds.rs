//! Port of codec/WirehairV2Seeds.{h,cpp}

use crate::tools::{
    get_dense_count, get_dense_seed, get_peel_seed,
    K_DENSE_SEED_COUNT, K_PEEL_SEED_SUBDIVISIONS, K_SMALL_TABLE_COUNT,
    K_TINY_TABLE_COUNT,
};
use crate::tables::{
    K_DENSE_SEEDS, K_PEEL_SEEDS, K_SMALL_DENSE_SEEDS, K_SMALL_PEEL_SEEDS,
    K_TINY_DENSE_SEEDS,
};
use super::plan::build_peel_solve_plan;
use super::policy::{select_peel_policy, PeelPolicy};
use super::peel::PeelEvaluation;

pub const K_SEED_TREE_SUBDIVISIONS: u16 = 2048;

#[derive(Clone, Debug)]
pub struct SeedProfile {
    pub block_count: u32,
    pub block_bytes: u32,
    pub policy: PeelPolicy,
    pub dense_count: u16,
    pub peel_seed: u16,
    pub dense_seed: u16,
    pub peel_seed_bucket: u16,
    pub used_peel_fixup: bool,
    pub used_dense_fixup: bool,
    pub v2_seed_selected: bool,
    pub v2_seed_attempt: u32,
    pub v2_precode_contract_version: u32,
    pub v2_packet_row_contract_version: u32,
    pub v2_staircase_count: u32,
    pub v2_dense_row_count: u32,
    pub v2_heavy_row_count: u32,
    pub v2_source_hits: u32,
    pub v2_precode_seed: u64,
    pub v2_packet_peel_seed: u32,
    pub v2_recovery_mix_count: u32,
    pub v2_dense_anchor_layout: u32,
    pub v2_dense_identity_corner: bool,
    pub v2_precode_seed_salt: u64,
    pub v2_recovery_row_seed_salt: u64,
    pub tuned: bool,
    pub tuning_residual_mean: f64,
    pub tuning_residual_columns: u32,
    pub tuning_xor_cost: u64,
    pub tuning_candidates_requested: u16,
    pub tuning_candidates_unique: u16,
    pub tuning_candidates_completed: u16,
    pub tuning_trials: u32,
}

impl Default for SeedProfile {
    fn default() -> Self {
        SeedProfile {
            block_count: 0,
            block_bytes: 0,
            policy: PeelPolicy::default(),
            dense_count: 0,
            peel_seed: 0,
            dense_seed: 0,
            peel_seed_bucket: 0,
            used_peel_fixup: false,
            used_dense_fixup: false,
            v2_seed_selected: false,
            v2_seed_attempt: 0,
            v2_precode_contract_version: 0,
            v2_packet_row_contract_version: 0,
            v2_staircase_count: 0,
            v2_dense_row_count: 0,
            v2_heavy_row_count: 0,
            v2_source_hits: 0,
            v2_precode_seed: 0,
            v2_packet_peel_seed: 0,
            v2_recovery_mix_count: 0,
            v2_dense_anchor_layout: 0,
            v2_dense_identity_corner: false,
            v2_precode_seed_salt: 0,
            v2_recovery_row_seed_salt: 0,
            tuned: false,
            tuning_residual_mean: 0.0,
            tuning_residual_columns: 0,
            tuning_xor_cost: 0,
            tuning_candidates_requested: 0,
            tuning_candidates_unique: 0,
            tuning_candidates_completed: 0,
            tuning_trials: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SeedTuningOptions {
    pub peel_candidates: u16,
    pub trials_per_candidate: u32,
    pub seed: u64,
}

pub fn default_seed_tuning_options() -> SeedTuningOptions {
    SeedTuningOptions { peel_candidates: 16, trials_per_candidate: 3, seed: 0x9a7e11a }
}

#[derive(Clone, Copy, Debug)]
pub struct SeedTuningCandidate {
    pub peel_seed: u16,
    pub dense_seed: u16,
    pub residual_mean: f64,
    pub residual_max: u32,
    pub xor_cost_mean: u64,
    pub score: f64,
}

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

fn has_peel_fixup(block_count: u32, selected_seed: u16) -> bool {
    let raw = if block_count < (K_TINY_TABLE_COUNT + K_SMALL_TABLE_COUNT) as u32 {
        K_SMALL_PEEL_SEEDS[block_count as usize] as u16
    } else {
        K_PEEL_SEEDS[(block_count as usize) % K_PEEL_SEED_SUBDIVISIONS] as u16
    };
    selected_seed != raw
}

fn has_dense_fixup(block_count: u32, dense_count: u16, selected_seed: u16) -> bool {
    let raw = if block_count < K_TINY_TABLE_COUNT as u32 {
        K_TINY_DENSE_SEEDS[block_count as usize]
    } else if block_count < (K_TINY_TABLE_COUNT + K_SMALL_TABLE_COUNT) as u32 {
        K_SMALL_DENSE_SEEDS[(block_count - K_TINY_TABLE_COUNT as u32) as usize] as u16
    } else {
        let table_index = (dense_count / 4) as usize;
        if table_index < K_DENSE_SEED_COUNT {
            K_DENSE_SEEDS[table_index] as u16
        } else {
            0
        }
    };
    selected_seed != raw
}

fn make_base_profile(block_count: u32, block_bytes: u32) -> SeedProfile {
    let mut p = SeedProfile::default();
    p.block_count = block_count;
    p.block_bytes = block_bytes;
    p.policy = select_peel_policy(block_count, block_bytes);
    p.dense_count = get_dense_count(block_count);
    p.peel_seed = get_peel_seed(block_count);
    p.dense_seed = get_dense_seed(block_count, p.dense_count);
    p.peel_seed_bucket = peel_seed_bucket(block_count);
    p.used_peel_fixup = has_peel_fixup(block_count, p.peel_seed);
    p.used_dense_fixup = has_dense_fixup(block_count, p.dense_count, p.dense_seed);
    p.tuned = false;
    p
}

fn candidate_score(residual_mean: f64, pop_mean: f64, pop_sd: f64, xor_cost: u64) -> f64 {
    let limit = pop_mean + 1.5 * pop_sd + 2.0;
    let outlier = if residual_mean > limit { residual_mean - limit } else { 0.0 };
    outlier * outlier * 1_000_000.0 + xor_cost as f64
}

fn permutation_step(key: u32) -> u16 {
    ((hash32(key) | 1) & 0xff) as u16
}

pub fn peel_seed_bucket(block_count: u32) -> u16 {
    (block_count % K_SEED_TREE_SUBDIVISIONS as u32) as u16
}

pub fn candidate_peel_seed(bucket: u16, base_seed: u16, index: u16) -> u16 {
    if index == 0 {
        return base_seed & 0xff;
    }
    let step = permutation_step(
        ((bucket as u32) << 16) ^ ((base_seed as u32) << 8) ^ 0x7065656c,
    );
    (((base_seed & 0xff) as u32 + step as u32 * index as u32) & 0xff) as u16
}

pub fn candidate_dense_seed(base_seed: u16, index: u16) -> u16 {
    if index == 0 {
        return base_seed;
    }
    let step = permutation_step((base_seed as u32) ^ 0x64656e73);
    (((base_seed & 0xff) as u32 + step as u32 * index as u32) & 0xff) as u16
}

pub fn select_seed_profile(block_count: u32, block_bytes: u32) -> SeedProfile {
    make_base_profile(block_count, block_bytes)
}

pub fn tune_seed_profile(
    block_count: u32,
    block_bytes: u32,
    options: &SeedTuningOptions,
) -> SeedProfile {
    let mut base = make_base_profile(block_count, block_bytes);
    if block_count < 2 {
        return base;
    }

    let requested = options.peel_candidates;
    let mut peel_candidates = if requested > 0 { requested } else { 1 };
    if peel_candidates > 256 {
        peel_candidates = 256;
    }
    let trials = if options.trials_per_candidate > 0 {
        options.trials_per_candidate
    } else {
        1
    };

    let mut candidates: Vec<SeedTuningCandidate> = Vec::new();
    let mut residual_sum = 0.0f64;
    let mut residual_sq = 0.0f64;
    for i in 0..peel_candidates {
        let mut cand = SeedTuningCandidate {
            peel_seed: candidate_peel_seed(base.peel_seed_bucket, base.peel_seed, i),
            dense_seed: base.dense_seed,
            residual_mean: 0.0,
            residual_max: 0,
            xor_cost_mean: 0,
            score: 0.0,
        };
        let mut xor_sum: u64 = 0;
        for trial in 0..trials {
            let mut tp = base.clone();
            tp.peel_seed = cand.peel_seed;
            tp.dense_seed = cand.dense_seed;
            let salt = options.seed ^ ((trial as u64).wrapping_mul(0xd6e8feb86659fd93));
            let plan = build_peel_solve_plan(&tp, 0, salt);
            let eval: &PeelEvaluation = &plan.evaluation;
            cand.residual_mean += eval.residual_columns as f64;
            if eval.residual_columns > cand.residual_max {
                cand.residual_max = eval.residual_columns;
            }
            xor_sum = xor_sum.wrapping_add(eval.total_xor_cost);
        }
        cand.residual_mean /= trials as f64;
        cand.xor_cost_mean = xor_sum / trials as u64;
        residual_sum += cand.residual_mean;
        residual_sq += cand.residual_mean * cand.residual_mean;
        candidates.push(cand);
    }

    let n = peel_candidates as f64;
    let pop_mean = residual_sum / n;
    let mut pop_var = residual_sq / n - pop_mean * pop_mean;
    if pop_var < 0.0 {
        pop_var = 0.0;
    }
    let pop_sd = pop_var.sqrt();

    let mut best = 0usize;
    for (i, c) in candidates.iter().enumerate() {
        let score = candidate_score(c.residual_mean, pop_mean, pop_sd, c.xor_cost_mean);
        if score < candidate_score(candidates[best].residual_mean, pop_mean, pop_sd, candidates[best].xor_cost_mean) {
            best = i;
        }
    }

    let b = candidates[best];
    base.peel_seed = b.peel_seed;
    base.dense_seed = b.dense_seed;
    base.used_peel_fixup = has_peel_fixup(block_count, base.peel_seed);
    base.used_dense_fixup = has_dense_fixup(block_count, base.dense_count, base.dense_seed);
    base.tuned = true;
    base.tuning_residual_mean = b.residual_mean;
    base.tuning_residual_columns = b.residual_max;
    base.tuning_xor_cost = b.xor_cost_mean;
    base.tuning_candidates_requested = requested;
    base.tuning_candidates_unique = peel_candidates;
    base.tuning_candidates_completed = peel_candidates;
    base.tuning_trials = trials;
    base
}

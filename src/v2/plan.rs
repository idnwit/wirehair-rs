//! Port of codec/WirehairV2Plan.{h,cpp}

use super::peel::{generate_peel_matrix_rows, evaluate_peeling_rows, PeelEvaluation, K_MAX_PEEL_MATRIX_ROWS};
use super::seeds::SeedProfile;
use super::policy::PeelingCodec;

#[derive(Clone, Debug)]
pub struct PeelSolvePlan {
    pub profile: SeedProfile,
    pub row_count: u32,
    pub matrix_seed: u64,
    pub rows: Vec<Vec<u16>>,
    pub evaluation: PeelEvaluation,
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn matrix_seed_from_profile(
    profile: &SeedProfile,
    row_count: u32,
    salt: u64,
) -> u64 {
    let mut seed = salt;
    seed ^= mix64((profile.block_count as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    seed ^= mix64((profile.block_bytes as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    seed ^= mix64((row_count as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    seed ^= mix64((profile.peel_seed as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
    seed ^= mix64((profile.dense_seed as u64).wrapping_mul(0xa076_1d64_78bd_642f));
    seed ^= mix64((profile.dense_count as u64).wrapping_mul(0xe703_7ed1_a0b4_28db));
    seed ^= mix64(
        ((profile.policy.codec.min_degree as u64) << 32) | profile.policy.codec.max_degree as u64,
    );
    seed ^= mix64(
        ((profile.policy.codec.solver_candidate_limit as u64) << 48)
            | ((profile.policy.structure as u64) << 16)
            | profile.policy.solver as u64,
    );
    mix64(seed)
}

pub fn build_peel_solve_plan(
    profile: &SeedProfile,
    overhead_rows: u32,
    salt: u64,
) -> PeelSolvePlan {
    let row_count = profile.block_count as u64 + overhead_rows as u64;
    if row_count > K_MAX_PEEL_MATRIX_ROWS as u64 {
        return PeelSolvePlan {
            profile: profile.clone(),
            row_count: 0,
            matrix_seed: matrix_seed_from_profile(profile, 0, salt),
            rows: Vec::new(),
            evaluation: PeelEvaluation {
                rows: 0,
                columns: profile.block_count,
                residual_rows: 0,
                residual_columns: profile.block_count,
                matrix_refs: 0,
                matrix_xors: 0,
                solve_dense_xors: u64::MAX,
                total_xor_cost: u64::MAX,
            },
        };
    }
    let row_count = row_count as u32;
    let matrix_seed = matrix_seed_from_profile(profile, row_count, salt);
    let codec: &PeelingCodec = &profile.policy.codec;
    let rows = generate_peel_matrix_rows(codec, profile.block_count, row_count, matrix_seed);
    let evaluation = evaluate_peeling_rows(codec, profile.block_count, &rows);
    PeelSolvePlan {
        profile: profile.clone(),
        row_count,
        matrix_seed,
        rows,
        evaluation,
    }
}

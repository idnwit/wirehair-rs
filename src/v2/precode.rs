//! Port of codec/WirehairV2Precode.{h,cpp}

use crate::gf256;
use crate::tools::{self, Pcgrandom};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeavyCoefficientFamily {
    PeriodicCauchy = 0,
    HashedNonzero = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DenseAnchorLayout {
    Disabled = 0,
    Two07 = 1,
    Four0369 = 2,
}

#[derive(Clone, Copy, Debug)]
pub struct PrecodeParams {
    pub block_count: u32,
    pub staircase: u32,
    pub dense_rows: u32,
    pub heavy_rows: u32,
    pub source_hits: u32,
    pub dense_identity_corner: bool,
    pub heavy_family: HeavyCoefficientFamily,
    pub dense_anchors: DenseAnchorLayout,
    pub seed: u64,
}

impl Default for PrecodeParams {
    fn default() -> Self {
        Self {
            block_count: 0,
            staircase: 0,
            dense_rows: 0,
            heavy_rows: 0,
            source_hits: 0,
            dense_identity_corner: false,
            heavy_family: HeavyCoefficientFamily::PeriodicCauchy,
            dense_anchors: DenseAnchorLayout::Disabled,
            seed: 0,
        }
    }
}

fn certified_source_hits(block_count: u32) -> u32 {
    if block_count >= 10000 {
        3
    } else {
        2
    }
}

pub fn make_certified_params(block_count: u32, seed: u64) -> PrecodeParams {
    let mut params = PrecodeParams::default();
    params.block_count = block_count;
    params.staircase = if (2..=64000).contains(&block_count) {
        tools::get_dense_count(block_count) as u32
    } else {
        0
    };
    params.dense_rows = 12;
    params.heavy_rows = 12;
    params.source_hits = certified_source_hits(block_count);
    params.dense_identity_corner = false;
    params.dense_anchors = DenseAnchorLayout::Disabled;
    params.seed = seed;
    params
}

#[derive(Clone, Debug, Default)]
pub struct PrecodeSystem {
    pub params: PrecodeParams,
    pub staircase_rows: Vec<Vec<u32>>,
    pub dense_basis_row_columns: Vec<Vec<u32>>,
}

pub fn has_valid_precode_system_shape(system: &PrecodeSystem) -> bool {
    validate_precode_params(&system.params)
        && system.staircase_rows.len() as u32 == system.params.staircase
        && system.dense_basis_row_columns.len() as u32 == system.params.dense_rows
}

fn validate_precode_params(params: &PrecodeParams) -> bool {
    let binary_span = params.block_count as u64 + params.staircase as u64 + params.dense_rows as u64;
    let total_span = binary_span + params.heavy_rows as u64;

    if params.block_count < 2
        || params.block_count > 64000
        || params.staircase == 0
        || params.source_hits == 0
        || params.source_hits > 8
        || params.dense_rows > 64
        || params.heavy_rows > 128
        || (params.heavy_family != HeavyCoefficientFamily::PeriodicCauchy
            && params.heavy_family != HeavyCoefficientFamily::HashedNonzero)
        || !matches!(
            params.dense_anchors,
            DenseAnchorLayout::Disabled | DenseAnchorLayout::Two07 | DenseAnchorLayout::Four0369
        )
        || binary_span > u16::MAX as u64
        || total_span > u16::MAX as u64
    {
        return false;
    }

    let known_span = params.block_count as u64 + params.staircase as u64;
    if params.dense_anchors != DenseAnchorLayout::Disabled {
        if params.dense_rows != 12
            || params.heavy_rows != 12
            || params.dense_identity_corner
            || params.heavy_family != HeavyCoefficientFamily::PeriodicCauchy
        {
            return false;
        }
        if params.dense_anchors != DenseAnchorLayout::Two07
            || params.staircase != tools::get_dense_count(params.block_count) as u32
            || params.source_hits != certified_source_hits(params.block_count)
        {
            return false;
        }
    }
    !params.dense_identity_corner || known_span >= 2 * (params.dense_rows as u64 >> 1)
}

fn uniform_below(prng: &mut Pcgrandom, bound: u32) -> u32 {
    if bound <= 1 {
        return 0;
    }
    let threshold = (0u32.wrapping_sub(bound)) % bound;
    loop {
        let x = prng.next();
        let m = (x as u64) * (bound as u64);
        if (m as u32) >= threshold {
            return (m >> 32) as u32;
        }
    }
}

fn unbiased_shuffle_deck(prng: &mut Pcgrandom, deck: &mut [u16]) {
    let count = deck.len() as u32;
    deck[0] = 0;
    for ii in 1..count {
        let jj = uniform_below(prng, ii);
        deck[ii as usize] = deck[jj as usize];
        deck[jj as usize] = ii as u16;
    }
}

fn is_strictly_increasing_below(row: &[u32], limit: u64) -> bool {
    let mut previous = 0u32;
    let mut have_previous = false;
    for &column in row {
        if column as u64 >= limit || (have_previous && column <= previous) {
            return false;
        }
        previous = column;
        have_previous = true;
    }
    true
}

fn is_additional_dense_anchor(layout: DenseAnchorLayout, row_index: u32) -> bool {
    match layout {
        DenseAnchorLayout::Disabled => false,
        DenseAnchorLayout::Two07 => row_index == 7,
        DenseAnchorLayout::Four0369 => row_index == 3 || row_index == 6 || row_index == 9,
    }
}

/// Returns true on success; `out` holds the built system.
pub fn build_precode_system(params: &PrecodeParams, out: &mut PrecodeSystem) -> bool {
    let k = params.block_count;
    let s = params.staircase;
    let d2 = params.dense_rows;
    let n1 = params.source_hits;
    if !validate_precode_params(params) {
        return false;
    }
    let span_wide = k as u64 + s as u64 + d2 as u64;
    let span = span_wide as u32;

    out.params = *params;
    out.staircase_rows = vec![Vec::new(); s as usize];
    out.dense_basis_row_columns = vec![Vec::new(); d2 as usize];

    let mut prng = Pcgrandom::default();
    prng.seed(params.seed, k as u64);

    // --- Staircase rows ---
    {
        let hits = n1.min(s);
        let mean = (k * hits) / s;
        let mut slack = if mean == 0 { 0u32 } else { 2u32 };
        while slack * slack < 4 * mean {
            slack += 1;
        }
        let expected = mean + slack + 3;
        for row in out.staircase_rows.iter_mut() {
            row.reserve(expected as usize);
        }
    }

    {
        let mut picks = [0u32; 8];
        let hits = n1.min(s);
        for c in 0..k {
            for hit in 0..hits {
                let p = loop {
                    let p = uniform_below(&mut prng, s);
                    let collide = picks[..hit as usize].contains(&p);
                    if !collide {
                        break p;
                    }
                };
                picks[hit as usize] = p;
                out.staircase_rows[p as usize].push(c);
            }
        }
    }

    for j in 0..s {
        if j > 0 {
            out.staircase_rows[j as usize].push(k + j - 1);
        }
        out.staircase_rows[j as usize].push(k + j);
    }

    // --- Shuffle-2 dense rows ---
    if d2 > 0 {
        let deck_span = if params.dense_identity_corner { k + s } else { span };
        let set_count = (deck_span + 1) >> 1;
        let mut deck = vec![0u16; deck_span as usize];
        let mut anchor_flags = vec![0u8; deck_span as usize];

        let mut anchor_rows = [0u32; 4];
        let mut anchor_bits = [0u8; 4];
        let mut anchor_count = 0u32;
        let mut row_i = 0u32;

        // mark_anchor closure emulation: mark flags, record row, reserve.
        macro_rules! mark_anchor {
            () => {{
                let anchor_bit = (1u8 << anchor_count) as u8;
                for i in 0..set_count as usize {
                    let col = deck[i] as usize;
                    anchor_flags[col] |= anchor_bit;
                }
                anchor_rows[anchor_count as usize] = row_i;
                anchor_bits[anchor_count as usize] = anchor_bit;
                out.dense_basis_row_columns[row_i as usize].reserve((set_count + 1) as usize);
                anchor_count += 1;
                row_i += 1;
            }};
        }

        macro_rules! emit_delta {
            ($first:expr, $second:expr) => {{
                let cols = &mut out.dense_basis_row_columns[row_i as usize];
                cols.reserve(if params.dense_identity_corner { 4 } else { 2 });
                cols.push($first);
                cols.push($second);
                if params.dense_identity_corner {
                    cols.push(k + s + row_i - 1);
                    cols.push(k + s + row_i);
                }
                cols.sort_unstable();
                row_i += 1;
            }};
        }

        unbiased_shuffle_deck(&mut prng, &mut deck);
        mark_anchor!();

        if params.dense_anchors != DenseAnchorLayout::Disabled {
            unbiased_shuffle_deck(&mut prng, &mut deck);
            let mut flip_index = 0u32;
            while row_i < d2 {
                if is_additional_dense_anchor(params.dense_anchors, row_i) {
                    unbiased_shuffle_deck(&mut prng, &mut deck);
                    flip_index = 0;
                    mark_anchor!();
                    continue;
                }
                emit_delta!(deck[flip_index as usize] as u32, deck[(set_count + flip_index) as usize] as u32);
                flip_index += 1;
            }
        } else {
            let halves = [d2 >> 1, (d2 >> 1) + (d2 & 1) - 1];
            for half in 0..2u32 {
                unbiased_shuffle_deck(&mut prng, &mut deck);
                for ii in 0..halves[half as usize] {
                    emit_delta!(deck[ii as usize] as u32, deck[(set_count + ii) as usize] as u32);
                }
            }
        }

        // Populate anchor rows in one ordered pass.
        for col in 0..deck_span as usize {
            let flags = anchor_flags[col];
            for anchor in 0..anchor_count as usize {
                if flags & anchor_bits[anchor] != 0 {
                    out.dense_basis_row_columns[anchor_rows[anchor] as usize].push(col as u32);
                }
            }
        }
        if params.dense_identity_corner {
            for anchor in 0..anchor_count as usize {
                let row = anchor_rows[anchor] as usize;
                out.dense_basis_row_columns[row].push(k + s + row as u32);
            }
        }
    }

    validate_precode_system(out)
}

pub fn validate_precode_system(system: &PrecodeSystem) -> bool {
    let params = &system.params;
    let k = params.block_count;
    let s = params.staircase;
    let d2 = params.dense_rows;
    let binary_span = k as u64 + s as u64 + d2 as u64;

    if !has_valid_precode_system_shape(system) {
        return false;
    }

    let staircase_end = k + s;
    let mut source_hits = vec![0u8; k as usize];
    for row_index in 0..s {
        let row = &system.staircase_rows[row_index as usize];
        if !is_strictly_increasing_below(row, staircase_end as u64) {
            return false;
        }
        let own = k + row_index;
        let link = own.wrapping_sub(1);
        let mut have_own = false;
        let mut have_link = row_index == 0;
        for &column in row {
            if column < k {
                if source_hits[column as usize] == u8::MAX {
                    return false;
                }
                source_hits[column as usize] += 1;
            } else if column == own {
                have_own = true;
            } else if row_index > 0 && column == link {
                have_link = true;
            } else {
                return false;
            }
        }
        if !have_own || !have_link {
            return false;
        }
    }
    let expected_hits = params.source_hits.min(s) as u8;
    for column in 0..k as usize {
        if source_hits[column] != expected_hits {
            return false;
        }
    }

    if d2 == 0 {
        return true;
    }

    let known_span = staircase_end;
    let first_expected = if params.dense_identity_corner {
        ((known_span + 1) / 2) as usize
    } else {
        ((binary_span + 1) / 2) as usize
    };
    for row_index in 0..d2 {
        let basis = &system.dense_basis_row_columns[row_index as usize];
        if !is_strictly_increasing_below(basis, binary_span) {
            return false;
        }

        let mut known_count = 0usize;
        let mut dense_count = 0usize;
        let mut have_previous = false;
        let mut have_current = false;
        for &column in basis {
            if column < known_span {
                known_count += 1;
            } else {
                dense_count += 1;
                have_previous = have_previous
                    || (row_index > 0 && column == known_span + row_index - 1);
                have_current = have_current || column == known_span + row_index;
            }
        }
        let is_anchor = row_index == 0 || is_additional_dense_anchor(params.dense_anchors, row_index);
        if is_anchor {
            if params.dense_identity_corner {
                if known_count != first_expected || dense_count != 1 || !have_current {
                    return false;
                }
            } else if basis.len() != first_expected {
                return false;
            }
        } else {
            let expected_basis_size = if params.dense_identity_corner { 4 } else { 2 };
            if basis.len() != expected_basis_size {
                return false;
            }
            if params.dense_identity_corner
                && (known_count != 2 || dense_count != 2 || !have_previous || !have_current)
            {
                return false;
            }
        }
    }
    true
}

pub fn heavy_coefficient(heavy_row: u32, ge_column: u32, heavy_rows: u32) -> u8 {
    let x = heavy_rows + (ge_column % (256 - heavy_rows));
    let y = heavy_row;
    gf256::inv((x ^ y) as u8)
}

pub fn heavy_coefficient_for_params(params: &PrecodeParams, heavy_row: u32, ge_column: u32) -> u8 {
    if params.heavy_family == HeavyCoefficientFamily::PeriodicCauchy {
        return heavy_coefficient(heavy_row, ge_column, params.heavy_rows);
    }

    let mut x = params.seed
        ^ (ge_column as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (heavy_row as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ 0x6865_6176_7968_6173;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let coefficient = x as u8;
    if coefficient != 0 { coefficient } else { 1 }
}

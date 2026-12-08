//! Port of codec/WirehairV2Peel.{h,cpp}

use std::collections::VecDeque;

use super::policy::{DegreeFamily, PeelingCodec, PeelSolver};
use crate::tools::generate_peel_row_weight;

pub const K_MAX_PEEL_MATRIX_ROWS: u32 = 65536;
pub const K_RECOVERY_ROW_CONTRACT_VERSION: u32 = 3;

const K_SOURCE_ROW_STREAM_SALT: u64 = 0x7632_726f_7773_7263;
const K_MIX_ROW_STREAM_SALT: u64 = 0x7632_726f_776d_6978;

#[derive(Clone, Copy, Debug, Default)]
pub struct RecoveryRowGenerationStats {
    pub contract_version: u32,
    pub seek_work: u64,
    pub source_random_draws: u64,
    pub mix_random_draws: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PeelEvaluation {
    pub rows: u32,
    pub columns: u32,
    pub residual_rows: u32,
    pub residual_columns: u32,
    pub matrix_refs: u64,
    pub matrix_xors: u64,
    pub solve_dense_xors: u64,
    pub total_xor_cost: u64,
}

//------------------------------------------------------------------------------
// RNG (Rng in WirehairV2Peel.cpp)

#[derive(Clone)]
pub struct Rng {
    state: u64,
    draws: Option<*mut u64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed, draws: None }
    }

    pub fn with_draws(seed: u64, draws: *mut u64) -> Self {
        Rng { state: seed, draws: Some(draws) }
    }

    pub fn next(&mut self) -> u64 {
        if let Some(d) = self.draws {
            unsafe { *d += 1 }
        }
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn u32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }

    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn row_stream_seed(seed: u64, row_index: u32, salt: u64) -> u64 {
    let keyed_index = (row_index as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
    mix64(seed ^ salt ^ keyed_index)
}

//------------------------------------------------------------------------------
// Degree sampling

fn clamp_degree(degree: u32, block_count: u32) -> u32 {
    degree.max(1).min(block_count)
}

fn lt_weight(degree: u32, block_count: u32) -> f64 {
    if degree <= 1 {
        1.0 / block_count as f64
    } else {
        1.0 / (degree as f64 * (degree - 1) as f64)
    }
}

fn robust_soliton_weight(degree: u32, block_count: u32, c: f64, delta: f64) -> f64 {
    let c = if c <= 0.0 { 0.01 } else { c };
    let delta = if delta <= 0.0 || delta >= 1.0 { 0.50 } else { delta };
    let n = block_count as f64;
    let mut r = c * (n / delta).ln() * n.sqrt();
    if r < 1.0 {
        r = 1.0;
    }
    let mut spike = (n / r).floor() as u32;
    if spike < 1 {
        spike = 1;
    }
    if spike > block_count {
        spike = block_count;
    }
    let tau = if degree < spike {
        r / (degree as f64 * n)
    } else if degree == spike {
        r * (r / delta).ln() / n
    } else {
        0.0
    };
    lt_weight(degree, block_count) + tau
}

fn degree_weight(codec: &PeelingCodec, degree: u32, block_count: u32) -> f64 {
    match codec.family {
        DegreeFamily::Lt => lt_weight(degree, block_count),
        DegreeFamily::RobustD1D2 => {
            let mut w = lt_weight(degree, block_count);
            if degree == 1 {
                w += codec.degree1_mass;
            } else if degree == 2 {
                w += codec.degree2_mass;
            }
            w
        }
        DegreeFamily::RobustSoliton => {
            robust_soliton_weight(degree, block_count, codec.robust_c, codec.robust_delta)
        }
    }
}

struct DegreeSampler {
    min_degree: u32,
    max_degree: u32,
    block_count: u32,
    use_wirehair: bool,
    total: f64,
    cumulative: Vec<f64>,
}

impl DegreeSampler {
    fn new(codec: &PeelingCodec, block_count: u32) -> Self {
        let min_degree = clamp_degree(codec.min_degree as u32, block_count);
        let max_degree = clamp_degree(codec.max_degree as u32, block_count);
        let mut total = 0.0;
        let mut cumulative = Vec::new();
        let mut d = min_degree;
        while d <= max_degree {
            total += degree_weight(codec, d, block_count);
            cumulative.push(total);
            d += 1;
        }
        if total <= 0.0 {
            cumulative.clear();
        }
        DegreeSampler {
            min_degree,
            max_degree,
            block_count,
            use_wirehair: codec.use_wirehair_row_distribution,
            total,
            cumulative,
        }
    }

    fn sample(&self, rng: &mut Rng) -> u32 {
        if self.use_wirehair {
            let degree = generate_peel_row_weight(rng.u32(), self.block_count as u16) as u32;
            let mut max_degree = self.block_count / 2;
            if max_degree < 1 {
                max_degree = 1;
            }
            let degree = if degree > max_degree { max_degree } else { degree };
            return clamp_degree(degree, self.block_count);
        }
        if self.cumulative.is_empty() {
            return self.min_degree;
        }
        let target = rng.unit() * self.total;
        for (i, &c) in self.cumulative.iter().enumerate() {
            if target <= c {
                return self.min_degree + i as u32;
            }
        }
        self.max_degree
    }
}

//------------------------------------------------------------------------------
// Row drawing

fn random_row_columns(block_count: u32, degree: u32, rng: &mut Rng) -> Vec<u16> {
    let degree = clamp_degree(degree, block_count);
    let mut row: Vec<u16> = Vec::with_capacity(degree as usize);

    if degree * 4 >= block_count {
        let mut deck: Vec<u16> = (0..block_count as u16).collect();
        for i in 0..degree {
            let j = i + rng.u32() % (block_count - i);
            deck.swap(j as usize, i as usize);
            row.push(deck[i as usize]);
        }
        return row;
    }

    while row.len() < degree as usize {
        let column = (rng.u32() % block_count) as u16;
        if !row.contains(&column) {
            row.push(column);
        }
    }
    row
}

fn add_distinct_offset_columns(
    row: &mut Vec<u32>,
    offset: u32,
    column_count: u32,
    count: u32,
    rng: &mut Rng,
) {
    if column_count == 0 || count == 0 {
        return;
    }
    let count = count.min(column_count);
    if count >= (column_count + 3) / 4 {
        let mut deck: Vec<u32> = (0..column_count).map(|i| offset + i).collect();
        for i in 0..count {
            let j = i + rng.u32() % (column_count - i);
            deck.swap(j as usize, i as usize);
            row.push(deck[i as usize]);
        }
        return;
    }
    let start_size = row.len();
    while row.len() - start_size < count as usize {
        let column = offset + rng.u32() % column_count;
        if !row[start_size..].contains(&column) {
            row.push(column);
        }
    }
}

fn draw_peel_row(degrees: &DegreeSampler, block_count: u32, rng: &mut Rng) -> Vec<u16> {
    let degree = degrees.sample(rng);
    random_row_columns(block_count, degree, rng)
}

fn draw_recovery_row(
    degrees: &DegreeSampler,
    source_count: u32,
    precode_count: u32,
    mix_count: u32,
    source_rng: &mut Rng,
    mix_rng: &mut Rng,
) -> Vec<u32> {
    let source_columns = draw_peel_row(degrees, source_count, source_rng);
    let mut row: Vec<u32> = source_columns.iter().map(|&c| c as u32).collect();
    row.reserve(source_columns.len() + mix_count.min(precode_count) as usize);
    add_distinct_offset_columns(&mut row, source_count, precode_count, mix_count, mix_rng);
    row
}

//------------------------------------------------------------------------------
// Public generators

pub fn generate_peel_matrix_rows(
    codec: &PeelingCodec,
    block_count: u32,
    row_count: u32,
    seed: u64,
) -> Vec<Vec<u16>> {
    if block_count == 0 || block_count > u16::MAX as u32 || row_count > K_MAX_PEEL_MATRIX_ROWS {
        return Vec::new();
    }
    let degrees = DegreeSampler::new(codec, block_count);
    let mut rows = Vec::with_capacity(row_count as usize);
    for r in 0..row_count {
        let mut rng = Rng::new(row_stream_seed(seed, r, K_SOURCE_ROW_STREAM_SALT));
        rows.push(draw_peel_row(&degrees, block_count, &mut rng));
    }
    rows
}

pub fn generate_peel_matrix_row(
    codec: &PeelingCodec,
    block_count: u32,
    row_index: u32,
    seed: u64,
) -> Vec<u16> {
    if block_count == 0 || block_count > u16::MAX as u32 {
        return Vec::new();
    }
    let degrees = DegreeSampler::new(codec, block_count);
    let mut rng = Rng::new(row_stream_seed(seed, row_index, K_SOURCE_ROW_STREAM_SALT));
    draw_peel_row(&degrees, block_count, &mut rng)
}

pub fn generate_recovery_matrix_rows(
    codec: &PeelingCodec,
    source_count: u32,
    precode_count: u32,
    row_count: u32,
    mix_count: u32,
    seed: u64,
) -> Vec<Vec<u32>> {
    if source_count == 0
        || source_count > u16::MAX as u32
        || row_count > K_MAX_PEEL_MATRIX_ROWS
        || precode_count > u16::MAX as u32 - source_count
    {
        return Vec::new();
    }
    let degrees = DegreeSampler::new(codec, source_count);
    let mut rows = Vec::with_capacity(row_count as usize);
    for r in 0..row_count {
        let mut source_rng = Rng::new(row_stream_seed(seed, r, K_SOURCE_ROW_STREAM_SALT));
        let mut mix_rng = Rng::new(row_stream_seed(seed, r, K_MIX_ROW_STREAM_SALT));
        rows.push(draw_recovery_row(
            &degrees, source_count, precode_count, mix_count, &mut source_rng, &mut mix_rng,
        ));
    }
    rows
}

pub fn generate_recovery_matrix_row(
    codec: &PeelingCodec,
    source_count: u32,
    precode_count: u32,
    row_index: u32,
    mix_count: u32,
    seed: u64,
    stats: Option<&mut RecoveryRowGenerationStats>,
) -> Vec<u32> {
    let mut local = RecoveryRowGenerationStats::default();
    let generation = stats.unwrap_or(&mut local);
    *generation = RecoveryRowGenerationStats { contract_version: K_RECOVERY_ROW_CONTRACT_VERSION, ..Default::default() };

    if source_count == 0
        || source_count > u16::MAX as u32
        || precode_count > u16::MAX as u32 - source_count
    {
        return Vec::new();
    }

    generation.seek_work = 2;
    // Draw counters: use raw pointers into stats fields via with_draws.
    // Simpler: wrap counters in a small struct passed by pointer.
    let mut src_draws = 0u64;
    let mut mix_draws = 0u64;
    {
        let mut source_rng = Rng::with_draws(
            row_stream_seed(seed, row_index, K_SOURCE_ROW_STREAM_SALT),
            &mut src_draws,
        );
        let mut mix_rng = Rng::with_draws(
            row_stream_seed(seed, row_index, K_MIX_ROW_STREAM_SALT),
            &mut mix_draws,
        );
        let degrees = DegreeSampler::new(codec, source_count);
        let row = draw_recovery_row(
            &degrees, source_count, precode_count, mix_count, &mut source_rng, &mut mix_rng,
        );
        generation.source_random_draws = src_draws;
        generation.mix_random_draws = mix_draws;
        return row;
    }
}

//------------------------------------------------------------------------------
// Peel solver evaluation

const NONE: u16 = u16::MAX;

struct RowState {
    columns: Vec<u16>,
    live: u16,
    solved: bool,
    deferred: bool,
}

#[derive(Default)]
struct ColumnState {
    rows: Vec<u16>,
    weight2_refs: u32,
    todo: bool,
}

#[derive(Clone, Copy, Default)]
struct ColumnCandidate {
    column: u16,
    refs_: u32,
    live_refs: u32,
    degree2_refs: u32,
    weight2_refs: u32,
    lookahead: u32,
    fill: u32,
}

struct PeelSolverState<'a> {
    codec: &'a PeelingCodec,
    block_count: u32,
    rows: Vec<RowState>,
    columns: Vec<ColumnState>,
    queue: VecDeque<u16>,
    todo_columns: u32,
    residual_rows: u32,
    residual_columns: u32,
    matrix_refs: u64,
    matrix_xors: u64,
}

impl<'a> PeelSolverState<'a> {
    fn new(codec: &'a PeelingCodec, block_count: u32, input_rows: &[Vec<u16>]) -> Self {
        let mut st = PeelSolverState {
            codec,
            block_count,
            rows: Vec::with_capacity(input_rows.len()),
            columns: (0..block_count)
                .map(|_| ColumnState { rows: Vec::new(), weight2_refs: 0, todo: true })
                .collect(),
            queue: VecDeque::new(),
            todo_columns: 0,
            residual_rows: 0,
            residual_columns: 0,
            matrix_refs: 0,
            matrix_xors: 0,
        };
        st.todo_columns = block_count;
        for (r, cols) in input_rows.iter().enumerate() {
            let row = RowState {
                columns: cols.clone(),
                live: cols.len() as u16,
                solved: false,
                deferred: false,
            };
            for &c in cols {
                st.columns[c as usize].rows.push(r as u16);
            }
            if row.live == 0 {
                st.mark_deferred_row(r as u16);
            } else if row.live == 1 {
                st.queue.push_back(r as u16);
            } else if row.live == 2 {
                st.increment_weight2_refs(r as u16);
            }
            st.rows.push(row);
        }
        st
    }

    fn run(&mut self) -> PeelEvaluation {
        while self.todo_columns > 0 {
            self.process_singletons();
            if self.todo_columns == 0 {
                break;
            }
            let column = self.select_inactivation_column();
            if column as u32 >= self.block_count || !self.columns[column as usize].todo {
                break;
            }
            self.residual_columns += 1;
            self.remove_column(column);
        }
        let solve_dense_xors = self.residual_columns as u64
            * self.residual_columns.max(self.residual_rows) as u64;
        PeelEvaluation {
            rows: self.rows.len() as u32,
            columns: self.block_count,
            residual_rows: self.residual_rows,
            residual_columns: self.residual_columns,
            matrix_refs: self.matrix_refs,
            matrix_xors: self.matrix_xors,
            solve_dense_xors,
            total_xor_cost: self.matrix_xors + solve_dense_xors
                + self.residual_columns as u64 * self.block_count as u64,
        }
    }

    fn set_matrix_work(&mut self, refs_: u64, xors: u64) {
        self.matrix_refs = refs_;
        self.matrix_xors = xors;
    }

    fn process_singletons(&mut self) {
        while let Some(row_i) = self.queue.pop_front() {
            if row_i as usize >= self.rows.len() {
                continue;
            }
            let r = &self.rows[row_i as usize];
            if r.live != 1 || r.solved || r.deferred {
                continue;
            }
            let column = self.only_live_column(row_i);
            if (column as u32) < self.block_count && self.columns[column as usize].todo {
                self.rows[row_i as usize].solved = true;
                self.remove_column(column);
            } else {
                self.mark_deferred_row(row_i);
            }
        }
    }

    fn only_live_column(&self, row_i: u16) -> u16 {
        for &c in &self.rows[row_i as usize].columns {
            if self.columns[c as usize].todo {
                return c;
            }
        }
        NONE
    }

    fn remove_column(&mut self, column: u16) {
        self.columns[column as usize].todo = false;
        self.todo_columns -= 1;
        let row_ids: Vec<u16> = self.columns[column as usize].rows.clone();
        for row_i in row_ids {
            let (live, deferred) = {
                let row = &self.rows[row_i as usize];
                (row.live, row.deferred)
            };
            if live == 0 || deferred {
                continue;
            }
            let row = &mut self.rows[row_i as usize];
            row.live -= 1;
            let new_live = row.live;
            if new_live == 0 {
                self.mark_deferred_row(row_i);
            } else if new_live == 1 {
                self.queue.push_back(row_i);
            } else if new_live == 2 {
                self.increment_weight2_refs(row_i);
            }
        }
    }

    fn scan_todo_columns(&self, row: &RowState, out: &mut [u16; 2]) -> usize {
        let mut count = 0usize;
        for &c in &row.columns {
            if self.columns[c as usize].todo {
                if count < 2 {
                    out[count] = c;
                }
                count += 1;
            }
        }
        count
    }

    fn increment_weight2_refs(&mut self, row_i: u16) {
        let mut live = [NONE, NONE];
        let count = {
            let row = &self.rows[row_i as usize];
            self.scan_todo_columns(row, &mut live)
        };
        if count != 2 {
            return;
        }
        self.columns[live[0] as usize].weight2_refs += 1;
        self.columns[live[1] as usize].weight2_refs += 1;
    }

    fn mark_deferred_row(&mut self, row_i: u16) {
        let row = &mut self.rows[row_i as usize];
        if !row.solved && !row.deferred {
            row.live = 0;
            row.deferred = true;
            self.residual_rows += 1;
        }
    }

    fn select_inactivation_column(&self) -> u16 {
        if self.codec.solver == PeelSolver::RqccLowref {
            self.select_rqcc_lowref_column()
        } else {
            self.select_ks_boundary_topk_column(self.codec.solver_candidate_limit)
        }
    }

    fn lowref_better(a: &ColumnCandidate, b: &ColumnCandidate) -> bool {
        if a.refs_ != b.refs_ {
            return a.refs_ < b.refs_;
        }
        if a.weight2_refs != b.weight2_refs {
            return a.weight2_refs > b.weight2_refs;
        }
        a.column > b.column
    }

    fn default_better(a: &ColumnCandidate, b: &ColumnCandidate) -> bool {
        if a.weight2_refs != b.weight2_refs {
            return a.weight2_refs > b.weight2_refs;
        }
        if a.refs_ != b.refs_ {
            return a.refs_ > b.refs_;
        }
        a.column > b.column
    }

    fn boundary_better(a: &ColumnCandidate, b: &ColumnCandidate) -> bool {
        let a_boundary = a.live_refs.saturating_sub(a.degree2_refs);
        let b_boundary = b.live_refs.saturating_sub(b.degree2_refs);
        if a_boundary != b_boundary {
            return a_boundary > b_boundary;
        }
        if a.degree2_refs != b.degree2_refs {
            return a.degree2_refs > b.degree2_refs;
        }
        if a.lookahead != b.lookahead {
            return a.lookahead > b.lookahead;
        }
        if a.fill != b.fill {
            return a.fill < b.fill;
        }
        a.column > b.column
    }

    fn measure_candidate(&self, column: u16) -> ColumnCandidate {
        let mut cand = ColumnCandidate {
            column,
            refs_: self.columns[column as usize].rows.len() as u32,
            weight2_refs: self.columns[column as usize].weight2_refs,
            ..Default::default()
        };
        let row_ids = self.columns[column as usize].rows.clone();
        for row_i in row_ids {
            let row = &self.rows[row_i as usize];
            if row.live == 0 || row.deferred {
                continue;
            }
            cand.live_refs += 1;
            if row.live > 1 {
                cand.fill += (row.live - 1) as u32;
            }
            if row.live == 2 {
                let mut live = [NONE, NONE];
                let count = self.scan_todo_columns(row, &mut live);
                if count != 2 {
                    continue;
                }
                let partner = if live[0] == column {
                    live[1]
                } else if live[1] == column {
                    live[0]
                } else {
                    continue;
                };
                cand.degree2_refs += 1;
                cand.lookahead += self.columns[partner as usize].weight2_refs;
            }
        }
        cand
    }

    fn select_lowref_fallback_column(&self) -> u16 {
        let mut best: Option<ColumnCandidate> = None;
        for c in 0..self.block_count {
            if !self.columns[c as usize].todo {
                continue;
            }
            let cand = self.measure_candidate(c as u16);
            if best.map_or(true, |b| Self::lowref_better(&cand, &b)) {
                best = Some(cand);
            }
        }
        best.map(|b| b.column).unwrap_or(NONE)
    }

    fn select_min_row_lowref_column(&self) -> u16 {
        let mut best_row = NONE;
        let mut best_live = u16::MAX;
        for (r, row) in self.rows.iter().enumerate() {
            if row.live <= 1 || row.deferred || row.live >= best_live {
                continue;
            }
            best_row = r as u16;
            best_live = row.live;
        }
        if best_row == NONE {
            return self.select_lowref_fallback_column();
        }
        let cols = self.rows[best_row as usize].columns.clone();
        let mut best: Option<ColumnCandidate> = None;
        for &column in &cols {
            if !self.columns[column as usize].todo {
                continue;
            }
            let cand = self.measure_candidate(column);
            if best.map_or(true, |b| Self::lowref_better(&cand, &b)) {
                best = Some(cand);
            }
        }
        best.map(|b| b.column).unwrap_or_else(|| self.select_lowref_fallback_column())
    }

    fn find_root(parent: &mut [u16], mut column: u16) -> u16 {
        while parent[column as usize] != column {
            parent[column as usize] = parent[parent[column as usize] as usize];
            column = parent[column as usize];
        }
        column
    }

    fn union_roots(parent: &mut [u16], size: &mut [u32], a: u16, b: u16) {
        let mut ra = Self::find_root(parent, a);
        let mut rb = Self::find_root(parent, b);
        if ra == rb {
            return;
        }
        if size[ra as usize] < size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        parent[rb as usize] = ra;
        size[ra as usize] += size[rb as usize];
    }

    fn collect_largest_degree2_component_columns(&self) -> Vec<u16> {
        let bc = self.block_count as usize;
        let mut parent: Vec<u16> = (0..bc as u16).collect();
        let mut size = vec![0u32; bc];
        let mut active = vec![false; bc];
        let mut active_columns: Vec<u16> = Vec::new();

        macro_rules! activate {
            ($c:expr) => {{
                let c = $c as usize;
                if !active[c] {
                    active[c] = true;
                    parent[c] = c as u16;
                    size[c] = 1;
                    active_columns.push(c as u16);
                }
            }};
        }

        for row in &self.rows {
            if row.live != 2 || row.deferred {
                continue;
            }
            let mut live = [NONE, NONE];
            let count = self.scan_todo_columns(row, &mut live);
            if count == 2 {
                activate!(live[0]);
                activate!(live[1]);
                Self::union_roots(&mut parent, &mut size, live[0], live[1]);
            }
        }

        let mut best_root = NONE;
        let mut best_size = 0u32;
        for &column in &active_columns {
            let root = Self::find_root(&mut parent, column);
            if size[root as usize] > best_size {
                best_size = size[root as usize];
                best_root = root;
            }
        }
        let mut candidates: Vec<u16> = Vec::new();
        if best_root == NONE {
            return candidates;
        }
        let mut seen = vec![false; bc];
        for row in &self.rows {
            if row.live != 2 || row.deferred {
                continue;
            }
            let mut live = [NONE, NONE];
            let count = self.scan_todo_columns(row, &mut live);
            if count != 2 || Self::find_root(&mut parent, live[0]) != best_root {
                continue;
            }
            for &c in &[live[0], live[1]] {
                if c != NONE && self.columns[c as usize].todo && !seen[c as usize] {
                    seen[c as usize] = true;
                    candidates.push(c);
                }
            }
        }
        candidates
    }

    fn select_rqcc_lowref_column(&self) -> u16 {
        let columns = self.collect_largest_degree2_component_columns();
        if columns.is_empty() {
            return self.select_lowref_fallback_column();
        }
        let mut best: Option<ColumnCandidate> = None;
        for &column in &columns {
            let cand = self.measure_candidate(column);
            if best.map_or(true, |b| Self::lowref_better(&cand, &b)) {
                best = Some(cand);
            }
        }
        best.map(|b| b.column).unwrap_or_else(|| self.select_lowref_fallback_column())
    }

    fn select_ks_boundary_topk_column(&self, mut top_k: u16) -> u16 {
        let columns = self.collect_largest_degree2_component_columns();
        if columns.is_empty() {
            return self.select_min_row_lowref_column();
        }
        let mut candidates: Vec<ColumnCandidate> =
            columns.iter().map(|&c| self.measure_candidate(c)).collect();
        if top_k == 0 || top_k as usize > candidates.len() {
            top_k = candidates.len() as u16;
        }
        if (top_k as usize) < candidates.len() {
            candidates.sort_by(|a, b| {
                if Self::default_better(a, b) {
                    std::cmp::Ordering::Less
                } else if Self::default_better(b, a) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            candidates.truncate(top_k as usize);
        }
        let mut best: Option<ColumnCandidate> = None;
        for cand in &candidates {
            if best.map_or(true, |b| Self::boundary_better(cand, &b)) {
                best = Some(*cand);
            }
        }
        best.map(|b| b.column).unwrap_or_else(|| self.select_min_row_lowref_column())
    }
}

fn invalid_peel_evaluation(rows: u32, columns: u32) -> PeelEvaluation {
    PeelEvaluation {
        rows,
        columns,
        residual_rows: rows,
        residual_columns: columns,
        matrix_refs: 0,
        matrix_xors: 0,
        solve_dense_xors: u64::MAX,
        total_xor_cost: u64::MAX,
    }
}

pub fn evaluate_peeling_rows(
    codec: &PeelingCodec,
    block_count: u32,
    rows: &[Vec<u16>],
) -> PeelEvaluation {
    if block_count == 0
        || block_count > u16::MAX as u32
        || rows.len() > K_MAX_PEEL_MATRIX_ROWS as usize
    {
        return invalid_peel_evaluation(
            rows.len().min(u32::MAX as usize) as u32,
            block_count,
        );
    }
    for row in rows {
        for &c in row {
            if c as u32 >= block_count {
                return invalid_peel_evaluation(rows.len() as u32, block_count);
            }
        }
    }
    let mut solver = PeelSolverState::new(codec, block_count, rows);
    let mut refs_ = 0u64;
    let mut xors = 0u64;
    for row in rows {
        refs_ += row.len() as u64;
        if !row.is_empty() {
            xors += (row.len() - 1) as u64;
        }
    }
    solver.set_matrix_work(refs_, xors);
    solver.run()
}

pub fn evaluate_peeling(codec: &PeelingCodec, block_count: u32, seed: u64) -> PeelEvaluation {
    let rows = generate_peel_matrix_rows(codec, block_count, block_count, seed);
    evaluate_peeling_rows(codec, block_count, &rows)
}

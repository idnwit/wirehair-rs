//! Port of codec/WirehairV2Policy.{h,cpp}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PeelSolver {
    #[default]
    RqccLowref,
    KsBmaxTop16,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PeelStructure {
    #[default]
    LtM1C16,
    LtM1C32,
    LtM1C64,
    LtM2C96,
    RobustD1_001D2_003,
    RobustD1_001D2_012,
    RsC001D50C128,
    RsC003D10C128,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BlockByteClass {
    #[default]
    Small,
    Medium,
    Large,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BlockCountBand {
    #[default]
    UpTo1000,
    UpTo3200,
    UpTo12000,
    Above12000,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DegreeFamily {
    #[default]
    Lt,
    RobustD1D2,
    RobustSoliton,
}

#[derive(Clone, Copy, Debug)]
pub struct PeelingCodec {
    pub solver: PeelSolver,
    pub structure: PeelStructure,
    pub family: DegreeFamily,
    pub min_degree: u16,
    pub max_degree: u16,
    pub solver_candidate_limit: u16,
    pub degree1_mass: f64,
    pub degree2_mass: f64,
    pub robust_c: f64,
    pub robust_delta: f64,
    pub fully_random_rows: bool,
    pub use_wirehair_row_distribution: bool,
}

impl Default for PeelingCodec {
    fn default() -> Self {
        PeelingCodec {
            solver: PeelSolver::RqccLowref,
            structure: PeelStructure::LtM1C16,
            family: DegreeFamily::Lt,
            min_degree: 0,
            max_degree: 0,
            solver_candidate_limit: 0,
            degree1_mass: 0.0,
            degree2_mass: 0.0,
            robust_c: 0.0,
            robust_delta: 0.0,
            fully_random_rows: false,
            use_wirehair_row_distribution: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PeelPolicy {
    pub solver: PeelSolver,
    pub structure: PeelStructure,
    pub byte_class: BlockByteClass,
    pub count_band: BlockCountBand,
    pub codec: PeelingCodec,
}

const SMALL_MEDIUM_BLOCK_BYTES: u32 = 12 * 1024;
const MEDIUM_LARGE_BLOCK_BYTES: u32 = 320 * 1024;

fn lt_codec(structure: PeelStructure, solver: PeelSolver, min: u16, max: u16) -> PeelingCodec {
    PeelingCodec {
        solver,
        structure,
        family: DegreeFamily::Lt,
        min_degree: min,
        max_degree: max,
        solver_candidate_limit: if solver == PeelSolver::KsBmaxTop16 { 16 } else { 0 },
        degree1_mass: 0.0,
        degree2_mass: 0.0,
        robust_c: 0.0,
        robust_delta: 0.0,
        fully_random_rows: true,
        use_wirehair_row_distribution: false,
    }
}

fn robust_d1d2_codec(
    structure: PeelStructure,
    solver: PeelSolver,
    max: u16,
    d1: f64,
    d2: f64,
) -> PeelingCodec {
    PeelingCodec {
        solver,
        structure,
        family: DegreeFamily::RobustD1D2,
        min_degree: 1,
        max_degree: max,
        solver_candidate_limit: if solver == PeelSolver::KsBmaxTop16 { 16 } else { 0 },
        degree1_mass: d1,
        degree2_mass: d2,
        robust_c: 0.0,
        robust_delta: 0.0,
        fully_random_rows: true,
        use_wirehair_row_distribution: false,
    }
}

fn robust_soliton_codec(
    structure: PeelStructure,
    solver: PeelSolver,
    c: f64,
    delta: f64,
    max: u16,
) -> PeelingCodec {
    PeelingCodec {
        solver,
        structure,
        family: DegreeFamily::RobustSoliton,
        min_degree: 1,
        max_degree: max,
        solver_candidate_limit: if solver == PeelSolver::KsBmaxTop16 { 16 } else { 0 },
        degree1_mass: 0.0,
        degree2_mass: 0.0,
        robust_c: c,
        robust_delta: delta,
        fully_random_rows: true,
        use_wirehair_row_distribution: false,
    }
}

fn select_structure(byte_class: BlockByteClass, band: BlockCountBand) -> PeelStructure {
    use BlockByteClass::*;
    use BlockCountBand::*;
    use PeelStructure::*;
    match byte_class {
        Small => match band {
            UpTo1000 => RobustD1_001D2_012,
            UpTo3200 => LtM1C32,
            UpTo12000 => RobustD1_001D2_003,
            Above12000 => LtM2C96,
        },
        Medium => match band {
            UpTo1000 => LtM1C16,
            UpTo3200 => LtM1C32,
            UpTo12000 => LtM1C64,
            Above12000 => RsC001D50C128,
        },
        Large => match band {
            UpTo1000 => LtM1C16,
            UpTo3200 => LtM1C32,
            UpTo12000 => LtM1C64,
            Above12000 => RsC003D10C128,
        },
    }
}

pub fn classify_block_bytes(block_bytes: u32) -> BlockByteClass {
    if block_bytes < SMALL_MEDIUM_BLOCK_BYTES {
        BlockByteClass::Small
    } else if block_bytes < MEDIUM_LARGE_BLOCK_BYTES {
        BlockByteClass::Medium
    } else {
        BlockByteClass::Large
    }
}

pub fn classify_block_count(block_count: u32) -> BlockCountBand {
    if block_count <= 1000 {
        BlockCountBand::UpTo1000
    } else if block_count <= 3200 {
        BlockCountBand::UpTo3200
    } else if block_count <= 12000 {
        BlockCountBand::UpTo12000
    } else {
        BlockCountBand::Above12000
    }
}

pub fn make_peeling_codec(structure: PeelStructure, solver: PeelSolver) -> PeelingCodec {
    use PeelStructure::*;
    match structure {
        LtM1C16 => lt_codec(structure, solver, 1, 16),
        LtM1C32 => lt_codec(structure, solver, 1, 32),
        LtM1C64 => lt_codec(structure, solver, 1, 64),
        LtM2C96 => lt_codec(structure, solver, 2, 96),
        RobustD1_001D2_003 => robust_d1d2_codec(structure, solver, 64, 0.01, 0.03),
        RobustD1_001D2_012 => robust_d1d2_codec(structure, solver, 64, 0.01, 0.12),
        RsC001D50C128 => robust_soliton_codec(structure, solver, 0.01, 0.50, 128),
        RsC003D10C128 => robust_soliton_codec(structure, solver, 0.03, 0.10, 128),
    }
}

pub fn select_peeling_codec(block_count: u32, block_bytes: u32) -> PeelingCodec {
    let byte_class = classify_block_bytes(block_bytes);
    let band = classify_block_count(block_count);
    let structure = select_structure(byte_class, band);
    make_peeling_codec(structure, PeelSolver::KsBmaxTop16)
}

pub fn select_peel_policy(block_count: u32, block_bytes: u32) -> PeelPolicy {
    PeelPolicy {
        solver: PeelSolver::KsBmaxTop16,
        structure: select_structure(classify_block_bytes(block_bytes), classify_block_count(block_count)),
        byte_class: classify_block_bytes(block_bytes),
        count_band: classify_block_count(block_count),
        codec: select_peeling_codec(block_count, block_bytes),
    }
}

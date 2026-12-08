//! WirehairTools — port of WirehairTools.h/.cpp.
//! PRNG, row-weight generation, column iterators, seed tables.


pub const CAT_REF_LIST_MAX: usize = 32;
pub const CAT_MAX_DENSE_ROWS: u16 = 500;
pub const CAT_MAX_EXTRA_ROWS: u16 = 32;
pub const CAT_WIREHAIR_MAX_N: u32 = 64000;
pub const CAT_WIREHAIR_MIN_N: u32 = 2;
pub const WH_HEAVY_ROWS: u32 = 6;
pub const WH_HEAVY_COLS: u32 = 18;

//------------------------------------------------------------------------------
// PCG PRNG (identical to C PCGRandom)

#[derive(Clone, Copy, Default)]
pub struct Pcgrandom {
    pub state: u64,
    pub inc: u64,
}

impl Pcgrandom {
    pub fn seed(&mut self, y: u64, x: u64) {
        self.state = 0;
        self.inc = (y << 1) | 1;
        self.next();
        self.state = self.state.wrapping_add(x);
        self.next();
    }

    #[inline(always)]
    pub fn next(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }
}

//------------------------------------------------------------------------------
// Utility functions

/// 16-bit integer square root = floor(sqrt(x)). Same table algorithm as C.
pub fn floor_square_root16(x: u16) -> u16 {
    const K_SQUARE_ROOT_TABLE: [u8; 256] = [
        0, 16, 16, 16, 32, 32, 32, 32, 32, 48, 48, 48, 48, 48, 48, 48,
        64, 64, 64, 64, 64, 64, 64, 64, 64, 80, 80, 80, 80, 80, 80, 80,
        80, 80, 80, 80, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96,
        96, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112, 112,
        128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
        143, 144, 145, 146, 147, 148, 149, 150, 150, 151, 152, 153, 154, 155, 155, 156,
        157, 158, 159, 159, 160, 161, 162, 163, 163, 164, 165, 166, 167, 167, 168, 169,
        170, 170, 171, 172, 173, 173, 174, 175, 175, 176, 177, 178, 178, 179, 180, 181,
        181, 182, 183, 183, 184, 185, 185, 186, 187, 187, 188, 189, 189, 190, 191, 191,
        192, 193, 193, 194, 195, 195, 196, 197, 197, 198, 199, 199, 200, 201, 201, 202,
        203, 203, 204, 204, 205, 206, 206, 207, 207, 208, 209, 209, 210, 211, 211, 212,
        212, 213, 214, 214, 215, 215, 216, 217, 217, 218, 218, 219, 219, 220, 221, 221,
        222, 222, 223, 223, 224, 225, 225, 226, 226, 227, 227, 228, 229, 229, 230, 230,
        231, 231, 232, 232, 233, 234, 234, 235, 235, 236, 236, 237, 237, 238, 238, 239,
        239, 240, 241, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246, 246, 247, 247,
        248, 248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255,
    ];

    let nonzero_bits: u32 = if x < 0x100 {
        6
    } else {
        31 - (x.leading_zeros() - 16)
    };

    let table_shift = (nonzero_bits - 6) & 0xfe;
    let result_shift = (15 - nonzero_bits) / 2;
    let mut r = (K_SQUARE_ROOT_TABLE[(x >> table_shift) as usize] >> result_shift) as u16;

    r -= u16::from(r * r > x);
    r
}

const K_SIEVE_TABLE_SIZE: usize = 2 * 3 * 5 * 7;

const K_SIEVE_TABLE: [u8; K_SIEVE_TABLE_SIZE] = [
    1, 0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    7, 6, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2,
    1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    1, 0, 5, 4, 3, 2, 1, 0, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0, 1, 0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
];

const K_PRIMES_UNDER256_FROM11: [u8; 50] = [
    11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
    47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
    149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251,
];

/// 16-bit truncated sieve next-prime (same algorithm as C).
pub fn next_prime16(n: u16) -> u16 {
    match n {
        0 => return 0, // debug break in C; unreachable for valid input
        1 => return 1,
        2 => return 2,
        3 => return 3,
        4 | 5 => return 5,
        6 | 7 => return 7,
        _ => {}
    }

    if n <= K_PRIMES_UNDER256_FROM11[49] as u16 {
        // binary search first prime >= n
        let mut lo = 0usize;
        let mut hi = 50usize;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if (K_PRIMES_UNDER256_FROM11[mid] as u16) < n {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return K_PRIMES_UNDER256_FROM11[lo] as u16;
    }

    if n > 65521 {
        return 0;
    }

    let mut offset = (n as usize) % K_SIEVE_TABLE_SIZE;
    let mut next = K_SIEVE_TABLE[offset];
    offset += next as usize + 1;
    let mut n = n + next as u16;

    let mut p_max = floor_square_root16(n);
    let mut p_max2 = p_max * p_max;

    'try_next: loop {
        for &p in K_PRIMES_UNDER256_FROM11.iter() {
            let p = p as u16;
            if p > p_max {
                return n;
            }
            if n % p == 0 {
                if offset >= K_SIEVE_TABLE_SIZE {
                    offset -= K_SIEVE_TABLE_SIZE;
                }
                next = K_SIEVE_TABLE[offset];
                offset += next as usize + 1;
                n += next as u16 + 1;
                if p_max2 < n {
                    p_max += 1;
                    p_max2 = p_max * p_max;
                }
                continue 'try_next;
            }
        }
        return n;
    }
}

//------------------------------------------------------------------------------
// GF(2) invertible matrix generator

const K_MATRIX_SEED_COUNT: usize = 512;

const K_INVERTIBLE_MATRIX_SEEDS: [u8; K_MATRIX_SEED_COUNT] = [
    0,1,4,2,0,12,0,1,1,0,2,2,1,4,1,1,1,9,9,1,0,0,0,0,2,2,2,4,3,4,1,1,
    0,0,0,0,7,1,6,2,5,1,0,4,0,0,10,0,11,3,3,2,10,0,0,0,0,0,0,1,0,0,1,6,
    4,0,2,3,0,0,0,1,0,0,3,3,3,1,4,0,2,2,3,1,6,0,4,1,2,3,1,1,7,0,7,0,
    0,3,5,2,6,1,3,3,0,7,0,0,4,7,1,7,5,4,1,4,4,4,6,3,0,0,4,5,5,1,8,1,
    1,0,2,4,4,2,2,2,4,5,0,0,2,0,2,4,1,3,3,3,0,4,0,0,0,0,0,0,2,1,1,17,
    3,3,3,2,9,14,3,2,5,1,1,6,3,1,6,0,0,5,5,3,3,0,0,0,0,7,4,7,7,10,0,1,
    1,9,0,0,0,1,3,0,1,2,0,2,4,1,4,0,0,2,0,4,3,3,1,0,1,10,12,5,2,2,4,1,
    0,1,1,1,0,6,4,0,0,0,3,1,3,5,0,10,2,0,3,3,1,1,0,1,6,19,2,2,1,3,5,3,
    1,1,1,4,4,0,0,3,2,8,1,14,3,0,0,1,0,1,1,4,1,1,2,0,6,8,6,5,0,0,0,6,
    1,1,4,1,6,3,0,0,1,6,3,2,2,1,3,1,9,6,8,3,1,0,3,0,0,1,1,5,2,2,4,0,
    1,2,2,6,5,7,6,0,10,3,5,0,0,0,4,0,2,10,3,1,2,2,0,2,0,9,0,0,5,3,4,4,
    4,2,0,7,0,0,0,0,2,5,0,0,0,4,5,0,0,2,4,7,3,2,2,0,1,8,1,0,2,2,2,6,
    2,0,0,0,9,0,0,0,1,0,1,1,3,0,0,3,3,3,5,0,0,1,0,1,1,1,14,12,9,2,11,3,
    2,3,3,3,3,7,6,6,0,0,0,11,0,0,3,2,1,1,1,2,3,2,3,3,3,3,3,0,0,0,1,8,
    4,3,4,4,4,1,4,6,0,6,4,3,7,6,0,1,3,3,0,2,1,1,1,1,2,0,1,0,0,8,3,2,
    2,2,2,2,9,0,0,0,0,0,0,0,0,0,5,9,0,0,2,3,2,0,0,10,11,0,0,0,2,0,6,0,
];

#[inline(always)]
fn random64(prng: &mut Pcgrandom) -> u64 {
    let rv1 = prng.next();
    let rv2 = prng.next();
    ((rv2 as u64) << 32) | rv1 as u64
}

/// Add (xor) an invertible-looking GF(2) NxN binary matrix into `matrix`.
///
/// `matrix` is row-major words; `offset` is the bit offset of the first
/// column; `pitch_words` is the row stride in u64 words; `n` is the size.
/// Identical bit-for-bit to the C implementation.
pub fn add_invertible_gf2_matrix(
    matrix: &mut [u64],
    offset: u32,
    pitch_words: u32,
    n: u32,
) {
    if n as usize >= K_MATRIX_SEED_COUNT {
        let pitch = pitch_words as usize;
        for ii in 0..n as usize {
            let row = &mut matrix[ii * pitch..ii * pitch + pitch];
            let column_i = offset as usize + ii;
            row[column_i >> 6] ^= 1u64 << (column_i & 63);
            if ii + 1 < n as usize {
                let column_j = column_i + 1;
                row[column_j >> 6] ^= 1u64 << (column_j & 63);
            }
        }
        return;
    }

    let seed = K_INVERTIBLE_MATRIX_SEEDS[n as usize];
    let mut prng = Pcgrandom::default();
    prng.seed(seed as u64, 0);

    let shift = offset & 63;
    let start_word = (offset >> 6) as usize;
    let pitch = pitch_words as usize;

    for row_i in 0..n as usize {
        let row_base = row_i * pitch + start_word;
        let mut dest = row_base;
        let mut target = n as usize;

        let mut prev: u64;
        let word0 = random64(&mut prng);
        let mut temp0 = word0;

        let mut written0 = 64usize.saturating_sub(shift as usize);
        if target < 64 {
            temp0 &= (1u64 << target) - 1;
            if written0 > target {
                written0 = target;
            }
        }

        matrix[dest] ^= temp0 << shift;
        dest += 1;

        target = target.saturating_sub(written0);
        prev = word0;

        if target == 0 {
            continue;
        }

        loop {
            let mut temp = 0u64;
            if shift != 0 {
                temp = prev >> (64 - shift);
            }
            let mut word = 0u64;
            if target > shift as usize {
                word = random64(&mut prng);
                temp |= word << shift;
            }
            if target < 64 {
                temp &= (1u64 << target) - 1;
            }
            matrix[dest] ^= temp;
            if target <= 64 {
                break;
            }
            target -= 64;
            dest += 1;
            prev = word;
        }
    }
}

//------------------------------------------------------------------------------
// Deck shuffling

/// Fisher-Yates style deck shuffle, identical to C ShuffleDeck16.
pub fn shuffle_deck16(prng: &mut Pcgrandom, deck: &mut [u16]) {
    let count = deck.len() as u32;
    if count == 0 {
        return;
    }
    deck[0] = 0;

    if count <= 256 {
        let mut ii = 1usize;
        loop {
            let rv = prng.next();
            // C switch fallthrough: rem>=4 uses lanes 0..4; rem==3 uses
            // lanes 0,1,2; rem==2 uses lanes 1,2; rem==1 uses lane 2.
            let rem = count as usize - ii;
            if rem >= 4 {
                for s in 0..4 {
                    let jj = ((rv >> (8 * s)) as u8) as usize % ii;
                    deck[ii] = deck[jj];
                    deck[jj] = ii as u16;
                    ii += 1;
                }
            } else {
                for s in (3 - rem)..=2 {
                    let jj = ((rv >> (8 * s)) as u8) as usize % ii;
                    deck[ii] = deck[jj];
                    deck[jj] = ii as u16;
                    ii += 1;
                }
                return;
            }
        }
    } else {
        let mut ii = 1usize;
        loop {
            let rv = prng.next();
            let rem = count as usize - ii;
            if rem == 0 {
                return;
            }
            let jj = (rv as u16) as usize % ii;
            deck[ii] = deck[jj];
            deck[jj] = ii as u16;
            ii += 1;
            if rem == 1 {
                return;
            }
            let jj = ((rv >> 16) as u16) as usize % ii;
            deck[ii] = deck[jj];
            deck[jj] = ii as u16;
            ii += 1;
        }
    }
}

//------------------------------------------------------------------------------
// Column iterator (Weyl generator, Stewart Platt loop-less)

#[inline(always)]
pub fn iterate_next_column(x: &mut u16, b: u16, p: u16, a: u16) {
    let mut next = *x as u32 + a as u32;
    if next >= p as u32 {
        next -= p as u32;
    }
    *x = next as u16;

    if *x >= b {
        let distance_to_p = p - *x;
        if a >= distance_to_p {
            *x = a - distance_to_p;
        } else {
            *x = (((a as u32) << 16).wrapping_sub(distance_to_p as u32) % a as u32) as u16;
        }
    }
}

//------------------------------------------------------------------------------
// Peel row weight

const K_MAX_N_FOR_WEIGHT1: u16 = 2048;
const K_MAX_PEEL_COUNT: usize = 64;

const K_PEEL_COUNT_DISTRIBUTION: [u32; K_MAX_PEEL_COUNT] = [
    0x00000000, 0x7fffffff, 0xaaaaaaa9, 0xbfffffff, 0xcccccccb, 0xd5555554, 0xdb6db6da, 0xdfffffff,
    0xe38e38e2, 0xe6666665, 0xe8ba2e8a, 0xeaaaaaa9, 0xec4ec4eb, 0xedb6db6c, 0xeeeeeeed, 0xefffffff,
    0xf0f0f0ef, 0xf1c71c70, 0xf286bca0, 0xf3333332, 0xf3cf3cf2, 0xf45d1744, 0xf4de9bd2, 0xf5555554,
    0xf5c28f5b, 0xf6276275, 0xf684bda0, 0xf6db6db5, 0xf72c234e, 0xf7777776, 0xf7bdef7a, 0xf7ffffff,
    0xf83e0f82, 0xf8787877, 0xf8af8af7, 0xf8e38e37, 0xf914c1b9, 0xf9435e4f, 0xf96f96f8, 0xf9999998,
    0xf9c18f9b, 0xf9e79e78, 0xfa0be82e, 0xfa2e8ba1, 0xfa4fa4f9, 0xfa6f4de8, 0xfa8d9df4, 0xfaaaaaa9,
    0xfac687d5, 0xfae147ad, 0xfafafaf9, 0xfb13b13a, 0xfb2b78c0, 0xfb425ecf, 0xfb586fb4, 0xfb6db6da,
    0xfb823edf, 0xfb9611a6, 0xfba93867, 0xfbbbbbba, 0xfbcda3ab, 0xfbdef7bc, 0xfbefbefa, 0xffffffff,
];

const P1: u32 = ((1.0f64 / 128.0) * 4294967295.0f64) as u32;
const P2: u32 = K_PEEL_COUNT_DISTRIBUTION[1];
const P3: u32 = K_PEEL_COUNT_DISTRIBUTION[2];

const K_PEEL_WEIGHT_FIRST_BY_TOP_BYTE: [u8; 256] = [
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,
     5,  5,  5,  5,  5,  5,  6,  6,  6,  6,  6,  6,  7,  7,  7,  7,
     8,  8,  8,  8,  9,  9,  9, 10, 10, 11, 11, 12, 12, 13, 14, 15,
    16, 17, 18, 19, 21, 23, 25, 28, 32, 36, 42, 51, 63, 63, 63, 63,
];

/// Map 32-bit uniform random to peel row weight (Ideal Soliton dist).
pub fn generate_peel_row_weight(rv: u32, block_count: u16) -> u16 {
    let mut rv = rv;
    if block_count <= K_MAX_N_FOR_WEIGHT1 {
        if rv < P1 {
            return 1;
        }
        rv = rv.wrapping_sub(P1);
    }

    if rv <= P2 {
        return 2;
    }
    if rv <= P3 {
        return 3;
    }

    let mut weight = K_PEEL_WEIGHT_FIRST_BY_TOP_BYTE[(rv >> 24) as usize] as usize;
    // C: `while (rv > kPeelCountDistribution[weight++])` — weight is
    // incremented on every comparison including the final one.
    while rv > K_PEEL_COUNT_DISTRIBUTION[weight] {
        weight += 1;
        debug_assert!(weight < K_MAX_PEEL_COUNT);
    }
    weight += 1;
    weight as u16
}

//------------------------------------------------------------------------------
// Peel row parameters

#[derive(Clone, Copy, Default)]
pub struct PeelRowParameters {
    pub peel_count: u16,
    pub peel_first: u16,
    pub peel_add: u16,
    pub mix_first: u16,
    pub mix_add: u16,
}

impl PeelRowParameters {
    pub fn initialize(
        &mut self,
        row_seed: u32,
        p_seed: u32,
        peel_column_count: u16,
        mix_column_count: u16,
    ) {
        let mut prng = Pcgrandom::default();
        prng.seed(row_seed as u64, p_seed as u64);

        let weight = generate_peel_row_weight(prng.next(), peel_column_count);
        let max_weight = peel_column_count / 2;
        self.peel_count = weight.min(max_weight);

        let rv_peel = prng.next();
        self.peel_add = ((rv_peel as u16) % (peel_column_count - 1)) + 1;
        self.peel_first = ((rv_peel >> 16) as u16) % peel_column_count;

        let rv_mix = prng.next();
        self.mix_add = ((rv_mix as u16) % (mix_column_count - 1)) + 1;
        self.mix_first = ((rv_mix >> 16) as u16) % mix_column_count;
    }
}

//------------------------------------------------------------------------------
// Peel row iterator

pub struct PeelRowIterator {
    next_column: u16,
    columns_remaining: u16,
    adder: u16,
    column_count: u16,
    column_count_next_prime: u16,
}

impl PeelRowIterator {
    pub fn new(
        params: &PeelRowParameters,
        column_count: u16,
        column_count_next_prime: u16,
    ) -> Self {
        PeelRowIterator {
            next_column: params.peel_first,
            columns_remaining: params.peel_count - 1,
            adder: params.peel_add,
            column_count,
            column_count_next_prime,
        }
    }

    #[inline(always)]
    pub fn get_column(&self) -> u16 {
        self.next_column
    }

    #[inline(always)]
    pub fn iterate(&mut self) -> bool {
        if self.columns_remaining == 0 {
            return false;
        }
        self.columns_remaining -= 1;
        iterate_next_column(
            &mut self.next_column,
            self.column_count,
            self.column_count_next_prime,
            self.adder,
        );
        true
    }
}

//------------------------------------------------------------------------------
// Row mix iterator (3 columns)

pub struct RowMixIterator {
    pub columns: [u16; 3],
}

impl RowMixIterator {
    pub fn new(
        params: &PeelRowParameters,
        column_count: u16,
        column_count_next_prime: u16,
    ) -> Self {
        let mut columns = [0u16; 3];
        let mut x = params.mix_first;
        columns[0] = x;
        for i in 1..3 {
            iterate_next_column(
                &mut x,
                column_count,
                column_count_next_prime,
                params.mix_add,
            );
            columns[i] = x;
        }
        RowMixIterator { columns }
    }
}

//------------------------------------------------------------------------------
// Tables for small/large N

pub const K_TINY_TABLE_COUNT: usize = 65; // 0..64
pub const K_SMALL_TABLE_COUNT: usize = 2048 - K_TINY_TABLE_COUNT;
pub const K_DENSE_SEED_COUNT: usize = 100;
pub const K_PEEL_SEED_SUBDIVISIONS: usize = 2048;
pub const K_MAX_DENSE_COUNT: u16 = 400;

use crate::tables::*;

//------------------------------------------------------------------------------
// DenseCount

#[derive(Clone,Copy)]
struct DensePoint {
    n: u16,
    dense_count: u16,
}

const K_DENSE_POINTS: [DensePoint; 64] = [
    DensePoint { n: 2048, dense_count: 52 },
    DensePoint { n: 2618, dense_count: 54 },
    DensePoint { n: 2826, dense_count: 60 },
    DensePoint { n: 3725, dense_count: 62 },
    DensePoint { n: 3962, dense_count: 67 },
    DensePoint { n: 4277, dense_count: 65 },
    DensePoint { n: 4547, dense_count: 60 },
    DensePoint { n: 5065, dense_count: 64 },
    DensePoint { n: 5224, dense_count: 76 },
    DensePoint { n: 5642, dense_count: 66 },
    DensePoint { n: 5909, dense_count: 71 },
    DensePoint { n: 6285, dense_count: 76 },
    DensePoint { n: 6583, dense_count: 66 },
    DensePoint { n: 6895, dense_count: 72 },
    DensePoint { n: 7448, dense_count: 69 },
    DensePoint { n: 7682, dense_count: 76 },
    DensePoint { n: 8046, dense_count: 78 },
    DensePoint { n: 8558, dense_count: 76 },
    DensePoint { n: 8963, dense_count: 73 },
    DensePoint { n: 9389, dense_count: 81 },
    DensePoint { n: 10143, dense_count: 86 },
    DensePoint { n: 11129, dense_count: 94 },
    DensePoint { n: 12593, dense_count: 99 },
    DensePoint { n: 12988, dense_count: 105 },
    DensePoint { n: 14032, dense_count: 108 },
    DensePoint { n: 14473, dense_count: 114 },
    DensePoint { n: 15397, dense_count: 110 },
    DensePoint { n: 16636, dense_count: 113 },
    DensePoint { n: 17698, dense_count: 118 },
    DensePoint { n: 18828, dense_count: 123 },
    DensePoint { n: 19420, dense_count: 127 },
    DensePoint { n: 20343, dense_count: 136 },
    DensePoint { n: 21979, dense_count: 139 },
    DensePoint { n: 23024, dense_count: 150 },
    DensePoint { n: 24119, dense_count: 156 },
    DensePoint { n: 25659, dense_count: 162 },
    DensePoint { n: 27298, dense_count: 173 },
    DensePoint { n: 29042, dense_count: 176 },
    DensePoint { n: 30898, dense_count: 183 },
    DensePoint { n: 31870, dense_count: 190 },
    DensePoint { n: 33906, dense_count: 200 },
    DensePoint { n: 35519, dense_count: 211 },
    DensePoint { n: 37208, dense_count: 220 },
    DensePoint { n: 38978, dense_count: 234 },
    DensePoint { n: 40205, dense_count: 253 },
    DensePoint { n: 42776, dense_count: 297 },
    DensePoint { n: 44122, dense_count: 320 },
    DensePoint { n: 45511, dense_count: 336 },
    DensePoint { n: 46944, dense_count: 357 },
    DensePoint { n: 48421, dense_count: 373 },
    DensePoint { n: 49177, dense_count: 376 },
    DensePoint { n: 50725, dense_count: 380 },
    DensePoint { n: 52321, dense_count: 391 },
    DensePoint { n: 53968, dense_count: 388 },
    DensePoint { n: 54811, dense_count: 382 },
    DensePoint { n: 54811, dense_count: 382 },
    DensePoint { n: 55667, dense_count: 372 },
    DensePoint { n: 57419, dense_count: 362 },
    DensePoint { n: 58316, dense_count: 356 },
    DensePoint { n: 60152, dense_count: 347 },
    DensePoint { n: 61091, dense_count: 337 },
    DensePoint { n: 62045, dense_count: 334 },
    DensePoint { n: 63014, dense_count: 340 },
    DensePoint { n: 64000, dense_count: 345 },
];

#[inline]
fn interpolate_dense_count(n0: u16, n1: u16, count0: u16, count1: u16, n: u32) -> u16 {
    let offset = n as i64 - n0 as i64;
    let count_delta = count1 as i64 - count0 as i64;
    let numerator = offset * count_delta;
    let denominator = n1 as i64 - n0 as i64;
    (count0 as i64 + numerator / denominator) as u16
}

/// Number of dense rows for N input blocks.
pub fn get_dense_count(n: u32) -> u16 {
    let (low_point, high_point);
    if n < (K_TINY_TABLE_COUNT + K_SMALL_TABLE_COUNT) as u32 {
        if n < K_TINY_TABLE_COUNT as u32 {
            return K_TINY_DENSE_COUNTS[n as usize] as u16;
        } else if n <= 500 {
            low_point = DensePoint { n: 64, dense_count: 26 };
            high_point = DensePoint { n: 500, dense_count: 35 };
        } else if n <= 1000 {
            low_point = DensePoint { n: 500, dense_count: 35 };
            high_point = DensePoint { n: 1000, dense_count: 48 };
        } else {
            low_point = DensePoint { n: 1000, dense_count: 48 };
            high_point = DensePoint { n: 2048, dense_count: 62 };
        }
    } else {
        let mut low = 0usize;
        let mut high = K_DENSE_POINTS.len() - 1;
        loop {
            let mid = (high + low) / 2;
            if mid == low {
                break;
            }
            if n > K_DENSE_POINTS[mid].n as u32 {
                low = mid;
            } else {
                high = mid;
            }
        }
        low_point = K_DENSE_POINTS[low];
        high_point = K_DENSE_POINTS[low + 1];
    }

    let mut dense_count = interpolate_dense_count(
        low_point.n,
        high_point.n,
        low_point.dense_count,
        high_point.dense_count,
        n,
    );

    // Round up to next D s.t. D mod 4 == 2
    match dense_count % 4 {
        0 => dense_count += 2,
        1 => dense_count += 1,
        2 => {}
        _ => dense_count += 3,
    }
    dense_count
}

//------------------------------------------------------------------------------
// DenseSeed / PeelSeed

pub fn get_dense_seed_pre_fixup(n: u32, dense_count: u16) -> u16 {
    if n < K_TINY_TABLE_COUNT as u32 {
        K_TINY_DENSE_SEEDS[n as usize]
    } else if n < (K_TINY_TABLE_COUNT + K_SMALL_TABLE_COUNT) as u32 {
        K_SMALL_DENSE_SEEDS[(n - K_TINY_TABLE_COUNT as u32) as usize] as u16
    } else {
        let table_index = (dense_count / 4) as usize;
        K_DENSE_SEEDS[table_index] as u16
    }
}

pub fn get_dense_seed(n: u32, dense_count: u16) -> u16 {
    // Binary search fixup table
    let mut lo = 0usize;
    let mut hi = K_DENSE_SEED_FIXUPS.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if K_DENSE_SEED_FIXUPS[mid].0 < n {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < K_DENSE_SEED_FIXUPS.len()
        && K_DENSE_SEED_FIXUPS[lo].0 == n
        && dense_count == get_dense_count(n)
    {
        return K_DENSE_SEED_FIXUPS[lo].1;
    }
    get_dense_seed_pre_fixup(n, dense_count)
}

pub fn get_peel_seed_pre_fixup(n: u32) -> u16 {
    if n < (K_TINY_TABLE_COUNT + K_SMALL_TABLE_COUNT) as u32 {
        K_SMALL_PEEL_SEEDS[n as usize] as u16
    } else {
        let subdivision = (n as usize) % K_PEEL_SEED_SUBDIVISIONS;
        K_PEEL_SEEDS[subdivision] as u16
    }
}

pub fn get_peel_seed(n: u32) -> u16 {
    let mut lo = 0usize;
    let mut hi = K_PEEL_SEED_FIXUPS.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if K_PEEL_SEED_FIXUPS[mid].0 < n {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < K_PEEL_SEED_FIXUPS.len() && K_PEEL_SEED_FIXUPS[lo].0 == n {
        return K_PEEL_SEED_FIXUPS[lo].1;
    }
    get_peel_seed_pre_fixup(n)
}


//! Stage (4) Substitution — port of WirehairCodec.cpp substitution functions.

use super::*;
use crate::gf256;

const CAT_UNDER_WIN_THRESH_4: usize = 45 + 4;
const CAT_UNDER_WIN_THRESH_5: usize = 65 + 5;
const CAT_UNDER_WIN_THRESH_6: usize = 85 + 6;
const CAT_UNDER_WIN_THRESH_7: usize = 138 + 7;
const CAT_ABOVE_WIN_THRESH_4: usize = 20 + 4;
const CAT_ABOVE_WIN_THRESH_5: usize = 40 + 5;
const CAT_ABOVE_WIN_THRESH_6: usize = 64 + 6;
const CAT_ABOVE_WIN_THRESH_7: usize = 128 + 7;
const CAT_WIN_TABLE_SIZE: usize = 128;

/// Generate the 2^w - 1 window table entries for columns base..base+w-1.
/// win_table[] holds recovery block indices; entries not in the pivot set
/// retain their peeled-column scratch pointers exactly like the C code.
fn gen_win_table(codec: &mut Codec, win_table: &mut [usize; CAT_WIN_TABLE_SIZE], base: usize, w: usize) {
    let bb = codec.block_bytes;
    unsafe {
        let rb = codec.recovery_blocks.as_mut_ptr();
        let blk = |i: usize| rb.add(i * bb);

        win_table[1] = codec.ge_col_map[base] as usize;
        win_table[2] = codec.ge_col_map[base + 1] as usize;
        gf256::addset_mem(
            smut(blk(win_table[3]), bb),
            sref(blk(win_table[1]), bb),
            sref(blk(win_table[2]), bb),
        );

        win_table[4] = codec.ge_col_map[base + 2] as usize;
        gf256::addset_mem(smut(blk(win_table[5]), bb), sref(blk(win_table[1]), bb), sref(blk(win_table[4]), bb));
        gf256::addset_mem(smut(blk(win_table[6]), bb), sref(blk(win_table[2]), bb), sref(blk(win_table[4]), bb));
        gf256::addset_mem(smut(blk(win_table[7]), bb), sref(blk(win_table[1]), bb), sref(blk(win_table[6]), bb));

        win_table[8] = codec.ge_col_map[base + 3] as usize;
        for ii in 1..8usize {
            let (a, b, d) = (win_table[ii], win_table[8], win_table[8 + ii]);
            gf256::addset_mem(smut(blk(d), bb), sref(blk(a), bb), sref(blk(b), bb));
        }

        if w >= 5 {
            win_table[16] = codec.ge_col_map[base + 4] as usize;
            for ii in 1..16usize {
                let (a, b, d) = (win_table[ii], win_table[16], win_table[16 + ii]);
                gf256::addset_mem(smut(blk(d), bb), sref(blk(a), bb), sref(blk(b), bb));
            }
            if w >= 6 {
                win_table[32] = codec.ge_col_map[base + 5] as usize;
                for ii in 1..32usize {
                    let (a, b, d) = (win_table[ii], win_table[32], win_table[32 + ii]);
                    gf256::addset_mem(smut(blk(d), bb), sref(blk(a), bb), sref(blk(b), bb));
                }
                if w >= 7 {
                    win_table[64] = codec.ge_col_map[base + 6] as usize;
                    for ii in 1..64usize {
                        let (a, b, d) = (win_table[ii], win_table[64], win_table[64 + ii]);
                        gf256::addset_mem(smut(blk(d), bb), sref(blk(a), bb), sref(blk(b), bb));
                    }
                }
            }
        }
    }
}

/// Fill win_table[1..] with peeled column block indices (scratch space).
/// Returns the next free jj (== win_lim on success).
fn fill_win_table(codec: &Codec, win_table: &mut [usize; CAT_WIN_TABLE_SIZE], win_lim: usize) -> usize {
    let mut jj = 1usize;
    for col_i in 0..codec.block_count as usize {
        if codec.peel_cols[col_i].mark == MARK_PEEL {
            win_table[jj] = col_i;
            jj += 1;
            if jj >= win_lim {
                break;
            }
        }
    }
    jj
}

impl Codec {
    pub fn initialize_column_values(&mut self) {
        let bb = self.block_bytes;
        let input_final = self.input_final_bytes;
        let block_count = self.block_count;
        let first_heavy_row = self.defer_count as usize + self.dense_count as usize;
        let column_count = self.defer_count as usize + self.mix_count as usize;
        let extra_count = self.extra_count as usize;
        let dense_count = self.dense_count as usize;

        let mut pivot_i = 0usize;
        while pivot_i < column_count {
            let dest_column_i = self.ge_col_map[pivot_i] as usize;
            let ge_row_i = self.pivots[pivot_i] as usize;

            unsafe {
                let buffer_dest = self.rec_ptr(dest_column_i);

                if ge_row_i < dense_count || ge_row_i >= first_heavy_row + extra_count {
                    std::ptr::write_bytes(buffer_dest, 0, bb);
                    self.ge_row_map[ge_row_i] = dest_column_i as u16;
                    pivot_i += 1;
                    continue;
                }

                let row_i = self.ge_row_map[ge_row_i] as usize;
                let mut combo: *const u8 = self.inp_ptr(row_i);
                let params = self.peel_rows[row_i].params;

                if row_i == block_count as usize - 1 {
                    std::ptr::copy_nonoverlapping(combo as *const u8, buffer_dest, input_final);
                    std::ptr::write_bytes(buffer_dest.add(input_final), 0, bb - input_final);
                    combo = std::ptr::null();
                }

                let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
                loop {
                    let column_i = iter.get_column() as usize;
                    if self.peel_cols[column_i].mark == MARK_PEEL {
                        let src = self.rec_ptr(column_i);
                        if combo.is_null() {
                            gf256::add_mem(smut(buffer_dest, bb), sref(src, bb));
                        } else {
                            gf256::addset_mem(smut(buffer_dest, bb), sref(combo, bb), sref(src, bb));
                            combo = std::ptr::null();
                        }
                    }
                    if !iter.iterate() {
                        break;
                    }
                }

                if !combo.is_null() {
                    std::ptr::copy_nonoverlapping(combo, buffer_dest, bb);
                }
            }
            pivot_i += 1;
        }

        while pivot_i < self.pivot_count {
            let ge_row_i = self.pivots[pivot_i] as usize;
            if ge_row_i < dense_count || (ge_row_i >= first_heavy_row && ge_row_i < column_count) {
                self.ge_row_map[ge_row_i] = LIST_TERM;
            }
            pivot_i += 1;
        }
    }

    pub fn multiply_dense_values(&mut self) {
        let mut prng = Pcgrandom::default();
        prng.seed(self.d_seed as u64, 0);

        let dense_count = self.dense_count as usize;
        let bb = self.block_bytes;
        let temp_block_i = self.block_count as usize + self.mix_count as usize;
        let block_count = self.block_count;
        let mut rows = [0u16; CAT_MAX_DENSE_ROWS as usize];
        let mut bits = [0u16; CAT_MAX_DENSE_ROWS as usize];

        let mut column_i: u16 = 0;
        let mut column_base = 0usize;
        while column_i < block_count {
            let max_x = if column_i as usize + dense_count > block_count as usize {
                block_count as usize - column_i as usize
            } else {
                dense_count
            };

            shuffle_deck16(&mut prng, &mut rows[..dense_count]);
            shuffle_deck16(&mut prng, &mut bits[..dense_count]);

            let set_count = (dense_count + 1) >> 1;
            let mut row_idx = 0usize;

            // Generate first row
            let mut combo: Option<usize> = None; // recovery row index, or temp_block_i
            for ii in 0..set_count {
                let bit_i = bits[ii] as usize;
                if bit_i < max_x && self.peel_cols[column_base + bit_i].mark == MARK_PEEL {
                    let src_i = column_i as usize + bit_i;
                    match combo {
                        None => combo = Some(src_i),
                        Some(c) if c == temp_block_i => unsafe {
                            let tb = self.rec_ptr(temp_block_i);
                            let s = self.rec_ptr(src_i);
                            gf256::add_mem(smut(tb, bb), sref(s, bb));
                        },
                        Some(c) => unsafe {
                            let tb = self.rec_ptr(temp_block_i);
                            let cs = self.rec_ptr(c);
                            let s = self.rec_ptr(src_i);
                            gf256::addset_mem(smut(tb, bb), sref(cs, bb), sref(s, bb));
                            combo = Some(temp_block_i);
                        },
                    }
                }
            }

            unsafe {
                let tb = self.rec_ptr(temp_block_i);
                match combo {
                    None => std::ptr::write_bytes(tb, 0, bb),
                    Some(c) if c != temp_block_i => {
                        let cs = self.rec_ptr(c);
                        std::ptr::copy_nonoverlapping(cs, tb, bb);
                    }
                    _ => {}
                }

                let dest_column_i = self.ge_row_map[rows[row_idx] as usize] as usize;
                row_idx += 1;
                if dest_column_i != LIST_TERM as usize {
                    let dest = self.rec_ptr(dest_column_i);
                    gf256::add_mem(smut(dest, bb), sref(tb, bb));
                }
            }

            // Reshuffle bit order: Shuffle-2 Code
            shuffle_deck16(&mut prng, &mut bits[..dense_count]);

            let loop_count = dense_count >> 1;

            // Generate first half of rows
            for ii in 0..loop_count {
                let bit0 = bits[ii] as usize;
                let bit1 = bits[set_count + ii] as usize;
                let b0 = bit0 < max_x && self.peel_cols[column_base + bit0].mark == MARK_PEEL;
                let b1 = bit1 < max_x && self.peel_cols[column_base + bit1].mark == MARK_PEEL;

                unsafe {
                    let tb = self.rec_ptr(temp_block_i);
                    if b0 {
                        if b1 {
                            let s0 = self.rec_ptr(column_i as usize + bit0);
                            let s1 = self.rec_ptr(column_i as usize + bit1);
                            gf256::add2_mem(smut(tb, bb), sref(s0, bb), sref(s1, bb));
                        } else {
                            let s0 = self.rec_ptr(column_i as usize + bit0);
                            gf256::add_mem(smut(tb, bb), sref(s0, bb));
                        }
                    } else if b1 {
                        let s1 = self.rec_ptr(column_i as usize + bit1);
                        gf256::add_mem(smut(tb, bb), sref(s1, bb));
                    }

                    let dest_column_i = self.ge_row_map[rows[row_idx] as usize] as usize;
                    row_idx += 1;
                    if dest_column_i != LIST_TERM as usize {
                        let dest = self.rec_ptr(dest_column_i);
                        gf256::add_mem(smut(dest, bb), sref(tb, bb));
                    }
                }
            }

            // Reshuffle bit order: Shuffle-2 Code
            shuffle_deck16(&mut prng, &mut bits[..dense_count]);

            let second_loop_count = loop_count - 1 + (dense_count & 1);

            // Generate second half of rows
            for ii in 0..second_loop_count {
                let bit0 = bits[ii] as usize;
                let bit1 = bits[set_count + ii] as usize;
                let b0 = bit0 < max_x && self.peel_cols[column_base + bit0].mark == MARK_PEEL;
                let b1 = bit1 < max_x && self.peel_cols[column_base + bit1].mark == MARK_PEEL;

                unsafe {
                    let tb = self.rec_ptr(temp_block_i);
                    if b0 {
                        if b1 {
                            let s0 = self.rec_ptr(column_i as usize + bit0);
                            let s1 = self.rec_ptr(column_i as usize + bit1);
                            gf256::add2_mem(smut(tb, bb), sref(s0, bb), sref(s1, bb));
                        } else {
                            let s0 = self.rec_ptr(column_i as usize + bit0);
                            gf256::add_mem(smut(tb, bb), sref(s0, bb));
                        }
                    } else if b1 {
                        let s1 = self.rec_ptr(column_i as usize + bit1);
                        gf256::add_mem(smut(tb, bb), sref(s1, bb));
                    }

                    let dest_column_i = self.ge_row_map[rows[row_idx] as usize] as usize;
                    row_idx += 1;
                    if dest_column_i != LIST_TERM as usize {
                        let dest = self.rec_ptr(dest_column_i);
                        gf256::add_mem(smut(dest, bb), sref(tb, bb));
                    }
                }
            }

            column_i += dense_count as u16;
            column_base += dense_count;
        }
    }

    pub fn add_subdiagonal_values(&mut self) {
        let column_count = self.defer_count as usize + self.mix_count as usize;
        let mut pivot_i = 0usize;
        let first_heavy_row = self.defer_count as usize + self.dense_count as usize;
        let bb = self.block_bytes;
        let pitch = self.ge_pitch;
        let fhc = self.first_heavy_column;

        // Windowed lower triangular elimination
        if column_count >= CAT_UNDER_WIN_THRESH_5 {
            let (mut w, mut next_check_i) = if column_count >= CAT_UNDER_WIN_THRESH_7 {
                (7usize, column_count - CAT_UNDER_WIN_THRESH_7)
            } else if column_count >= CAT_UNDER_WIN_THRESH_6 {
                (6, column_count - CAT_UNDER_WIN_THRESH_6)
            } else if column_count >= CAT_UNDER_WIN_THRESH_5 {
                (5, column_count - CAT_UNDER_WIN_THRESH_5)
            } else {
                (4, CAT_UNDER_WIN_THRESH_4)
            };
            let mut win_lim = 1u32 << w;

            let mut win_table = [0usize; CAT_WIN_TABLE_SIZE];
            let jj = fill_win_table(self, &mut win_table, win_lim as usize);

            if jj >= win_lim as usize {
                loop {
                    let final_i = pivot_i + w - 1;

                    // Eliminate lower triangular part below windowed bits:
                    let mut ge_mask = 1u64 << (pivot_i & 63);
                    for src_pivot_i in pivot_i..final_i {
                        let src_col = self.ge_col_map[src_pivot_i] as usize;
                        let ge_row_off = src_pivot_i >> 6;

                        unsafe {
                            let src = self.rec_ptr(src_col);
                            for dest_pivot_i in (src_pivot_i + 1)..=final_i {
                                let dest_row_i = self.pivots[dest_pivot_i] as usize;
                                if self.ge_matrix[pitch * dest_row_i + ge_row_off] & ge_mask != 0 {
                                    let dest_col = self.ge_col_map[dest_pivot_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    gf256::add_mem(smut(dest, bb), sref(src, bb));
                                }
                            }
                        }
                        ge_mask = ge_mask.rotate_left(1);
                    }

                    gen_win_table(self, &mut win_table, pivot_i, w);

                    let first_word = pivot_i >> 6;
                    let shift0 = pivot_i & 63;
                    let last_word = final_i >> 6;
                    let first_non_binary_row =
                        first_heavy_row + self.extra_count as usize;

                    unsafe {
                        if first_word == last_word {
                            for ge_below_i in (final_i + 1)..column_count {
                                let ge_row_i = self.pivots[ge_below_i] as usize;
                                if ge_row_i >= first_non_binary_row {
                                    continue;
                                }
                                let ge_row = self
                                    .ge_matrix
                                    .as_ptr()
                                    .add(pitch * ge_row_i + first_word);
                                let win_bits = ((*ge_row) >> shift0) as u32 & (win_lim - 1);
                                if win_bits != 0 {
                                    let dest_col = self.ge_col_map[ge_below_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    let src = self.rec_ptr(win_table[win_bits as usize]);
                                    gf256::add_mem(smut(dest, bb), sref(src, bb));
                                }
                            }
                        } else {
                            let shift1 = 64 - shift0;
                            for ge_below_i in (final_i + 1)..column_count {
                                let ge_row_i = self.pivots[ge_below_i] as usize;
                                if ge_row_i >= first_non_binary_row {
                                    continue;
                                }
                                let ge_row = self
                                    .ge_matrix
                                    .as_ptr()
                                    .add(pitch * ge_row_i + first_word);
                                let win_bits = (((*ge_row) >> shift0)
                                    | ((*ge_row.add(1)) << shift1)) as u32
                                    & (win_lim - 1);
                                if win_bits != 0 {
                                    let dest_col = self.ge_col_map[ge_below_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    let src = self.rec_ptr(win_table[win_bits as usize]);
                                    gf256::add_mem(smut(dest, bb), sref(src, bb));
                                }
                            }
                        }
                    }

                    pivot_i += w;
                    if pivot_i >= next_check_i {
                        let remaining_columns = column_count - pivot_i;
                        if remaining_columns >= CAT_UNDER_WIN_THRESH_6 {
                            w = 6;
                            next_check_i = remaining_columns - CAT_UNDER_WIN_THRESH_6;
                        } else if remaining_columns >= CAT_UNDER_WIN_THRESH_5 {
                            w = 5;
                            next_check_i = remaining_columns - CAT_UNDER_WIN_THRESH_5;
                        } else if remaining_columns >= CAT_UNDER_WIN_THRESH_4 {
                            w = 4;
                            next_check_i = remaining_columns - CAT_UNDER_WIN_THRESH_4;
                        } else {
                            break;
                        }
                        win_lim = 1 << w;
                    }
                }
            }
        }

        // For each row to eliminate:
        let mut ge_column_i = pivot_i + 1;
        while ge_column_i < column_count {
            let column_i = self.ge_col_map[ge_column_i] as usize;
            let ge_row_i = self.pivots[ge_column_i] as usize;

            unsafe {
                let dest = self.rec_ptr(column_i);
                let mut ge_limit = ge_column_i;

                if ge_row_i >= first_heavy_row {
                    let heavy_row_i = ge_row_i - first_heavy_row;
                    let heavy_row = self.heavy_row(heavy_row_i);
                    for sub_i in fhc..ge_limit {
                        let code_value = *heavy_row.add(sub_i - fhc);
                        if code_value == 0 {
                            continue;
                        }
                        let src_col = self.ge_col_map[sub_i] as usize;
                        let src = self.rec_ptr(src_col);
                        if code_value == 1 {
                            gf256::add_mem(smut(dest, bb), sref(src, bb));
                        } else {
                            gf256::muladd_mem(smut(dest, bb), code_value, sref(src, bb));
                        }
                    }

                    if heavy_row_i >= self.extra_count as usize {
                        ge_column_i += 1;
                        continue;
                    }

                    if ge_limit > fhc {
                        ge_limit = fhc;
                    }
                }

                let ge_row = self.ge_matrix.as_ptr().add(pitch * ge_row_i);
                let mut ge_mask = 1u64 << (pivot_i & 63);
                for bit_j in pivot_i..ge_limit {
                    if *ge_row.add(bit_j >> 6) & ge_mask != 0 {
                        let column_j = self.ge_col_map[bit_j] as usize;
                        let src = self.rec_ptr(column_j);
                        gf256::add_mem(smut(dest, bb), sref(src, bb));
                    }
                    ge_mask = ge_mask.rotate_left(1);
                }
            }
            ge_column_i += 1;
        }
    }

    pub fn back_substitute_above_diagonal(&mut self) {
        let column_count = self.defer_count as usize + self.mix_count as usize;
        let mut pivot_i = column_count - 1;
        let first_heavy_row = self.defer_count as usize + self.dense_count as usize;
        let fhc = self.first_heavy_column;
        let bb = self.block_bytes;
        let pitch = self.ge_pitch;

        // Windowed back-substitution
        if pivot_i >= CAT_ABOVE_WIN_THRESH_5 {
            let (mut w, mut next_check_i) = if pivot_i >= CAT_ABOVE_WIN_THRESH_7 {
                (7usize, CAT_ABOVE_WIN_THRESH_7)
            } else if pivot_i >= CAT_ABOVE_WIN_THRESH_6 {
                (6, CAT_ABOVE_WIN_THRESH_6)
            } else if pivot_i >= CAT_ABOVE_WIN_THRESH_5 {
                (5, CAT_ABOVE_WIN_THRESH_5)
            } else {
                (4, CAT_ABOVE_WIN_THRESH_4)
            };
            let mut win_lim = 1u32 << w;

            let mut win_table = [0usize; CAT_WIN_TABLE_SIZE];
            let jj = fill_win_table(self, &mut win_table, win_lim as usize);

            if jj >= win_lim as usize {
                loop {
                    let backsub_i = pivot_i + 1 - w;

                    // Eliminate upper triangular part above windowed bits:
                    let mut ge_mask = 1u64 << (pivot_i & 63);
                    let mut src_pivot_i = pivot_i;
                    while src_pivot_i > backsub_i {
                        let src_col = self.ge_col_map[src_pivot_i] as usize;
                        let ge_row_i = self.pivots[src_pivot_i] as usize;

                        unsafe {
                            let src = self.rec_ptr(src_col);

                            // If diagonal element is heavy:
                            if ge_row_i >= first_heavy_row && src_pivot_i >= fhc {
                                let heavy_row_i = ge_row_i - first_heavy_row;
                                let heavy_col_i = src_pivot_i - fhc;
                                let code_value =
                                    *self.heavy_row(heavy_row_i).add(heavy_col_i);
                                if code_value != 1 {
                                    gf256::div_mem_inplace(smut(src, bb), code_value);
                                }
                            }

                            for dest_pivot_i in backsub_i..src_pivot_i {
                                let dest_row_i = self.pivots[dest_pivot_i] as usize;
                                if dest_row_i >= first_heavy_row && src_pivot_i >= fhc {
                                    let heavy_row_i = dest_row_i - first_heavy_row;
                                    let heavy_col_i = src_pivot_i - fhc;
                                    let code_value =
                                        *self.heavy_row(heavy_row_i).add(heavy_col_i);
                                    if code_value == 0 {
                                        continue;
                                    }
                                    let dest_col = self.ge_col_map[dest_pivot_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    if code_value == 1 {
                                        gf256::add_mem(smut(dest, bb), sref(src, bb));
                                    } else {
                                        gf256::muladd_mem(smut(dest, bb), code_value, sref(src, bb));
                                    }
                                } else {
                                    let ge_row = self
                                        .ge_matrix
                                        .as_ptr()
                                        .add(pitch * dest_row_i + (src_pivot_i >> 6));
                                    if *ge_row & ge_mask != 0 {
                                        let dest_col = self.ge_col_map[dest_pivot_i] as usize;
                                        let dest = self.rec_ptr(dest_col);
                                        gf256::add_mem(smut(dest, bb), sref(src, bb));
                                    }
                                }
                            }
                        }

                        ge_mask = ge_mask.rotate_right(1);
                        src_pivot_i -= 1;
                    }

                    // Normalize the final diagonal element
                    {
                        let ge_row_i = self.pivots[backsub_i] as usize;
                        if ge_row_i >= first_heavy_row && backsub_i >= fhc {
                            let heavy_row_i = ge_row_i - first_heavy_row;
                            let heavy_col_i = backsub_i - fhc;
                            let code_value = unsafe {
                                *self.heavy_row(heavy_row_i).add(heavy_col_i)
                            };
                            if code_value != 1 {
                                let src_col = self.ge_col_map[backsub_i] as usize;
                                unsafe {
                                    let src = self.rec_ptr(src_col);
                                    gf256::div_mem_inplace(smut(src, bb), code_value);
                                }
                            }
                        }
                    }

                    gen_win_table(self, &mut win_table, backsub_i, w);

                    // If a row above the window may be heavy:
                    if pivot_i >= fhc {
                        for ge_above_i in 0..backsub_i {
                            let ge_row_k = self.pivots[ge_above_i] as usize;
                            if ge_row_k < first_heavy_row {
                                continue;
                            }
                            unsafe {
                                let dest_col = self.ge_col_map[ge_above_i] as usize;
                                let dest = self.rec_ptr(dest_col);
                                let mut ge_column_j = backsub_i;

                                if ge_column_j < fhc {
                                    let mut ge_mask2 = 1u64 << (ge_column_j & 63);
                                    let ge_row = self
                                        .ge_matrix
                                        .as_ptr()
                                        .add(pitch * ge_row_k);
                                    while ge_column_j < fhc && ge_column_j <= pivot_i {
                                        let ge_word = *ge_row.add(ge_column_j >> 6);
                                        if ge_word & ge_mask2 != 0 {
                                            let src_col =
                                                self.ge_col_map[ge_column_j] as usize;
                                            let src = self.rec_ptr(src_col);
                                            gf256::add_mem(smut(dest, bb), sref(src, bb));
                                        }
                                        ge_mask2 = ge_mask2.rotate_left(1);
                                        ge_column_j += 1;
                                    }
                                }

                                let heavy_row_i = ge_row_k - first_heavy_row;
                                let heavy_col_j = ge_column_j - fhc;
                                let heavy_row =
                                    self.heavy_row_mut(heavy_row_i).add(heavy_col_j);
                                while ge_column_j <= pivot_i {
                                    let code_value = *heavy_row;
                                    if code_value != 0 {
                                        let src_col =
                                            self.ge_col_map[ge_column_j] as usize;
                                        let src = self.rec_ptr(src_col);
                                        if code_value == 1 {
                                            gf256::add_mem(smut(dest, bb), sref(src, bb));
                                        } else {
                                            gf256::muladd_mem(
                                                smut(dest, bb),
                                                code_value,
                                                sref(src, bb),
                                            );
                                        }
                                    }
                                    ge_column_j += 1;
                                }
                            }
                        }
                    }

                    // Window table application for non-heavy rows above window
                    let window_row_limit = if pivot_i >= fhc {
                        first_heavy_row
                    } else {
                        0x10000usize
                    };
                    let first_word = backsub_i >> 6;
                    let shift0 = backsub_i & 63;
                    let last_word = pivot_i >> 6;

                    unsafe {
                        if first_word == last_word {
                            for ge_above_i in 0..backsub_i {
                                let ge_row_k = self.pivots[ge_above_i] as usize;
                                if ge_row_k >= window_row_limit {
                                    continue;
                                }
                                let ge_row = self
                                    .ge_matrix
                                    .as_ptr()
                                    .add(pitch * ge_row_k + first_word);
                                let win_bits = ((*ge_row) >> shift0) as u32 & (win_lim - 1);
                                if win_bits != 0 {
                                    let dest_col = self.ge_col_map[ge_above_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    let src = self.rec_ptr(win_table[win_bits as usize]);
                                    gf256::add_mem(smut(dest, bb), sref(src, bb));
                                }
                            }
                        } else {
                            let shift1 = 64 - shift0;
                            for ge_above_i in 0..backsub_i {
                                let ge_row_k = self.pivots[ge_above_i] as usize;
                                if ge_row_k >= window_row_limit {
                                    continue;
                                }
                                let ge_row = self
                                    .ge_matrix
                                    .as_ptr()
                                    .add(pitch * ge_row_k + first_word);
                                let win_bits = (((*ge_row) >> shift0)
                                    | ((*ge_row.add(1)) << shift1)) as u32
                                    & (win_lim - 1);
                                if win_bits != 0 {
                                    let dest_col = self.ge_col_map[ge_above_i] as usize;
                                    let dest = self.rec_ptr(dest_col);
                                    let src = self.rec_ptr(win_table[win_bits as usize]);
                                    gf256::add_mem(smut(dest, bb), sref(src, bb));
                                }
                            }
                        }
                    }

                    pivot_i -= w;
                    if pivot_i < next_check_i {
                        if pivot_i >= CAT_ABOVE_WIN_THRESH_6 {
                            w = 6;
                            next_check_i = CAT_ABOVE_WIN_THRESH_6;
                        } else if pivot_i >= CAT_ABOVE_WIN_THRESH_5 {
                            w = 5;
                            next_check_i = CAT_ABOVE_WIN_THRESH_5;
                        } else if pivot_i >= CAT_ABOVE_WIN_THRESH_4 {
                            w = 4;
                            next_check_i = CAT_ABOVE_WIN_THRESH_4;
                        } else {
                            break;
                        }
                        win_lim = 1 << w;
                    }
                }
            }
        }

        // Scalar back-substitution for remaining pivots
        let mut ge_mask = 1u64 << (pivot_i & 63);
        loop {
            let src_col = self.ge_col_map[pivot_i] as usize;
            let ge_row_i = self.pivots[pivot_i] as usize;

            unsafe {
                let src = self.rec_ptr(src_col);

                // If diagonal element is heavy:
                if ge_row_i >= first_heavy_row && pivot_i >= fhc {
                    let heavy_row_i = ge_row_i - first_heavy_row;
                    let heavy_col_i = pivot_i - fhc;
                    let code_value = *self.heavy_row(heavy_row_i).add(heavy_col_i);
                    if code_value != 1 {
                        gf256::div_mem_inplace(smut(src, bb), code_value);
                    }
                }

                let ge_row = self.ge_matrix.as_ptr().add(pivot_i >> 6);

                for ge_up_i in 0..pivot_i {
                    let up_row_i = self.pivots[ge_up_i] as usize;
                    if up_row_i >= first_heavy_row && pivot_i >= fhc {
                        let heavy_row_i = up_row_i - first_heavy_row;
                        let heavy_col_i = pivot_i - fhc;
                        let code_value =
                            *self.heavy_row(heavy_row_i).add(heavy_col_i);
                        if code_value == 0 {
                            continue;
                        }
                        let dest_col = self.ge_col_map[ge_up_i] as usize;
                        let dest = self.rec_ptr(dest_col);
                        if code_value == 1 {
                            gf256::add_mem(smut(dest, bb), sref(src, bb));
                        } else {
                            gf256::muladd_mem(smut(dest, bb), code_value, sref(src, bb));
                        }
                    } else {
                        if *ge_row.add(pitch * up_row_i) & ge_mask != 0 {
                            let dest_col = self.ge_col_map[ge_up_i] as usize;
                            let dest = self.rec_ptr(dest_col);
                            gf256::add_mem(smut(dest, bb), sref(src, bb));
                        }
                    }
                }
            }

            if pivot_i == 0 {
                break;
            }
            pivot_i -= 1;
            ge_mask = ge_mask.rotate_right(1);
        }
    }

    pub fn substitute(&mut self) {
        let bb = self.block_bytes;
        let input_final = self.input_final_bytes;
        let block_count = self.block_count;
        let mix_count = self.mix_count;
        let mix_next_prime = self.mix_next_prime;
        let block_next_prime = self.block_next_prime;

        let mut row_i = self.peel_head_rows;
        while row_i != LIST_TERM {
            let (dest_column_i, params, next_row) = {
                let row = &self.peel_rows[row_i as usize];
                (
                    row.result_peel_column as usize,
                    row.params,
                    row.next_row,
                )
            };

            unsafe {
                let dest = self.rec_ptr(dest_column_i);
                let input_src = self.inp_ptr(row_i as usize);
                let mix = RowMixIterator::new(&params, mix_count, mix_next_prime);
                let src = self.rec_ptr(block_count as usize + mix.columns[0] as usize);

                let src0 = self.rec_ptr(block_count as usize + mix.columns[1] as usize);
                let src1 = self.rec_ptr(block_count as usize + mix.columns[2] as usize);
                if row_i as usize != block_count as usize - 1 {
                    gf256::xor4set_mem(
                        smut(dest, bb),
                        sref(src, bb),
                        sref(input_src, bb),
                        sref(src0, bb),
                        sref(src1, bb),
                    );
                } else {
                    gf256::addset_mem(
                        smut(dest, input_final),
                        sref(src, input_final),
                        sref(input_src, input_final),
                    );
                    std::ptr::copy_nonoverlapping(
                        src.add(input_final),
                        dest.add(input_final),
                        bb - input_final,
                    );
                    gf256::add2_mem(smut(dest, bb), sref(src0, bb), sref(src1, bb));
                }

                if params.peel_count >= 2 {
                    let mut iter = PeelRowIterator::new(&params, block_count, block_next_prime);
                    let column_0 = iter.get_column() as usize;
                    iter.iterate();
                    let column_1 = iter.get_column() as usize;

                    if column_0 != dest_column_i {
                        let peel0 = self.rec_ptr(column_0);
                        if column_1 != dest_column_i {
                            let peel1 = self.rec_ptr(column_1);
                            gf256::add2_mem(smut(dest, bb), sref(peel0, bb), sref(peel1, bb));
                        } else {
                            gf256::add_mem(smut(dest, bb), sref(peel0, bb));
                        }
                    } else {
                        let peel1 = self.rec_ptr(column_1);
                        gf256::add_mem(smut(dest, bb), sref(peel1, bb));
                    }

                    while iter.iterate() {
                        let column_i = iter.get_column() as usize;
                        if column_i != dest_column_i {
                            let peel_src = self.rec_ptr(column_i);
                            gf256::add_mem(smut(dest, bb), sref(peel_src, bb));
                        }
                    }
                }
            }

            row_i = next_row;
        }
    }
}

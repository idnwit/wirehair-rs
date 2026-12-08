//! Stage (3) Gaussian Elimination — port of WirehairCodec.cpp GE functions.

use super::*;
use crate::gf256;

#[inline(always)]
fn heavy_window_word(bits: u32) -> [u8; 4] {
    // kByteLookup[bits & 15]: byte k = bit k of `bits`
    [
        (bits & 1) as u8,
        ((bits >> 1) & 1) as u8,
        ((bits >> 2) & 1) as u8,
        ((bits >> 3) & 1) as u8,
    ]
}

/// XOR one four-column binary window, scaled by coefficient, into bytes.
/// Byte-identical to AddHeavyWindow: per-lane product has no carries.
#[inline(always)]
fn add_heavy_window(destination: *mut u8, bits: u32, coefficient: u8) {
    let lookup = heavy_window_word(bits);
    unsafe {
        for k in 0..4 {
            if lookup[k] != 0 {
                *destination.add(k) ^= coefficient;
            }
        }
    }
}

impl Codec {
    pub fn setup_triangle(&mut self) {
        let pivot_count = self.defer_count as usize + self.dense_count as usize;
        for pivot_i in 0..pivot_count {
            self.pivots[pivot_i] = pivot_i as u16;
        }
        self.next_pivot = 0;
        self.pivot_count = pivot_count;
        if self.first_heavy_column == 0 {
            self.insert_heavy_rows();
        }
    }

    pub fn insert_heavy_rows(&mut self) {
        let mut first_heavy_pivot = self.pivot_count;
        let column_count = self.defer_count as usize + self.mix_count as usize;
        let first_heavy_row = self.defer_count as usize + self.dense_count as usize;

        let mut pivot_j = self.pivot_count as i64 - 1;
        while pivot_j >= 0 {
            let pivot_j_u = pivot_j as usize;
            let ge_row_j = self.pivots[pivot_j_u] as usize;

            if ge_row_j >= first_heavy_row {
                if pivot_j_u >= self.next_pivot {
                    first_heavy_pivot -= 1;
                    self.pivots[pivot_j_u] = self.pivots[first_heavy_pivot];
                    self.pivots[first_heavy_pivot] = ge_row_j as u16;
                }

                let heavy_row_i = ge_row_j - first_heavy_row;
                let extra_row = self.heavy_row_mut(heavy_row_i);
                let ge_extra_row = self.ge_row(ge_row_j);
                unsafe {
                    for ge_column_j in self.first_heavy_column..column_count {
                        let column_bit =
                            (*ge_extra_row.add(ge_column_j >> 6) >> (ge_column_j & 63)) & 1;
                        *extra_row.add(ge_column_j - self.first_heavy_column) =
                            column_bit as u8;
                    }
                }
            }
            pivot_j -= 1;
        }

        self.first_heavy_pivot = first_heavy_pivot;

        for heavy_i in 0..K_HEAVY_ROWS {
            self.pivots[self.pivot_count + heavy_i] =
                (first_heavy_row + self.extra_count as usize + heavy_i) as u16;
        }
        self.pivot_count += K_HEAVY_ROWS;
    }

    pub fn triangle_non_heavy(&mut self) -> bool {
        let pivot_count = self.pivot_count;
        let first_heavy_column = self.first_heavy_column;
        let pitch = self.ge_pitch;

        let mut pivot_i = self.next_pivot;
        let mut ge_mask = 1u64 << (pivot_i & 63);

        while pivot_i < first_heavy_column {
            let word_offset = pivot_i >> 6;
            let mut found = false;

            for pivot_j in pivot_i..pivot_count {
                let ge_row_j = self.pivots[pivot_j] as usize;
                unsafe {
                    let ge_row = self
                        .ge_matrix
                        .as_ptr()
                        .add(word_offset + pitch * ge_row_j);
                    if *ge_row & ge_mask == 0 {
                        continue;
                    }

                    found = true;
                    self.pivots[pivot_j] = self.pivots[pivot_i];
                    self.pivots[pivot_i] = ge_row_j as u16;

                    let row0 = (*ge_row & !(ge_mask - 1)) ^ ge_mask;

                    for pivot_k in (pivot_j + 1)..pivot_count {
                        let ge_row_k = self.pivots[pivot_k] as usize;
                        let rem_row = self
                            .ge_matrix
                            .as_mut_ptr()
                            .add(word_offset + pitch * ge_row_k);
                        if *rem_row & ge_mask != 0 {
                            *rem_row ^= row0;
                            for ii in 1..(pitch - word_offset) {
                                *rem_row.add(ii) ^= *ge_row.add(ii);
                            }
                        }
                    }
                }
                break;
            }

            if !found {
                self.next_pivot = pivot_i;
                return false;
            }

            ge_mask = ge_mask.rotate_left(1);
            pivot_i += 1;
        }

        self.next_pivot = pivot_i;
        self.insert_heavy_rows();
        true
    }

    pub fn triangle(&mut self) -> bool {
        let first_heavy_column = self.first_heavy_column;

        if self.next_pivot < first_heavy_column && !self.triangle_non_heavy() {
            return false;
        }

        let pivot_count = self.pivot_count;
        let column_count = self.defer_count as usize + self.mix_count as usize;
        let first_heavy_row = self.defer_count as usize + self.dense_count as usize;
        let mut first_heavy_pivot = self.first_heavy_pivot;
        let pitch = self.ge_pitch;
        let fhc = first_heavy_column;

        let mut pivot_i = self.next_pivot;
        let mut ge_mask = 1u64 << (pivot_i & 63);

        while pivot_i < column_count {
            let heavy_col_i = pivot_i - fhc;
            let word_offset = pivot_i >> 6;
            let mut found = false;
            let mut pivot_j = pivot_i;

            // For each remaining GE row that might be the pivot (light rows):
            while pivot_j < first_heavy_pivot {
                let ge_row_j = self.pivots[pivot_j] as usize;
                unsafe {
                    let ge_row = self
                        .ge_matrix
                        .as_ptr()
                        .add(word_offset + pitch * ge_row_j);
                    if *ge_row & ge_mask == 0 {
                        pivot_j += 1;
                        continue;
                    }

                    found = true;
                    self.pivots[pivot_j] = self.pivots[pivot_i];
                    self.pivots[pivot_i] = ge_row_j as u16;

                    let row0 = (*ge_row & !(ge_mask - 1)) ^ ge_mask;

                    let mut pivot_k = pivot_j + 1;

                    // For each remaining light row:
                    while pivot_k < first_heavy_pivot {
                        let ge_row_k = self.pivots[pivot_k] as usize;
                        let rem_row = self
                            .ge_matrix
                            .as_mut_ptr()
                            .add(word_offset + pitch * ge_row_k);
                        if *rem_row & ge_mask != 0 {
                            *rem_row ^= row0;
                            for ii in 1..(pitch - word_offset) {
                                *rem_row.add(ii) ^= *ge_row.add(ii);
                            }
                        }
                        pivot_k += 1;
                    }

                    // For each remaining heavy row:
                    while pivot_k < pivot_count {
                        let ge_row_k = self.pivots[pivot_k] as usize;
                        let heavy_row_k = ge_row_k - first_heavy_row;
                        let rem_row = self.heavy_row_mut(heavy_row_k);
                        let code_value = *rem_row.add(heavy_col_i);
                        if code_value == 0 {
                            pivot_k += 1;
                            continue;
                        }

                        let pivot_row = self.ge_row(ge_row_j);

                        // CAT_HEAVY_WIN_MULT path
                        let odd_count = pivot_i & 3;
                        let mut ge_column_i = pivot_i + 1;
                        let mut temp_mask = ge_mask;

                        // Unroll odd columns (C switch fallthrough):
                        match odd_count {
                            0 => {
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                                ge_column_i += 1;
                                // fallthrough
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                                ge_column_i += 1;
                                // fallthrough
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                            }
                            1 => {
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                                ge_column_i += 1;
                                // fallthrough
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                            }
                            2 => {
                                temp_mask = temp_mask.rotate_left(1);
                                if *pivot_row.add(ge_column_i >> 6) & temp_mask != 0 {
                                    *rem_row.add(ge_column_i - fhc) ^= code_value;
                                }
                            }
                            _ => {}
                        }
                        ge_column_i = pivot_i + (4 - odd_count);

                        let mut word_ptr = rem_row.add(ge_column_i - fhc);

                        while ge_column_i < column_count {
                            let bits = (*pivot_row.add(ge_column_i >> 6)
                                >> (ge_column_i & 63))
                                & 15;
                            add_heavy_window(word_ptr, bits as u32, code_value);
                            ge_column_i += 4;
                            word_ptr = word_ptr.add(4);
                        }

                        pivot_k += 1;
                    }
                }
                break;
            }

            // If not found, then for each remaining heavy pivot:
            if !found {
                while pivot_j < pivot_count {
                    let ge_row_j = self.pivots[pivot_j] as usize;
                    let heavy_row_j = ge_row_j - first_heavy_row;
                    let pivot_row = self.heavy_row_mut(heavy_row_j);
                    let code_value = unsafe { *pivot_row.add(heavy_col_i) };

                    if code_value == 0 {
                        pivot_j += 1;
                        continue;
                    }

                    found = true;
                    self.pivots[pivot_j] = self.pivots[pivot_i];
                    self.pivots[pivot_i] = ge_row_j as u16;

                    if pivot_i < first_heavy_pivot {
                        let temp = self.pivots[first_heavy_pivot];
                        self.pivots[first_heavy_pivot] = self.pivots[pivot_j];
                        self.pivots[pivot_j] = temp;
                        first_heavy_pivot += 1;
                    }

                    let mut pivot_k = pivot_j + 1;
                    if pivot_k < pivot_count {
                        while pivot_k < pivot_count {
                            let ge_row_k = self.pivots[pivot_k] as usize;
                            let heavy_row_k = ge_row_k - first_heavy_row;
                            let rem_row = self.heavy_row_mut(heavy_row_k);
                            let rem_value = unsafe { *rem_row.add(heavy_col_i) };
                            if rem_value == 0 {
                                pivot_k += 1;
                                continue;
                            }
                            let x = gf256::div(rem_value, code_value);
                            unsafe {
                                *rem_row.add(heavy_col_i) = x;
                                let offset = heavy_col_i + 1;
                                gf256::muladd_mem(
                                    smut(rem_row.add(offset), self.heavy_columns - offset),
                                    x,
                                    sref(pivot_row.add(offset), self.heavy_columns - offset),
                                );
                            }
                            pivot_k += 1;
                        }
                    }
                    break;
                }
            }

            if !found {
                self.next_pivot = pivot_i;
                self.first_heavy_pivot = first_heavy_pivot;
                return false;
            }

            ge_mask = ge_mask.rotate_left(1);
            pivot_i += 1;
        }

        true
    }
}

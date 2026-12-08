//! Stage (1) Peeling — port of WirehairCodec.cpp peeling functions.

use super::*;
use crate::gf256;

impl Codec {
    pub fn opportunistic_peeling(&mut self, row_i: u16, row_seed: u32) -> bool {
        self.peel_rows[row_i as usize].recovery_id = row_seed;
        let params = {
            let mut p = PeelRowParameters::default();
            p.initialize(row_seed, self.p_seed, self.block_count, self.mix_count);
            p
        };
        self.peel_rows[row_i as usize].params = params;

        let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);

        let mut unmarked_count: u16 = 0;
        let mut unmarked = [0u16; 2];

        loop {
            let column_i = iter.get_column();
            let refs = &mut self.peel_col_refs[column_i as usize];
            if refs.row_count as usize >= CAT_REF_LIST_MAX {
                self.fix_peel_failure(row_i, column_i);
                return false;
            }
            refs.rows[refs.row_count as usize] = row_i;
            refs.row_count += 1;

            if self.peel_cols[column_i as usize].mark == MARK_TODO {
                unmarked[(unmarked_count & 1) as usize] = column_i;
                unmarked_count += 1;
            }

            if !iter.iterate() {
                break;
            }
        }

        let row = &mut self.peel_rows[row_i as usize];
        row.unmarked_count = unmarked_count;

        match unmarked_count {
            0 => {
                row.next_row = self.defer_head_rows;
                self.defer_head_rows = row_i;
            }
            1 => {
                if !self.solve_with_peel(row_i, unmarked[0]) {
                    return false;
                }
            }
            2 => {
                let row = &mut self.peel_rows[row_i as usize];
                row.unmarked[0] = unmarked[0];
                row.unmarked[1] = unmarked[1];
                self.peel_cols[unmarked[0] as usize].weight2_refs += 1;
                self.peel_cols[unmarked[1] as usize].weight2_refs += 1;
            }
            _ => {}
        }

        true
    }

    pub fn fix_peel_failure(&mut self, row_i: u16, fail_column_i: u16) {
        let params = self.peel_rows[row_i as usize].params;
        let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
        loop {
            let column = iter.get_column();
            if column == fail_column_i {
                break;
            }
            let refs = &mut self.peel_col_refs[column as usize];
            refs.row_count -= 1;
            if !iter.iterate() {
                break;
            }
        }
    }

    pub fn peel_avalanche_on_solve(
        &mut self,
        column_i: u16,
        solved_row_i: u16,
    ) -> bool {
        let mut stack_count: usize = 1;
        self.peel_avalanche[0] = PeelAvalancheFrame {
            column: column_i,
            solved_row: solved_row_i,
            next_ref: 0,
            ref_count: self.peel_col_refs[column_i as usize].row_count,
        };

        while stack_count > 0 {
            let frame = self.peel_avalanche[stack_count - 1];

            // Finish this simulated recursive call.
            if frame.next_ref as usize >= frame.ref_count as usize {
                if frame.solved_row != LIST_TERM {
                    self.peel_cols[frame.column as usize].set_peel_row(frame.solved_row);
                }
                stack_count -= 1;
                continue;
            }

            let active_column_i = frame.column;

            // Update unmarked row count for this referenced row
            let ref_row_i = {
                let idx = frame.next_ref as usize;
                self.peel_avalanche[stack_count - 1].next_ref += 1;
                self.peel_col_refs[active_column_i as usize].rows[idx]
            };

            let unmarked_count = {
                let ref_row = &mut self.peel_rows[ref_row_i as usize];
                ref_row.unmarked_count -= 1;
                ref_row.unmarked_count
            };

            if unmarked_count == 1 {
                let mut new_column_i = self.peel_rows[ref_row_i as usize].unmarked[0];
                if new_column_i == active_column_i {
                    new_column_i = self.peel_rows[ref_row_i as usize].unmarked[1];
                }

                if self.peel_cols[new_column_i as usize].mark == MARK_TODO {
                    if stack_count >= self.block_count as usize {
                        return false;
                    }
                    self.begin_peel_solution(ref_row_i, new_column_i);
                    let child = &mut self.peel_avalanche[stack_count];
                    child.column = new_column_i;
                    child.solved_row = ref_row_i;
                    child.next_ref = 0;
                    child.ref_count = self.peel_col_refs[new_column_i as usize].row_count;
                    stack_count += 1;
                    continue;
                }

                // Deferred(1)
                let row = &mut self.peel_rows[ref_row_i as usize];
                row.next_row = self.defer_head_rows;
                self.defer_head_rows = ref_row_i;
            } else if unmarked_count == 2 {
                let params = self.peel_rows[ref_row_i as usize].params;
                let mut ref_iter =
                    PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
                let mut store_count: u16 = 0;
                loop {
                    let ref_column_i = ref_iter.get_column();
                    if self.peel_cols[ref_column_i as usize].mark == MARK_TODO {
                        self.peel_rows[ref_row_i as usize].unmarked[store_count as usize] =
                            ref_column_i;
                        store_count += 1;
                        self.peel_cols[ref_column_i as usize].weight2_refs += 1;
                    }
                    if !ref_iter.iterate() {
                        break;
                    }
                }

                if store_count <= 1 {
                    self.peel_rows[ref_row_i as usize].unmarked_count = 0;
                    if store_count == 1 {
                        let new_column_i =
                            self.peel_rows[ref_row_i as usize].unmarked[0];
                        if stack_count >= self.block_count as usize {
                            return false;
                        }
                        self.begin_peel_solution(ref_row_i, new_column_i);
                        let child = &mut self.peel_avalanche[stack_count];
                        child.column = new_column_i;
                        child.solved_row = ref_row_i;
                        child.next_ref = 0;
                        child.ref_count =
                            self.peel_col_refs[new_column_i as usize].row_count;
                        stack_count += 1;
                        continue;
                    }

                    // Deferred(2)
                    let row = &mut self.peel_rows[ref_row_i as usize];
                    row.next_row = self.defer_head_rows;
                    self.defer_head_rows = ref_row_i;
                }
            }
        }

        true
    }

    pub fn begin_peel_solution(&mut self, row_i: u16, column_i: u16) {
        self.peel_cols[column_i as usize].mark = MARK_PEEL;
        self.peel_rows[row_i as usize].result_peel_column = column_i;

        if let Some(tail_i) = self.peel_tail_rows {
            self.peel_rows[tail_i as usize].next_row = row_i;
        } else {
            self.peel_head_rows = row_i;
        }
        self.peel_rows[row_i as usize].next_row = LIST_TERM;
        self.peel_tail_rows = Some(row_i);
        self.peel_rows[row_i as usize].result_is_copied = 0;
    }

    pub fn solve_with_peel(&mut self, row_i: u16, column_i: u16) -> bool {
        self.begin_peel_solution(row_i, column_i);
        self.peel_avalanche_on_solve(column_i, row_i)
    }

    pub fn greedy_peeling(&mut self) -> bool {
        self.defer_head_columns = LIST_TERM;
        self.defer_count = 0;

        let block_count = self.block_count;

        loop {
            let mut best_column_i = LIST_TERM;
            let mut best_w2_refs: u32 = 0;
            let mut best_row_count: u32 = 0;

            for column_i in 0..block_count {
                let column = &self.peel_cols[column_i as usize];
                if column.mark == MARK_TODO {
                    let w2_refs = column.weight2_refs as u32;
                    if w2_refs >= best_w2_refs {
                        let row_count =
                            self.peel_col_refs[column_i as usize].row_count as u32;
                        if w2_refs > best_w2_refs || row_count >= best_row_count {
                            best_column_i = column_i;
                            best_w2_refs = w2_refs;
                            best_row_count = row_count;
                        }
                    }
                }
            }

            if best_column_i == LIST_TERM {
                break;
            }

            let best_column = &mut self.peel_cols[best_column_i as usize];
            best_column.mark = MARK_DEFER;
            self.defer_count += 1;
            best_column.next = self.defer_head_columns;
            self.defer_head_columns = best_column_i;

            if !self.peel_avalanche_on_solve(best_column_i, LIST_TERM) {
                return false;
            }
        }

        true
    }
}

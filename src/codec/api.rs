//! Codec drivers, memory management, encoder/decoder API —
//! port of WirehairCodec.cpp setup + mode sections.

use super::*;
use crate::gf256;
use crate::tools::*;

const K_RECEIVED_PACKET_EXTRA_LIMIT: u32 = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PacketLookup {
    New,
    Existing,
    Full,
}

fn is_dense_count_valid(dense_count: u32) -> bool {
    dense_count > 0 && dense_count <= CAT_MAX_DENSE_ROWS as u32
}

impl Codec {
    //---- Small helpers -----------------------------------------------------

    pub fn override_seeds(&mut self, dense_count: u16, p_seed: u16, d_seed: u16) {
        self.dense_count = dense_count;
        self.p_seed = p_seed as u32;
        self.d_seed = d_seed as u32;
        self.seed_override = true;
    }

    pub fn block_bytes_u32(&self) -> u32 {
        self.block_bytes as u32
    }

    pub fn can_encode(&self) -> bool {
        self.mode == Mode::Encoder || self.mode == Mode::Converted
    }

    pub fn can_decode(&self) -> bool {
        self.mode == Mode::Decoder || self.mode == Mode::DecodeComplete
    }

    //---- ChooseMatrix ------------------------------------------------------

    pub fn choose_matrix(&mut self, message_bytes: u64, block_bytes: u32) -> WirehairResult {
        let seed_override = self.seed_override;
        self.seed_override = false;

        if message_bytes < 1 || block_bytes < 1 {
            return WirehairResult::InvalidInput;
        }
        if block_bytes > 0x7FFF_FFFF {
            return WirehairResult::InvalidInput;
        }

        self.block_bytes = block_bytes as usize;
        let block_count_wide = message_bytes / self.block_bytes as u64
            + u64::from(message_bytes % self.block_bytes as u64 != 0);

        if block_count_wide < CAT_WIREHAIR_MIN_N as u64 {
            return WirehairResult::BadInputSmallN;
        }
        if block_count_wide > CAT_WIREHAIR_MAX_N as u64 {
            return WirehairResult::BadInputLargeN;
        }

        self.block_count = block_count_wide as u16;
        self.block_next_prime = next_prime16(self.block_count);

        if !seed_override {
            self.dense_count = get_dense_count(self.block_count as u32);
            if self.wire_profile == WireProfile::LegacyPreFixup {
                self.d_seed = get_dense_seed_pre_fixup(
                    self.block_count as u32,
                    self.dense_count,
                ) as u32;
                self.p_seed = get_peel_seed_pre_fixup(self.block_count as u32) as u32;
            } else {
                self.d_seed = get_dense_seed(
                    self.block_count as u32,
                    self.dense_count,
                ) as u32;
                self.p_seed = get_peel_seed(self.block_count as u32) as u32;
            }
        }

        if !is_dense_count_valid(self.dense_count as u32) {
            return WirehairResult::InvalidInput;
        }

        self.mix_count = self.dense_count + K_HEAVY_ROWS as u16;
        self.mix_next_prime = next_prime16(self.mix_count);

        self.peel_head_rows = LIST_TERM;
        self.peel_tail_rows = None;
        self.defer_head_rows = LIST_TERM;

        WirehairResult::Success
    }

    //---- SolveMatrix -------------------------------------------------------

    pub fn solve_matrix(&mut self) -> WirehairResult {
        if !self.greedy_peeling() {
            return WirehairResult::Error;
        }
        if !self.allocate_matrix() {
            return WirehairResult::Oom;
        }
        self.set_deferred_columns();
        self.set_mixing_columns_for_deferred_rows();
        self.peel_diagonal();
        self.copy_deferred_rows();
        self.multiply_dense_rows();
        self.set_heavy_rows();
        add_invertible_gf2_matrix(
            &mut self.ge_matrix,
            self.defer_count as u32,
            self.ge_pitch as u32,
            self.dense_count as u32,
        );
        if let Ok(path) = std::env::var("WH_DUMP_MID") {
            self.dump_mid(&path);
        }
        self.setup_triangle();
        if !self.triangle() {
            return WirehairResult::NeedMore;
        }
        if let Ok(path) = std::env::var("WH_DUMP_TRI") {
            self.dump_tri(&path);
        }
        WirehairResult::Success
    }

    pub fn generate_recovery_blocks(&mut self) {
        self.initialize_column_values();
        self.multiply_dense_values();
        self.add_subdiagonal_values();
        self.back_substitute_above_diagonal();
        self.substitute();
        self.recovery_ready = true;
    }

    #[doc(hidden)]
    pub fn dump_mid(&self, path: &str) {
        use std::fmt::Write as _;
        let mut o = String::new();
        writeln!(
            o,
            "MID ge_pitch={} ge_rows={} ge_cols={} fhc={} fhp={} pivots={} next={} hp={} hr={} hc={} dense={} defer={} mix={} extra={} bc={} bb={} dseed={}",
            self.ge_pitch, self.ge_rows, self.ge_cols, self.first_heavy_column,
            self.first_heavy_pivot, self.pivot_count, self.next_pivot,
            self.heavy_pitch, self.heavy_rows, self.heavy_columns,
            self.dense_count, self.defer_count, self.mix_count, self.extra_count,
            self.block_count, self.block_bytes, self.d_seed
        )
        .unwrap();
        let pitch = self.ge_pitch;
        for r in 0..self.ge_rows {
            write!(o, "MGE {} ", r).unwrap();
            for j in 0..pitch {
                write!(o, "{:016x}", unsafe { *self.ge_matrix.as_ptr().add(r * pitch + j) }).unwrap();
            }
            o.push('\n');
        }
        let hp = self.heavy_pitch;
        for r in 0..self.heavy_rows {
            write!(o, "MHV {} ", r).unwrap();
            for j in 0..hp {
                write!(o, "{:02x}", unsafe { *self.heavy_matrix.as_ptr().add(r * hp + j) }).unwrap();
            }
            o.push('\n');
        }
        std::fs::write(path, o).unwrap();
    }

    #[doc(hidden)]
    pub fn dump_tri(&self, path: &str) {
        use std::fmt::Write as _;
        let mut o = String::new();
        writeln!(
            o,
            "TRI ge_pitch={} ge_rows={} ge_cols={} fhc={} fhp={} pivots={} next={} hp={} hr={} hc={} dense={} defer={} mix={} extra={} bc={} bb={}",
            self.ge_pitch, self.ge_rows, self.ge_cols, self.first_heavy_column,
            self.first_heavy_pivot, self.pivot_count, self.next_pivot,
            self.heavy_pitch, self.heavy_rows, self.heavy_columns,
            self.dense_count, self.defer_count, self.mix_count, self.extra_count,
            self.block_count, self.block_bytes
        )
        .unwrap();
        for i in 0..self.pivot_count {
            writeln!(o, "TPIV {} {}", i, self.pivots[i]).unwrap();
        }
        let pitch = self.ge_pitch;
        for r in 0..self.ge_rows {
            write!(o, "TGE {} ", r).unwrap();
            for j in 0..pitch {
                write!(o, "{:016x}", unsafe { *self.ge_matrix.as_ptr().add(r * pitch + j) }).unwrap();
            }
            o.push('\n');
        }
        let hp = self.heavy_pitch;
        for r in 0..self.heavy_rows {
            write!(o, "THV {} ", r).unwrap();
            for j in 0..hp {
                write!(o, "{:02x}", unsafe { *self.heavy_matrix.as_ptr().add(r * hp + j) }).unwrap();
            }
            o.push('\n');
        }
        std::fs::write(path, o).unwrap();
    }

    //---- Memory management -------------------------------------------------

    pub fn allocate_input(&mut self) -> bool {
        let size_bytes =
            (self.block_count as usize + self.extra_count as usize) * self.block_bytes;
        if self.input_blocks.len() < size_bytes {
            self.input_blocks = vec![0u8; size_bytes];
        }
        true
    }

    pub fn allocate_matrix(&mut self) -> bool {
        let ge_cols = self.defer_count as usize + self.mix_count as usize;
        let ge_rows = self.defer_count as usize
            + self.dense_count as usize
            + self.extra_count as usize
            + 1;
        let ge_pitch = (ge_cols + 63) / 64;
        let ge_matrix_words = ge_rows * ge_pitch;

        let compress_rows = self.block_count as usize;
        let compress_matrix_words = compress_rows * ge_pitch;

        let pivot_count = ge_cols + self.extra_count as usize;

        let heavy_rows = K_HEAVY_ROWS + self.extra_count as usize;
        let heavy_cols = self.mix_count as usize;
        let heavy_cols = heavy_cols.min(K_HEAVY_COLS);
        let heavy_pitch = (heavy_cols + 3 + 3) & !3;
        let heavy_bytes = heavy_pitch * heavy_rows;

        self.ge_pitch = ge_pitch;
        self.ge_rows = ge_rows;
        self.ge_cols = ge_cols;
        self.compress_matrix = vec![0u64; compress_matrix_words];
        self.ge_matrix = vec![0u64; ge_matrix_words];
        self.heavy_pitch = heavy_pitch;
        self.heavy_rows = heavy_rows;
        self.heavy_columns = heavy_cols;
        self.first_heavy_column = self.defer_count as usize + self.mix_count as usize - heavy_cols;
        self.heavy_matrix = vec![0u8; heavy_bytes];
        self.pivots = vec![0u16; pivot_count];
        self.pivot_count = 0;
        self.ge_row_map = vec![LIST_TERM; pivot_count];
        self.ge_col_map = vec![0u16; ge_cols];
        true
    }

    pub fn allocate_workspace(&mut self) -> bool {
        let recovery_rows = self.block_count as usize + self.mix_count as usize + 1;
        let recovery_size = recovery_rows * self.block_bytes;
        let row_count = self.block_count as usize + self.extra_count as usize;
        let column_count = self.block_count as usize;

        self.recovery_blocks = vec![0u8; recovery_size];
        self.recovery_rows = recovery_rows as u32;

        self.peel_rows = vec![PeelRow::default(); row_count];
        self.peel_cols = vec![PeelColumn::default(); column_count];
        self.peel_col_refs = vec![PeelRefs::default(); column_count];
        self.peel_avalanche = vec![PeelAvalancheFrame::default(); column_count];
        self.original_row = vec![LIST_TERM; column_count];
        self.copied_original = vec![0u8; row_count];

        if self.received_packet_limit > 0 {
            let mut slots = 1u32;
            let minimum = self.received_packet_limit * 2;
            while slots < minimum {
                slots <<= 1;
            }
            self.received_packet_slots = slots;
            self.received_packets = vec![ReceivedPacketRecord::default(); slots as usize];
        } else {
            self.received_packet_slots = 0;
            self.received_packets = Vec::new();
        }
        self.received_packet_count = 0;

        for ii in 0..column_count {
            self.peel_col_refs[ii].row_count = 0;
            self.peel_cols[ii].weight2_refs = 0;
            self.peel_cols[ii].mark = MARK_TODO;
            self.original_row[ii] = LIST_TERM;
        }
        true
    }

    //---- Encoder -----------------------------------------------------------

    pub fn initialize_encoder(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
    ) -> WirehairResult {
        self.mode = Mode::Failed;
        let result = self.choose_matrix(message_bytes, block_bytes);
        if result == WirehairResult::Success {
            let mut partial_final_bytes = (message_bytes % self.block_bytes as u64) as usize;
            if partial_final_bytes == 0 {
                partial_final_bytes = self.block_bytes;
            }
            self.decode_complete = false;
            self.decode_failed = false;
            self.recovery_ready = false;
            self.input_final_bytes = partial_final_bytes;
            self.output_final_bytes = self.block_bytes;
            self.extra_count = 0;
            self.received_packet_limit = 0;
            self.original_out_of_order = false;
            if !self.allocate_workspace() {
                return WirehairResult::Oom;
            }
            self.mode = Mode::Encoder;
        }
        result
    }

    /// Feed the message to the encoder. `copy_input` is accepted for API
    /// parity; input is always staged into the owned buffer (identical output).
    pub fn encode_feed(&mut self, message_in: &[u8], _copy_input: bool) -> WirehairResult {
        if self.mode != Mode::Encoder {
            self.mode = Mode::Failed;
            return WirehairResult::InvalidInput;
        }

        if !self.allocate_input() {
            self.mode = Mode::Failed;
            return WirehairResult::Oom;
        }

        let message_bytes = (self.block_count as usize - 1) * self.block_bytes
            + self.input_final_bytes;
        if message_in.len() < message_bytes {
            self.mode = Mode::Failed;
            return WirehairResult::InvalidInput;
        }
        self.input_blocks[..message_bytes].copy_from_slice(&message_in[..message_bytes]);
        if self.input_final_bytes < self.block_bytes {
            let pad_start = (self.block_count as usize - 1) * self.block_bytes
                + self.input_final_bytes;
            for b in &mut self.input_blocks[pad_start..pad_start + (self.block_bytes - self.input_final_bytes)] {
                *b = 0;
            }
        }

        for id in 0..self.block_count {
            if !self.opportunistic_peeling(id, id as u32) {
                self.mode = Mode::Failed;
                return WirehairResult::BadPeelSeed;
            }
        }

        match self.solve_matrix() {
            WirehairResult::Success => {
                self.generate_recovery_blocks();
                WirehairResult::Success
            }
            WirehairResult::NeedMore => {
                self.mode = Mode::Failed;
                WirehairResult::BadPeelSeed
            }
            r => {
                self.mode = Mode::Failed;
                r
            }
        }
    }

    pub fn encode_feed_matrix_only(&mut self) -> WirehairResult {
        if self.input_blocks.is_empty() {
            if !self.allocate_input() {
                return WirehairResult::Oom;
            }
            let n = self.block_count as usize * self.block_bytes;
            self.input_blocks[..n].fill(0);
        }
        for id in 0..self.block_count {
            if !self.opportunistic_peeling(id, id as u32) {
                return WirehairResult::BadPeelSeed;
            }
        }
        match self.solve_matrix() {
            WirehairResult::Success => WirehairResult::Success,
            WirehairResult::NeedMore => WirehairResult::BadPeelSeed,
            r => r,
        }
    }

    /// Encode one block. Returns bytes written (0 on failure).
    pub fn encode(&mut self, block_id: u32, block_out: &mut [u8]) -> u32 {
        if block_out.is_empty() || !self.can_encode() {
            return 0;
        }

        let copy_bytes = if block_id == self.block_count as u32 - 1 {
            self.input_final_bytes
        } else {
            self.block_bytes
        };
        if (block_out.len() as u32) < copy_bytes as u32 {
            return 0;
        }

        if block_id < self.block_count as u32 && !self.original_out_of_order {
            let src = self.inp_ptr(block_id as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(src, block_out.as_mut_ptr(), copy_bytes);
            }
            return copy_bytes as u32;
        }

        let params = {
            let mut p = PeelRowParameters::default();
            p.initialize(block_id, self.p_seed, self.block_count, self.mix_count);
            p
        };
        let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
        let mix = RowMixIterator::new(&params, self.mix_count, self.mix_next_prime);

        let peel_0 = iter.get_column() as usize;
        let bb = self.block_bytes;

        unsafe {
            let data_out = block_out.as_mut_ptr();
            let first = self.rec_ptr(peel_0);
            let mix0_src = self.rec_ptr(self.block_count as usize + mix.columns[0] as usize);

            if iter.iterate() {
                let peel_1 = iter.get_column() as usize;
                gf256::addset_mem(
                    smut(data_out, copy_bytes),
                    sref(first, copy_bytes),
                    sref(self.rec_ptr(peel_1), copy_bytes),
                );
                while iter.iterate() {
                    let peel_x = iter.get_column() as usize;
                    let src = self.rec_ptr(peel_x);
                    gf256::add_mem(smut(data_out, copy_bytes), sref(src, copy_bytes));
                }
                let m0 = self.rec_ptr(self.block_count as usize + mix.columns[0] as usize);
                gf256::add_mem(smut(data_out, copy_bytes), sref(m0, copy_bytes));
            } else {
                gf256::addset_mem(
                    smut(data_out, copy_bytes),
                    sref(first, copy_bytes),
                    sref(mix0_src, copy_bytes),
                );
            }

            let mix1_src = self.rec_ptr(self.block_count as usize + mix.columns[1] as usize);
            let mix2_src = self.rec_ptr(self.block_count as usize + mix.columns[2] as usize);
            gf256::add2_mem(
                smut(data_out, copy_bytes),
                sref(mix1_src, copy_bytes),
                sref(mix2_src, copy_bytes),
            );
        }

        copy_bytes as u32
    }

    pub fn detach_input(&mut self) -> WirehairResult {
        if !self.can_encode() || !self.recovery_ready {
            return WirehairResult::InvalidInput;
        }
        self.input_blocks = Vec::new();
        self.original_out_of_order = true;
        WirehairResult::Success
    }

    //---- Decoder -----------------------------------------------------------

    pub fn initialize_decoder(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
    ) -> WirehairResult {
        self.mode = Mode::Failed;
        let result = self.choose_matrix(message_bytes, block_bytes);
        if result != WirehairResult::Success {
            return result;
        }

        let mut partial_final_bytes = (message_bytes % self.block_bytes as u64) as usize;
        if partial_final_bytes == 0 {
            partial_final_bytes = self.block_bytes;
        }

        self.row_count = 0;
        self.decode_complete = false;
        self.decode_failed = false;
        self.recovery_ready = false;
        self.output_final_bytes = partial_final_bytes;
        self.input_final_bytes = self.block_bytes;
        self.extra_count = CAT_MAX_EXTRA_ROWS;
        self.received_packet_limit =
            self.block_count as u32 + K_RECEIVED_PACKET_EXTRA_LIMIT;
        self.received_id_hash_salt = new_packet_id_hash_salt();
        self.all_original = true;
        self.original_out_of_order = true;

        if !self.allocate_input() {
            return WirehairResult::Oom;
        }
        if !self.allocate_workspace() {
            return WirehairResult::Oom;
        }
        self.mode = Mode::Decoder;
        result
    }

    pub fn initialize_encoder_from_decoder(&mut self) -> WirehairResult {
        if self.mode != Mode::DecodeComplete || self.row_count < self.block_count {
            return WirehairResult::InvalidInput;
        }

        if self.all_original {
            match self.solve_matrix() {
                WirehairResult::Success => {
                    self.generate_recovery_blocks();
                }
                WirehairResult::NeedMore => {
                    self.mode = Mode::Failed;
                    return WirehairResult::BadPeelSeed;
                }
                r => {
                    self.mode = Mode::Failed;
                    return r;
                }
            }
        }

        self.input_final_bytes = self.output_final_bytes;
        for id in 0..self.block_count as usize {
            self.original_row[id] = LIST_TERM;
        }
        self.mode = Mode::Converted;
        WirehairResult::Success
    }

    fn find_received_packet(
        &mut self,
        block_id: u32,
    ) -> (PacketLookup, Option<usize>) {
        if self.received_packets.is_empty() || self.received_packet_slots == 0 {
            return (PacketLookup::Full, None);
        }
        let mask = self.received_packet_slots - 1;
        let mut slot = packet_id_hash(block_id, self.received_id_hash_salt) & mask;
        for _ in 0..self.received_packet_slots {
            let record = &self.received_packets[slot as usize];
            if record.occupied == 0 {
                return (
                    if self.received_packet_count >= self.received_packet_limit {
                        PacketLookup::Full
                    } else {
                        PacketLookup::New
                    },
                    Some(slot as usize),
                );
            }
            if record.block_id == block_id {
                return (PacketLookup::Existing, Some(slot as usize));
            }
            slot = (slot + 1) & mask;
        }
        (PacketLookup::Full, None)
    }

    fn remember_received_packet(
        &mut self,
        slot: usize,
        block_id: u32,
        hash0: u64,
        hash1: u64,
    ) {
        if self.received_packet_count >= self.received_packet_limit {
            return;
        }
        let record = &mut self.received_packets[slot];
        if record.occupied != 0 {
            return;
        }
        record.hash0 = hash0;
        record.hash1 = hash1;
        record.block_id = block_id;
        record.occupied = 1;
        self.received_packet_count += 1;
    }

    pub fn decode_feed(&mut self, block_id: u32, block_in: &[u8]) -> WirehairResult {
        if self.mode != Mode::Decoder && self.mode != Mode::DecodeComplete {
            return WirehairResult::InvalidInput;
        }

        let is_final_block = block_id as u64 + 1 == self.block_count as u64;
        if is_final_block {
            let final_bytes = self.output_final_bytes;
            if final_bytes > block_in.len() {
                return WirehairResult::InvalidInput;
            }
        } else if self.block_bytes != block_in.len() {
            return WirehairResult::InvalidInput;
        }

        if self.decode_failed {
            self.mode = Mode::Failed;
            return WirehairResult::InvalidInput;
        }

        let identity_bytes = if is_final_block {
            self.output_final_bytes
        } else {
            self.block_bytes
        };
        let (lookup, slot) = self.find_received_packet(block_id);
        let slot = match slot {
            Some(s) => s,
            None => return WirehairResult::ExtraInsufficient,
        };

        let (hash0, hash1) = packet_fingerprint128(&block_in[..identity_bytes]);

        match lookup {
            PacketLookup::Existing => {
                let record = &self.received_packets[slot];
                if record.hash0 != hash0 || record.hash1 != hash1 {
                    return WirehairResult::InvalidInput;
                }
                return if self.mode == Mode::DecodeComplete || self.decode_complete {
                    WirehairResult::Success
                } else {
                    WirehairResult::NeedMore
                };
            }
            PacketLookup::Full => return WirehairResult::ExtraInsufficient,
            PacketLookup::New => {}
        }

        if self.mode == Mode::DecodeComplete || self.decode_complete {
            self.remember_received_packet(slot, block_id, hash0, hash1);
            return WirehairResult::Success;
        }

        if block_id >= self.block_count as u32 {
            self.all_original = false;
        }

        let row_i = self.row_count;

        if row_i >= self.block_count {
            let result = self.resume_solve_matrix(block_id, Some(block_in));
            if result == WirehairResult::Success || result == WirehairResult::NeedMore {
                self.remember_received_packet(slot, block_id, hash0, hash1);
            }
            if result == WirehairResult::Success {
                self.generate_recovery_blocks();
                self.decode_complete = true;
                self.mode = Mode::DecodeComplete;
            } else if result != WirehairResult::NeedMore {
                self.decode_failed = true;
                self.mode = Mode::Failed;
            }
            return result;
        }

        if !self.opportunistic_peeling(row_i, block_id) {
            return WirehairResult::NeedMore;
        }

        unsafe {
            let dest = self.inp_ptr(row_i as usize);
            if is_final_block {
                let final_bytes = self.output_final_bytes;
                std::ptr::copy_nonoverlapping(
                    block_in.as_ptr(),
                    dest,
                    final_bytes,
                );
                std::ptr::write_bytes(
                    dest.add(final_bytes),
                    0,
                    self.block_bytes - final_bytes,
                );
            } else {
                std::ptr::copy_nonoverlapping(
                    block_in.as_ptr(),
                    dest,
                    self.block_bytes,
                );
            }
        }

        if block_id < self.block_count as u32 {
            self.original_row[block_id as usize] = row_i;
        }
        self.row_count += 1;
        self.remember_received_packet(slot, block_id, hash0, hash1);

        if self.row_count != self.block_count {
            return WirehairResult::NeedMore;
        }

        if self.all_original {
            if !self.is_all_original_data() {
                self.all_original = false;
                self.decode_failed = true;
                self.mode = Mode::Failed;
                return WirehairResult::InvalidInput;
            }
            self.decode_complete = true;
            self.mode = Mode::DecodeComplete;
            return WirehairResult::Success;
        }

        match self.solve_matrix() {
            WirehairResult::Success => {
                self.generate_recovery_blocks();
                self.decode_complete = true;
                self.mode = Mode::DecodeComplete;
                WirehairResult::Success
            }
            WirehairResult::NeedMore => WirehairResult::NeedMore,
            r => {
                self.decode_failed = true;
                self.mode = Mode::Failed;
                r
            }
        }
    }

    pub fn decode_feed_matrix_only(&mut self, block_id: u32) -> WirehairResult {
        if self.row_count == 0 && !self.input_blocks.is_empty() {
            let n = (self.block_count as usize + self.extra_count as usize) * self.block_bytes;
            self.input_blocks[..n].fill(0);
        }

        if self.decode_complete {
            return WirehairResult::Success;
        }
        if self.decode_failed {
            return WirehairResult::InvalidInput;
        }

        if block_id >= self.block_count as u32 {
            self.all_original = false;
        }

        let row_i = self.row_count;

        if row_i >= self.block_count {
            let result = self.resume_solve_matrix(block_id, None);
            if result == WirehairResult::Success {
                self.decode_complete = true;
            }
            return result;
        }

        if !self.opportunistic_peeling(row_i, block_id) {
            return WirehairResult::NeedMore;
        }
        self.row_count += 1;

        if self.row_count != self.block_count {
            return WirehairResult::NeedMore;
        }

        if self.all_original {
            if !self.is_all_original_data() {
                self.all_original = false;
                self.decode_failed = true;
                return WirehairResult::InvalidInput;
            }
            self.decode_complete = true;
            return WirehairResult::Success;
        }

        match self.solve_matrix() {
            WirehairResult::Success => {
                self.decode_complete = true;
                WirehairResult::Success
            }
            r => r,
        }
    }

    fn is_all_original_data(&mut self) -> bool {
        // Use recovery block memory as scratch (not yet materialized)
        let n = self.block_count as usize;
        self.recovery_blocks[..n].fill(0);
        let mut seen_rows = 0usize;
        for row_i in 0..self.row_count as usize {
            let id = self.peel_rows[row_i].recovery_id as usize;
            if id < self.block_count as usize && self.recovery_blocks[id] == 0 {
                self.recovery_blocks[id] = 1;
                seen_rows += 1;
            }
        }
        seen_rows >= self.block_count as usize
    }

    //---- ResumeSolveMatrix -------------------------------------------------

    pub fn resume_solve_matrix(
        &mut self,
        id: u32,
        data: Option<&[u8]>,
    ) -> WirehairResult {
        self.resume_solve_matrix_internal(id, data, data.is_some())
    }

    pub fn resume_solve_matrix_no_data(&mut self, id: u32) -> WirehairResult {
        self.resume_solve_matrix_internal(id, None, false)
    }

    fn resume_solve_matrix_internal(
        &mut self,
        id: u32,
        data: Option<&[u8]>,
        copy_data: bool,
    ) -> WirehairResult {
        if copy_data && data.is_none() {
            return WirehairResult::InvalidInput;
        }
        if self.ge_matrix.is_empty() || self.ge_row_map.is_empty() || self.pivots.is_empty() {
            return WirehairResult::InvalidInput;
        }

        let mut replacing_row = false;
        let (row_i, ge_row_i);
        let mut new_pivot_i = 0usize;

        if self.row_count as usize >= self.block_count as usize + self.extra_count as usize {
            replacing_row = true;
            let first_heavy_row =
                self.defer_count as usize + self.dense_count as usize;
            new_pivot_i = 0usize;
            let mut found = false;
            for pivot_i in self.next_pivot..self.pivot_count {
                let ge_row_k = self.pivots[pivot_i] as usize;
                if ge_row_k >= first_heavy_row
                    && ge_row_k < first_heavy_row + self.extra_count as usize
                {
                    new_pivot_i = pivot_i;
                    found = true;
                    break;
                }
            }
            let _ = found;
            if new_pivot_i == 0 {
                return WirehairResult::ExtraInsufficient;
            }
            ge_row_i = self.pivots[new_pivot_i] as usize;
            row_i = self.ge_row_map[ge_row_i] as usize;
        } else {
            new_pivot_i = self.pivot_count;
            self.pivot_count += 1;
            row_i = self.row_count as usize;
            self.row_count += 1;
            ge_row_i = self.defer_count as usize
                + self.dense_count as usize
                + row_i
                - self.block_count as usize;
            self.ge_row_map[ge_row_i] = row_i as u16;
            self.pivots[new_pivot_i] = ge_row_i as u16;
        }

        if replacing_row {
            let replaced_id = self.peel_rows[row_i].recovery_id;
            if (replaced_id as usize) < self.block_count as usize
                && self.original_row[replaced_id as usize] == row_i as u16
            {
                self.original_row[replaced_id as usize] = LIST_TERM;
            }
        }
        self.peel_rows[row_i].recovery_id = id;
        if (id as usize) < self.block_count as usize {
            self.original_row[id as usize] = row_i as u16;
        }

        if copy_data {
            if let Some(d) = data {
                unsafe {
                    let dest = self.inp_ptr(row_i);
                    if id != self.block_count as u32 - 1 {
                        std::ptr::copy_nonoverlapping(d.as_ptr(), dest, self.block_bytes);
                    } else {
                        std::ptr::copy_nonoverlapping(
                            d.as_ptr(),
                            dest,
                            self.output_final_bytes,
                        );
                        std::ptr::write_bytes(
                            dest.add(self.output_final_bytes),
                            0,
                            self.block_bytes - self.output_final_bytes,
                        );
                    }
                }
            }
        }

        // Generate new GE row
        let pitch = self.ge_pitch;
        let ge_row_base = ge_row_i * pitch;
        for w in &mut self.ge_matrix[ge_row_base..ge_row_base + pitch] {
            *w = 0;
        }

        let mut params = PeelRowParameters::default();
        params.initialize(id, self.p_seed, self.block_count, self.mix_count);
        self.peel_rows[row_i].params = params;

        let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
        let mix = RowMixIterator::new(&params, self.mix_count, self.mix_next_prime);

        unsafe {
            let ge_new_row = self.ge_matrix.as_mut_ptr().add(ge_row_base);

            // Mixing bits
            for k in 0..3 {
                let ge_column_i = self.defer_count as usize + mix.columns[k] as usize;
                *ge_new_row.add(ge_column_i >> 6) ^= 1u64 << (ge_column_i & 63);
            }

            // Peeled bits
            loop {
                let column = iter.get_column() as usize;
                let col = &self.peel_cols[column];
                if col.mark == MARK_PEEL {
                    let row_k = col.peel_row() as usize;
                    let ge_src_row = self.compress_matrix.as_ptr().add(row_k * pitch);
                    for ii in 0..pitch {
                        *ge_new_row.add(ii) ^= *ge_src_row.add(ii);
                    }
                } else {
                    let ge_column_k = col.ge_column() as usize;
                    *ge_new_row.add(ge_column_k >> 6) ^= 1u64 << (ge_column_k & 63);
                }
                if !iter.iterate() {
                    break;
                }
            }

            // Eliminate using previous pivots (light columns)
            let mut ge_mask = 1u64;
            let mut pivot_j = 0usize;
            let light_limit = self.next_pivot.min(self.first_heavy_column);
            while pivot_j < light_limit {
                let word_offset = pivot_j >> 6;
                let rem_row = ge_new_row.add(word_offset);
                if *rem_row & ge_mask != 0 {
                    let ge_row_j = self.pivots[pivot_j] as usize;
                    let ge_pivot_row =
                        self.ge_matrix.as_ptr().add(word_offset + pitch * ge_row_j);
                    let row0 = (*ge_pivot_row & !(ge_mask - 1)) ^ ge_mask;
                    *rem_row ^= row0;
                    for ii in 1..(pitch - word_offset) {
                        *rem_row.add(ii) ^= *ge_pivot_row.add(ii);
                    }
                }
                ge_mask = ge_mask.rotate_left(1);
                pivot_j += 1;
            }

            if self.next_pivot < self.first_heavy_column {
                let bit = *ge_new_row.add(self.next_pivot >> 6)
                    & (1u64 << (self.next_pivot & 63));
                if bit == 0 {
                    return WirehairResult::NeedMore;
                }
                self.pivots[new_pivot_i] = self.pivots[self.next_pivot];
                self.pivots[self.next_pivot] = ge_row_i as u16;
            } else {
                // Heavy row path
                let column_count = self.defer_count as usize + self.mix_count as usize;
                let first_heavy_row =
                    self.defer_count as usize + self.dense_count as usize;
                let heavy_row_i = ge_row_i - first_heavy_row;
                let heavy_row = self.heavy_row_mut(heavy_row_i);

                for ge_column_j in self.first_heavy_column..column_count {
                    let heavy_col_j = ge_column_j - self.first_heavy_column;
                    let bit_j = ((*ge_new_row.add(ge_column_j >> 6)
                        >> (ge_column_j & 63))
                        & 1) as u8;
                    *heavy_row.add(heavy_col_j) = bit_j;
                }

                let mut pivot_j = self.first_heavy_column;
                while pivot_j < self.next_pivot {
                    let heavy_col_j = pivot_j - self.first_heavy_column;
                    let code_value = *heavy_row.add(heavy_col_j);
                    if code_value == 0 {
                        pivot_j += 1;
                        continue;
                    }
                    let ge_row_j = self.pivots[pivot_j] as usize;
                    if ge_row_j >= first_heavy_row {
                        let heavy_row_j = ge_row_j - first_heavy_row;
                        let heavy_pivot_row = self.heavy_row(heavy_row_j);
                        let pivot_code = *heavy_pivot_row.add(heavy_col_j);
                        let start_column = heavy_col_j + 1;
                        if pivot_code == 1 {
                            gf256::muladd_mem(
                                smut(heavy_row.add(start_column), self.heavy_columns - start_column),
                                code_value,
                                sref(heavy_pivot_row.add(start_column), self.heavy_columns - start_column),
                            );
                        } else {
                            let eliminator = gf256::div(code_value, pivot_code);
                            *heavy_row.add(heavy_col_j) = eliminator;
                            gf256::muladd_mem(
                                smut(heavy_row.add(start_column), self.heavy_columns - start_column),
                                eliminator,
                                sref(heavy_pivot_row.add(start_column), self.heavy_columns - start_column),
                            );
                        }
                    } else {
                        let other_row = self.ge_matrix.as_ptr().add(pitch * ge_row_j);
                        let mut ge_column_k = pivot_j + 1;
                        let mut ge_mask_k = 1u64 << (ge_column_k & 63);
                        while ge_column_k < column_count {
                            let word = *other_row.add(ge_column_k >> 6);
                            if word & ge_mask_k != 0 {
                                *heavy_row.add(ge_column_k - self.first_heavy_column) ^= code_value;
                            }
                            ge_mask_k = ge_mask_k.rotate_left(1);
                            ge_column_k += 1;
                        }
                    }
                    pivot_j += 1;
                }

                let next_heavy_col = self.next_pivot - self.first_heavy_column;
                if *heavy_row.add(next_heavy_col) == 0 {
                    return WirehairResult::NeedMore;
                }

                if self.next_pivot < self.first_heavy_pivot {
                    self.pivots[new_pivot_i] = self.pivots[self.first_heavy_pivot];
                    self.pivots[self.first_heavy_pivot] = self.pivots[self.next_pivot];
                    self.first_heavy_pivot += 1;
                } else {
                    self.pivots[new_pivot_i] = self.pivots[self.next_pivot];
                }
                self.pivots[self.next_pivot] = ge_row_i as u16;
            }
        }

        self.next_pivot += 1;
        if self.next_pivot == self.first_heavy_column {
            self.insert_heavy_rows();
        }

        if self.triangle() {
            WirehairResult::Success
        } else {
            WirehairResult::NeedMore
        }
    }

    //---- Reconstruction ----------------------------------------------------

    pub fn reconstruct_block(
        &mut self,
        block_id: u16,
        block_out: &mut [u8],
        output_capacity: u32,
    ) -> (WirehairResult, u32) {
        if block_out.is_empty() || block_id as usize >= self.block_count as usize {
            return (WirehairResult::InvalidInput, 0);
        }
        match self.mode {
            Mode::DecodeComplete => {}
            Mode::Decoder => return (WirehairResult::NeedMore, 0),
            _ => return (WirehairResult::InvalidInput, 0),
        }
        if self.decode_failed {
            return (WirehairResult::InvalidInput, 0);
        }
        if !self.decode_complete {
            return (WirehairResult::NeedMore, 0);
        }

        let block_bytes = if block_id as usize + 1 == self.block_count as usize {
            self.output_final_bytes
        } else {
            self.block_bytes
        };
        if (output_capacity as usize) < block_bytes {
            return (WirehairResult::InvalidInput, 0);
        }

        let original_row = self.original_row[block_id as usize];
        if original_row != LIST_TERM {
            unsafe {
                let src = self.inp_ptr(original_row as usize);
                std::ptr::copy_nonoverlapping(src, block_out.as_mut_ptr(), block_bytes);
            }
            return (WirehairResult::Success, block_bytes as u32);
        }

        // Regenerate the block (same as Encode)
        let params = {
            let mut p = PeelRowParameters::default();
            p.initialize(block_id as u32, self.p_seed, self.block_count, self.mix_count);
            p
        };
        let mut iter = PeelRowIterator::new(&params, self.block_count, self.block_next_prime);
        let mix = RowMixIterator::new(&params, self.mix_count, self.mix_next_prime);

        let bb = block_bytes;
        unsafe {
            let data_out = block_out.as_mut_ptr();
            let peel_0 = iter.get_column() as usize;
            let first = self.rec_ptr(peel_0);

            if iter.iterate() {
                let peel_1 = iter.get_column() as usize;
                gf256::addset_mem(
                    smut(data_out, bb),
                    sref(first, bb),
                    sref(self.rec_ptr(peel_1), bb),
                );
                while iter.iterate() {
                    let peel_x = iter.get_column() as usize;
                    let src = self.rec_ptr(peel_x);
                    gf256::add_mem(smut(data_out, bb), sref(src, bb));
                }
                let m0 = self.rec_ptr(self.block_count as usize + mix.columns[0] as usize);
                gf256::add_mem(smut(data_out, bb), sref(m0, bb));
            } else {
                let m0 = self.rec_ptr(self.block_count as usize + mix.columns[0] as usize);
                gf256::addset_mem(smut(data_out, bb), sref(first, bb), sref(m0, bb));
            }

            let mix1_src = self.rec_ptr(self.block_count as usize + mix.columns[1] as usize);
            let mix2_src = self.rec_ptr(self.block_count as usize + mix.columns[2] as usize);
            gf256::add2_mem(
                smut(data_out, bb),
                sref(mix1_src, bb),
                sref(mix2_src, bb),
            );
        }

        (WirehairResult::Success, block_bytes as u32)
    }

    /// Reconstruct the entire output message.
    pub fn reconstruct_output(&mut self, message_out: &mut [u8]) -> WirehairResult {
        if message_out.is_empty() {
            return WirehairResult::InvalidInput;
        }
        match self.mode {
            Mode::DecodeComplete => {}
            Mode::Decoder => return WirehairResult::NeedMore,
            _ => return WirehairResult::InvalidInput,
        }
        let expected = self.block_bytes * (self.block_count as usize - 1)
            + self.output_final_bytes;
        if message_out.len() != expected {
            return WirehairResult::InvalidInput;
        }
        if self.decode_failed {
            return WirehairResult::InvalidInput;
        }
        if !self.decode_complete {
            return WirehairResult::NeedMore;
        }

        self.copied_original[..self.block_count as usize].fill(0);

        // Copy received original rows
        for row_i in 0..self.row_count as usize {
            let block_id = self.peel_rows[row_i].recovery_id as usize;
            if block_id < self.block_count as usize {
                let bytes = if block_id != self.block_count as usize - 1 {
                    self.block_bytes
                } else {
                    self.output_final_bytes
                };
                unsafe {
                    let src = self.inp_ptr(row_i);
                    let dest = message_out.as_mut_ptr().add(block_id * self.block_bytes);
                    std::ptr::copy_nonoverlapping(src, dest, bytes);
                }
                self.copied_original[block_id] = 1;
            }
        }

        let mut block_bytes = self.block_bytes;
        let block_count = self.block_count;
        for block_id in 0..block_count as u32 {
            if self.copied_original[block_id as usize] != 0 {
                continue;
            }
            if block_id + 1 == block_count as u32 {
                block_bytes = self.output_final_bytes;
            }

            let params = {
                let mut p = PeelRowParameters::default();
                p.initialize(block_id, self.p_seed, block_count, self.mix_count);
                p
            };
            let mut iter =
                PeelRowIterator::new(&params, block_count, self.block_next_prime);
            let mix = RowMixIterator::new(&params, self.mix_count, self.mix_next_prime);

            unsafe {
                let dest = message_out.as_mut_ptr().add(block_id as usize * self.block_bytes);
                let peel_0 = iter.get_column() as usize;
                let first = self.rec_ptr(peel_0);

                if iter.iterate() {
                    let peel_1 = iter.get_column() as usize;
                    gf256::addset_mem(
                        smut(dest, block_bytes),
                        sref(first, block_bytes),
                        sref(self.rec_ptr(peel_1), block_bytes),
                    );
                    while iter.iterate() {
                        let peel_x = iter.get_column() as usize;
                        let src = self.rec_ptr(peel_x);
                        gf256::add_mem(smut(dest, block_bytes), sref(src, block_bytes));
                    }
                    let m0 =
                        self.rec_ptr(block_count as usize + mix.columns[0] as usize);
                    gf256::add_mem(smut(dest, block_bytes), sref(m0, block_bytes));
                } else {
                    let m0 =
                        self.rec_ptr(block_count as usize + mix.columns[0] as usize);
                    gf256::addset_mem(
                        smut(dest, block_bytes),
                        sref(first, block_bytes),
                        sref(m0, block_bytes),
                    );
                }

                let mix1_src =
                    self.rec_ptr(block_count as usize + mix.columns[1] as usize);
                let mix2_src =
                    self.rec_ptr(block_count as usize + mix.columns[2] as usize);
                gf256::add2_mem(
                    smut(dest, block_bytes),
                    sref(mix1_src, block_bytes),
                    sref(mix2_src, block_bytes),
                );
            }
        }

        WirehairResult::Success
    }
}

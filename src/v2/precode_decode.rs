//! Incremental message decoder for the version-4 packet/precode path.
//!
//! Port of codec/WirehairV2PrecodeDecode.cpp (production paths only; test
//! hooks, allocation-failure injection, and noinline section attributes
//! omitted).  Rust's borrow rules replace the C pointer-overlap preflights:
//! `message_out` cannot alias decoder-owned storage in safe code.

use crate::codec::WirehairResult;
use crate::tools::{self, CAT_WIREHAIR_MAX_N, CAT_WIREHAIR_MIN_N};

use super::precode::{PrecodeSystem, has_valid_precode_system_shape};
use super::precode_encode::{
    MessagePrecodeEncoderOptions, bind_message_precode_profile,
    resolve_message_precode_configuration, resolve_message_precode_options,
};
use super::seeds::{self, SeedProfile};
use super::solve::{
    K_MAX_PACKET_SEED_ATTEMPTS, K_PACKET_ROW_CONTRACT_VERSION, PacketRowConfig,
    PacketRowRuntime, PackedBinaryResidualPolicy, PrecodeSolveResumeState,
    PrecodeSolveStats, SolvePacket, evaluate_packet_block_for_validated_system_with_runtime,
    is_packet_row_domain_valid_pub, resume_precode_system_for_validated_system,
    select_systematic_configuration, solve_precode_system_for_validated_system_with_runtime,
};

pub const K_DECODER_INITIAL_RECEIVE_OVERHEAD: u32 = 32;
pub const K_DECODER_MAXIMUM_RECEIVE_OVERHEAD: u32 = 1024;

const K_DIRECT_SYSTEMATIC_RETAINED_METADATA_LIMIT: usize = 4096;
const K_DIRECT_SYSTEMATIC_DECODED_FLAG: u32 = 0x4000_0000;
const K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG: u32 = 0x8000_0000;
const K_DIRECT_SYSTEMATIC_STATE_MASK: u32 =
    K_DIRECT_SYSTEMATIC_DECODED_FLAG | K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG;

pub fn decoder_initial_receive_capacities(
    block_count: u32,
    block_bytes: u32,
) -> Option<(usize, usize, usize)> {
    if !(CAT_WIREHAIR_MIN_N..=CAT_WIREHAIR_MAX_N).contains(&block_count)
        || block_bytes == 0
        || block_count as usize > usize::MAX - K_DECODER_INITIAL_RECEIVE_OVERHEAD as usize
    {
        return None;
    }
    let packet_capacity = block_count as usize + K_DECODER_INITIAL_RECEIVE_OVERHEAD as usize;
    if packet_capacity > usize::MAX / block_bytes as usize {
        return None;
    }
    Some((
        packet_capacity * block_bytes as usize,
        packet_capacity,
        block_bytes as usize,
    ))
}

pub fn decoder_resume_persistent_byte_limit(
    receive_block_capacity: usize,
    receive_id_capacity: usize,
    pending_block_capacity: usize,
) -> Option<usize> {
    if receive_id_capacity > usize::MAX / 4 {
        return None;
    }
    let id_bytes = receive_id_capacity * 4;
    if receive_block_capacity > usize::MAX - id_bytes {
        return None;
    }
    let released_bytes = receive_block_capacity + id_bytes;
    let allowed_extra = released_bytes / 4;
    let retained_limit = released_bytes.saturating_add(allowed_extra);
    if pending_block_capacity > retained_limit {
        return None;
    }
    Some(retained_limit - pending_block_capacity)
}

fn minimum_cold_systematic_reuse_count(block_count: u32) -> u32 {
    ((block_count + 7) / 8).max(2)
}

fn message_block_count(message_bytes: u64, block_bytes: u32) -> Option<u32> {
    if message_bytes == 0 || block_bytes == 0 || block_bytes > 0x7fff_ffff {
        return None;
    }
    let count = message_bytes / block_bytes as u64
        + u64::from(message_bytes % block_bytes as u64 != 0);
    if !(CAT_WIREHAIR_MIN_N as u64..=CAT_WIREHAIR_MAX_N as u64).contains(&count) {
        return None;
    }
    Some(count as u32)
}

fn packet_data_bytes(
    message_bytes: u64,
    block_bytes: u32,
    block_count: u32,
    block_id: u32,
) -> u32 {
    if block_id >= block_count || block_id + 1 < block_count {
        return block_bytes;
    }
    let offset = block_id as u64 * block_bytes as u64;
    let remaining = message_bytes - offset;
    if remaining < block_bytes as u64 { remaining as u32 } else { block_bytes }
}

fn resume_fits_memory_policy(
    state: &PrecodeSolveResumeState,
    receive_block_capacity: usize,
    receive_id_capacity: usize,
    pending_block_capacity: usize,
) -> bool {
    state.active
        && decoder_resume_persistent_byte_limit(
            receive_block_capacity,
            receive_id_capacity,
            pending_block_capacity,
        )
        .is_some_and(|limit| state.persistent_bytes() <= limit)
}

fn add_capacity_bytes(count: usize, width: usize, total: &mut usize) {
    if width != 0 && count > (usize::MAX - *total) / width {
        *total = usize::MAX;
    } else {
        *total += count * width;
    }
}

/// Bounded flat hash table for the decoder's accepted-packet set.
#[derive(Clone, Debug, Default)]
pub struct PacketSlotTable {
    keys: Vec<u32>,
    slots: Vec<u32>,
    occupied: Vec<u8>,
    entry_count: usize,
    entry_limit: usize,
}

impl PacketSlotTable {
    fn hash(packet_id: u32) -> u32 {
        let mut x = packet_id;
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    pub fn initialize(initial_entries: usize, max_entries: usize) -> Self {
        let mut t = Self::default();
        if initial_entries == 0
            || initial_entries > max_entries
            || max_entries > usize::MAX / 2
        {
            return t;
        }
        let minimum_capacity = initial_entries * 2;
        let mut capacity = 1usize;
        while capacity < minimum_capacity {
            if capacity > usize::MAX / 2 {
                return Self::default();
            }
            capacity *= 2;
        }
        t.keys = vec![0u32; capacity];
        t.slots = vec![0u32; capacity];
        t.occupied = vec![0u8; capacity];
        t.entry_limit = max_entries;
        t
    }

    fn grow(&mut self) {
        if self.keys.is_empty() || self.keys.len() > usize::MAX / 2 {
            return;
        }
        let capacity = self.keys.len() * 2;
        let mask = capacity - 1;
        let mut next = PacketSlotTable {
            keys: vec![0u32; capacity],
            slots: vec![0u32; capacity],
            occupied: vec![0u8; capacity],
            entry_count: 0,
            entry_limit: self.entry_limit,
        };
        for i in 0..self.keys.len() {
            if self.occupied[i] == 0 {
                continue;
            }
            let mut index = (Self::hash(self.keys[i]) as usize) & mask;
            while next.occupied[index] != 0 {
                index = (index + 1) & mask;
            }
            next.keys[index] = self.keys[i];
            next.slots[index] = self.slots[i];
            next.occupied[index] = 1;
            next.entry_count += 1;
        }
        *self = next;
    }

    pub fn size(&self) -> usize {
        self.entry_count
    }

    pub fn capacity(&self) -> usize {
        self.keys.len()
    }

    pub fn find(&self, packet_id: u32) -> Option<u32> {
        self.find_slot(packet_id)
    }

    fn find_slot(&self, packet_id: u32) -> Option<u32> {
        if self.keys.is_empty() {
            return None;
        }
        let mask = self.keys.len() - 1;
        let mut index = (Self::hash(packet_id) as usize) & mask;
        for _ in 0..self.keys.len() {
            if self.occupied[index] == 0 {
                return None;
            }
            if self.keys[index] == packet_id {
                return Some(self.slots[index]);
            }
            index = (index + 1) & mask;
        }
        None
    }

    pub fn insert(&mut self, packet_id: u32, slot: u32) -> bool {
        self.insert_impl(packet_id, slot)
    }

    fn insert_impl(&mut self, packet_id: u32, slot: u32) -> bool {
        if self.keys.is_empty() || self.entry_count >= self.entry_limit {
            return false;
        }
        if self.entry_count >= self.keys.len() / 2 {
            if self.find_slot(packet_id).is_some() {
                return false;
            }
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut index = (Self::hash(packet_id) as usize) & mask;
        for _ in 0..self.keys.len() {
            if self.occupied[index] == 0 {
                self.keys[index] = packet_id;
                self.slots[index] = slot;
                self.occupied[index] = 1;
                self.entry_count += 1;
                return true;
            }
            if self.keys[index] == packet_id {
                return false;
            }
            index = (index + 1) & mask;
        }
        false
    }

    pub fn erase(&mut self, packet_id: u32) -> bool {
        if self.keys.is_empty() {
            return false;
        }
        let mask = self.keys.len() - 1;
        let mut hole = (Self::hash(packet_id) as usize) & mask;
        for _ in 0..self.keys.len() {
            if self.occupied[hole] == 0 {
                return false;
            }
            if self.keys[hole] == packet_id {
                break;
            }
            hole = (hole + 1) & mask;
        }
        if self.occupied[hole] == 0 || self.keys[hole] != packet_id {
            return false;
        }

        // Backward-shift deletion preserves every probe chain.
        let mut scan = (hole + 1) & mask;
        while self.occupied[scan] != 0 {
            let home = (Self::hash(self.keys[scan]) as usize) & mask;
            let scan_distance = (scan.wrapping_sub(home)) & mask;
            let hole_distance = (scan.wrapping_sub(hole)) & mask;
            if scan_distance >= hole_distance {
                self.keys[hole] = self.keys[scan];
                self.slots[hole] = self.slots[scan];
                self.occupied[hole] = 1;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        self.occupied[hole] = 0;
        self.entry_count -= 1;
        true
    }

    pub fn clear_and_release(&mut self) {
        *self = Self::default();
    }

    pub fn storage_bytes(&self) -> usize {
        let mut bytes = 0usize;
        add_capacity_bytes(self.keys.capacity(), 4, &mut bytes);
        add_capacity_bytes(self.slots.capacity(), 4, &mut bytes);
        add_capacity_bytes(self.occupied.capacity(), 1, &mut bytes);
        bytes
    }
}

pub struct MessagePrecodeDecoder {
    pub profile: SeedProfile,
    pub options: MessagePrecodeEncoderOptions,
    pub packet_config: PacketRowConfig,
    pub packet_runtime: PacketRowRuntime,
    pub system: PrecodeSystem,
    pub received_block_ids: Vec<u32>,
    pub received_block_storage: Vec<u8>,
    pub received_slots: PacketSlotTable,
    pub resume_state: PrecodeSolveResumeState,
    pub pending_packet_storage: Vec<u8>,
    pub pending_packet_id: u32,
    pub intermediate_block_storage: Vec<u8>,
    pub systematic_packet_cache: Option<Vec<u8>>,
    pub systematic_packet_cache_size: usize,
    pub have_systematic_packet: Vec<u8>,
    pub cached_systematic_packet_count: u32,
    pub solve_stats: PrecodeSolveStats,
    pub message_bytes: u64,
    pub block_bytes: u32,
    pub received_count_value: u32,
    pub solve_attempt_count: u32,
    pub packet_seed_attempt: u32,
    pub last_solve_result: WirehairResult,
    pub pending_packet: bool,
    pub initialized: bool,
    pub decoded: bool,
}

impl Default for MessagePrecodeDecoder {
    fn default() -> Self {
        Self {
            profile: SeedProfile::default(),
            options: MessagePrecodeEncoderOptions::default(),
            packet_config: PacketRowConfig::default(),
            packet_runtime: PacketRowRuntime::default(),
            system: PrecodeSystem::default(),
            received_block_ids: Vec::new(),
            received_block_storage: Vec::new(),
            received_slots: PacketSlotTable::default(),
            resume_state: PrecodeSolveResumeState::default(),
            pending_packet_storage: Vec::new(),
            pending_packet_id: 0,
            intermediate_block_storage: Vec::new(),
            systematic_packet_cache: None,
            systematic_packet_cache_size: 0,
            have_systematic_packet: Vec::new(),
            cached_systematic_packet_count: 0,
            solve_stats: PrecodeSolveStats::default(),
            message_bytes: 0,
            block_bytes: 0,
            received_count_value: 0,
            solve_attempt_count: 0,
            packet_seed_attempt: 0,
            last_solve_result: WirehairResult::NeedMore,
            pending_packet: false,
            initialized: false,
            decoded: false,
        }
    }
}

impl MessagePrecodeDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn is_decoded(&self) -> bool {
        self.decoded
    }

    pub fn received_count(&self) -> u32 {
        if self.decoded {
            self.received_count_value & !K_DIRECT_SYSTEMATIC_STATE_MASK
        } else {
            self.received_slots.size() as u32
        }
    }

    pub fn solve_attempt_count(&self) -> u32 {
        if self.initialized { self.solve_attempt_count } else { 0 }
    }

    pub fn packet_seed_attempt(&self) -> u32 {
        if self.initialized { self.packet_seed_attempt } else { 0 }
    }

    pub fn packet_peel_seed(&self) -> u32 {
        if self.initialized { self.packet_config.peel_seed } else { 0 }
    }

    pub fn message_bytes(&self) -> u64 {
        if self.initialized { self.message_bytes } else { 0 }
    }

    pub fn block_bytes(&self) -> u32 {
        if self.initialized { self.block_bytes } else { 0 }
    }

    pub fn intermediate_blocks(&self) -> &[u8] {
        if self.decoded
            && self.received_count_value & K_DIRECT_SYSTEMATIC_DECODED_FLAG == 0
        {
            &self.intermediate_block_storage
        } else {
            &[]
        }
    }

    pub fn release_systematic_packet_cache(&mut self) {
        self.systematic_packet_cache = None;
        self.systematic_packet_cache_size = 0;
        self.have_systematic_packet = Vec::new();
        self.cached_systematic_packet_count = 0;
        self.options.cache_received_systematic_packets = false;
    }

    pub fn has_systematic_packet_cache(&self) -> bool {
        self.systematic_packet_cache.is_some()
    }

    pub fn systematic_packet_cache_bytes(&self) -> usize {
        self.systematic_packet_cache_size + self.have_systematic_packet.len()
    }

    pub fn cached_systematic_packet_count(&self) -> u32 {
        self.cached_systematic_packet_count
    }

    pub fn initialize_result(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
        options: Option<&MessagePrecodeEncoderOptions>,
    ) -> WirehairResult {
        let Some(block_count) = message_block_count(message_bytes, block_bytes)
        else {
            return WirehairResult::InvalidInput;
        };
        if message_bytes > usize::MAX as u64 {
            return WirehairResult::InvalidInput;
        }
        let profile = match seed_override {
            Some(p) => p.clone(),
            None => seeds::select_seed_profile(block_count, block_bytes),
        };
        if profile.block_count != block_count || profile.block_bytes != block_bytes {
            return WirehairResult::InvalidInput;
        }
        let mut opts = MessagePrecodeEncoderOptions::default();
        if !resolve_message_precode_options(&profile, options, &mut opts) {
            return WirehairResult::InvalidInput;
        }

        let mut params = super::precode::PrecodeParams::default();
        let mut base_config = PacketRowConfig::default();
        if !resolve_message_precode_configuration(
            &profile, &opts, &mut params, &mut base_config,
        ) {
            return WirehairResult::InvalidInput;
        }
        let mut selected_config = PacketRowConfig::default();
        let mut system = PrecodeSystem::default();
        let mut packet_seed_attempt = if profile.v2_seed_selected {
            profile.v2_seed_attempt
        } else {
            0
        };
        if profile.v2_seed_selected {
            if !super::precode::build_precode_system(&params, &mut system) {
                return WirehairResult::InvalidInput;
            }
            selected_config = base_config;
        } else {
            let select_result = select_systematic_configuration(
                &params,
                &base_config,
                &mut system,
                &mut selected_config,
                Some(&mut packet_seed_attempt),
            );
            if select_result != WirehairResult::Success {
                return select_result;
            }
        }

        self.initialize_resolved_system(
            message_bytes,
            block_bytes,
            profile,
            opts,
            system,
            selected_config,
            packet_seed_attempt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn initialize_resolved_system(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
        mut profile: SeedProfile,
        options: MessagePrecodeEncoderOptions,
        system: PrecodeSystem,
        packet_config: PacketRowConfig,
        packet_seed_attempt: u32,
    ) -> WirehairResult {
        let Some(block_count) = message_block_count(message_bytes, block_bytes)
        else {
            return WirehairResult::InvalidInput;
        };
        if message_bytes > usize::MAX as u64
            || profile.block_count != block_count
            || profile.block_bytes != block_bytes
            || system.params.block_count != block_count
            || packet_seed_attempt >= K_MAX_PACKET_SEED_ATTEMPTS
            || options.recovery_mix_count != packet_config.mix_count
            || options.dense_anchors != system.params.dense_anchors
            || options.dense_identity_corner != system.params.dense_identity_corner
            || !has_valid_precode_system_shape(&system)
        {
            return WirehairResult::InvalidInput;
        }

        let mut next = MessagePrecodeDecoder::new();
        bind_message_precode_profile(
            &mut profile, &options, &system, &packet_config, packet_seed_attempt,
        );
        next.profile = profile;
        next.options = options;
        next.packet_config = packet_config;
        next.system = system;
        let precode_count = next.system.params.staircase as u64
            + next.system.params.dense_rows as u64
            + next.system.params.heavy_rows as u64;
        next.packet_runtime = PacketRowRuntime::initialize(
            block_count,
            precode_count as u32,
            packet_config.mix_count,
        );
        if precode_count > u32::MAX as u64 || next.packet_runtime.source_prime_pub() == 0 {
            return WirehairResult::InvalidInput;
        }
        let Some((receive_block_capacity, receive_id_capacity, _pending)) =
            decoder_initial_receive_capacities(block_count, block_bytes)
        else {
            return WirehairResult::InvalidInput;
        };
        next.received_block_ids.reserve(receive_id_capacity);
        next.received_block_storage.reserve(receive_block_capacity);
        next.received_slots = PacketSlotTable::initialize(
            receive_id_capacity,
            block_count as usize + K_DECODER_MAXIMUM_RECEIVE_OVERHEAD as usize,
        );
        if next.received_slots.capacity() == 0 {
            return WirehairResult::Oom;
        }
        if next.options.cache_received_systematic_packets {
            next.systematic_packet_cache =
                Some(vec![0u8; message_bytes as usize]);
            next.systematic_packet_cache_size = message_bytes as usize;
            next.have_systematic_packet = vec![0u8; block_count as usize];
        }
        next.message_bytes = message_bytes;
        next.block_bytes = block_bytes;
        next.packet_seed_attempt = packet_seed_attempt;
        next.initialized = true;
        *self = next;
        WirehairResult::Success
    }

    fn attempt_solve(&mut self) -> WirehairResult {
        let k = self.profile.block_count;
        if self.decoded {
            return WirehairResult::Success;
        }
        if self.received_slots.size() < k as usize {
            self.last_solve_result = WirehairResult::NeedMore;
            return WirehairResult::NeedMore;
        }

        let accepted_systematic_count =
            self.received_count_value & !K_DIRECT_SYSTEMATIC_STATE_MASK;
        if accepted_systematic_count == k
            && !self.resume_state.active
            && self.received_slots.size() == k as usize
            && self.received_block_ids.len() == k as usize
            && k as usize <= usize::MAX / self.block_bytes as usize
            && self.received_block_storage.len() == k as usize * self.block_bytes as usize
        {
            self.decoded = true;
            self.received_count_value = k | K_DIRECT_SYSTEMATIC_DECODED_FLAG;
            self.last_solve_result = WirehairResult::Success;
            return WirehairResult::Success;
        }

        if self.resume_state.active {
            if !self.pending_packet
                || self.pending_packet_storage.len() != self.block_bytes as usize
            {
                return self.last_solve_result;
            }
            let mut intermediate: Vec<u8> = Vec::new();
            let mut solve_stats = self.solve_stats;
            self.solve_attempt_count += 1;
            let result = resume_precode_system_for_validated_system(
                &self.system,
                &self.packet_config,
                self.pending_packet_id,
                &self.pending_packet_storage,
                self.block_bytes,
                &mut self.resume_state,
                &mut intermediate,
                Some(&mut solve_stats),
                true,
            );
            solve_stats.packet_seed_attempt = self.packet_seed_attempt;
            self.solve_stats = solve_stats;
            if result == WirehairResult::Success {
                self.intermediate_block_storage = intermediate;
                self.decoded = true;
                self.received_count_value = self.received_slots.size() as u32;
                self.received_slots.clear_and_release();
                self.pending_packet_storage = Vec::new();
                self.pending_packet = false;
            } else if result == WirehairResult::NeedMore {
                self.pending_packet = false;
            }
            self.last_solve_result = result;
            return result;
        }

        let packets: Vec<SolvePacket> = self
            .received_block_ids
            .iter()
            .enumerate()
            .map(|(i, &block_id)| SolvePacket {
                block_id,
                data: &self.received_block_storage
                    [i * self.block_bytes as usize..(i + 1) * self.block_bytes as usize],
            })
            .collect();
        let mut intermediate: Vec<u8> = Vec::new();
        let mut solve_stats = self.solve_stats;
        let mut resume_state = PrecodeSolveResumeState::default();
        self.solve_attempt_count += 1;
        let resume_persistent_byte_limit = decoder_resume_persistent_byte_limit(
            self.received_block_storage.capacity(),
            self.received_block_ids.capacity(),
            self.block_bytes as usize,
        );
        let mut resume_state_out: Option<&mut PrecodeSolveResumeState> = None;
        let mut limit = 0usize;
        if let Some(l) = resume_persistent_byte_limit {
            limit = l;
            resume_state_out = Some(&mut resume_state);
        }
        let result = solve_precode_system_for_validated_system_with_runtime(
            &self.system,
            &self.packet_config,
            &self.packet_runtime,
            &packets,
            self.block_bytes,
            &mut intermediate,
            Some(&mut solve_stats),
            resume_state_out,
            limit,
            PackedBinaryResidualPolicy::DecoderReceive,
        );
        solve_stats.packet_seed_attempt = self.packet_seed_attempt;
        self.solve_stats = solve_stats;
        if result == WirehairResult::Success {
            self.intermediate_block_storage = intermediate;
            self.decoded = true;
            self.received_count_value = self.received_block_ids.len() as u32;
            let received_systematic_count = accepted_systematic_count;
            let cold_systematic_eligible = self.systematic_packet_cache.is_none()
                && received_systematic_count
                    >= minimum_cold_systematic_reuse_count(k);
            let retain_cold_systematic = cold_systematic_eligible;
            if !retain_cold_systematic {
                self.received_block_ids = Vec::new();
                self.received_block_storage = Vec::new();
                self.received_slots.clear_and_release();
            }
        } else if result == WirehairResult::NeedMore && resume_state.active {
            let pending_storage = vec![0u8; self.block_bytes as usize];
            let pending_capacity = pending_storage.capacity();
            if resume_fits_memory_policy(
                &resume_state,
                self.received_block_storage.capacity(),
                self.received_block_ids.capacity(),
                pending_capacity,
            ) {
                self.resume_state = resume_state;
                self.pending_packet_storage = pending_storage;
                self.received_block_ids = Vec::new();
                self.received_block_storage = Vec::new();
            }
        }
        self.last_solve_result = result;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_direct_systematic(&mut self) -> WirehairResult {
        let k = self.profile.block_count;
        let source_order =
            self.received_count_value & K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG != 0;
        let arrival_order = !source_order;
        let valid_arrival_mapping = arrival_order
            && self.received_slots.size() == k as usize
            && self.received_block_ids.len() == k as usize;
        let retained_source_mapping = source_order
            && self.received_slots.size() == k as usize
            && self.received_block_ids.len() == k as usize;
        let released_source_mapping = source_order
            && self.received_slots.size() == 0
            && self.received_slots.storage_bytes() == 0
            && self.received_block_ids.is_empty()
            && self.received_block_ids.capacity() == 0;
        let valid_source_mapping = retained_source_mapping || released_source_mapping;
        if !self.initialized
            || !self.decoded
            || self.received_count_value & K_DIRECT_SYSTEMATIC_DECODED_FLAG == 0
            || self.resume_state.active
            || self.pending_packet
            || self.received_count_value & !K_DIRECT_SYSTEMATIC_STATE_MASK != k
            || (!valid_arrival_mapping && !valid_source_mapping)
            || k as usize > usize::MAX / self.block_bytes as usize
            || self.received_block_storage.len()
                != k as usize * self.block_bytes as usize
            || !self.intermediate_block_storage.is_empty()
        {
            self.last_solve_result = WirehairResult::Error;
            return WirehairResult::Error;
        }

        let mut packets: Vec<SolvePacket> = Vec::with_capacity(k as usize);
        for slot in 0..k as usize {
            let block_id = if source_order {
                slot as u32
            } else {
                self.received_block_ids[slot]
            };
            if block_id >= k
                || (arrival_order
                    && self.received_slots.find(block_id) != Some(slot as u32))
            {
                self.last_solve_result = WirehairResult::Error;
                return WirehairResult::Error;
            }
            packets.push(SolvePacket {
                block_id,
                data: &self.received_block_storage
                    [slot * self.block_bytes as usize..(slot + 1) * self.block_bytes as usize],
            });
        }

        let mut intermediate: Vec<u8> = Vec::new();
        let mut solve_stats = self.solve_stats;
        self.solve_attempt_count += 1;
        let mut result = solve_precode_system_for_validated_system_with_runtime(
            &self.system,
            &self.packet_config,
            &self.packet_runtime,
            &packets,
            self.block_bytes,
            &mut intermediate,
            Some(&mut solve_stats),
            None,
            0,
            PackedBinaryResidualPolicy::DecoderReceive,
        );
        if result != WirehairResult::Success && result != WirehairResult::Oom {
            result = WirehairResult::Error;
        }
        solve_stats.packet_seed_attempt = self.packet_seed_attempt;
        self.solve_stats = solve_stats;
        if result == WirehairResult::Success {
            self.intermediate_block_storage = intermediate;
            self.received_count_value = k;
            let retain_cold_systematic =
                arrival_order && self.systematic_packet_cache.is_none();
            if !retain_cold_systematic {
                self.received_block_ids = Vec::new();
                self.received_block_storage = Vec::new();
                self.received_slots.clear_and_release();
            }
        }
        self.last_solve_result = result;
        result
    }

    fn validate_decoded_packet_result(
        &mut self,
        block_id: u32,
        block_in: &[u8],
        data_bytes: usize,
    ) -> WirehairResult {
        if self.received_count_value & K_DIRECT_SYSTEMATIC_DECODED_FLAG != 0 {
            if block_id < self.profile.block_count {
                let k = self.profile.block_count;
                if k as usize > usize::MAX / self.block_bytes as usize
                    || self.received_block_storage.len()
                        != k as usize * self.block_bytes as usize
                {
                    return WirehairResult::Error;
                }
                let slot: usize;
                if self.received_count_value & K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG != 0 {
                    let retained_mapping = self.received_block_ids.len() == k as usize
                        && self.received_slots.size() == k as usize;
                    let released_mapping = self.received_block_ids.is_empty()
                        && self.received_block_ids.capacity() == 0
                        && self.received_slots.size() == 0
                        && self.received_slots.storage_bytes() == 0;
                    if !retained_mapping && !released_mapping {
                        return WirehairResult::Error;
                    }
                    slot = block_id as usize;
                } else {
                    match self.received_slots.find(block_id) {
                        Some(mapped) if (mapped as usize) < self.received_block_ids.len()
                            && self.received_block_ids[mapped as usize] == block_id => {
                            slot = mapped as usize;
                        }
                        _ => return WirehairResult::Error,
                    }
                }
                let start = slot * self.block_bytes as usize;
                return if self.received_block_storage[start..start + data_bytes]
                    == block_in[..data_bytes]
                {
                    WirehairResult::Success
                } else {
                    WirehairResult::Error
                };
            }
            if self.last_solve_result == WirehairResult::Error {
                return WirehairResult::Error;
            }
            let materialized = self.materialize_direct_systematic();
            if materialized != WirehairResult::Success {
                return materialized;
            }
        }
        let mut expected_data = vec![0u8; self.block_bytes as usize];
        if !evaluate_packet_block_for_validated_system_with_runtime(
            &self.system,
            &self.packet_config,
            &self.packet_runtime,
            &self.intermediate_block_storage,
            self.block_bytes as usize,
            block_id,
            &mut expected_data,
            None,
        ) {
            return WirehairResult::Error;
        }
        if expected_data[..data_bytes] == block_in[..data_bytes] {
            WirehairResult::Success
        } else {
            WirehairResult::Error
        }
    }

    pub fn decode_result(
        &mut self,
        block_id: u32,
        block_in: &[u8],
    ) -> WirehairResult {
        if !self.initialized || block_in.is_empty() {
            return WirehairResult::InvalidInput;
        }
        let data_bytes = block_in.len();
        let expected = packet_data_bytes(
            self.message_bytes,
            self.block_bytes,
            self.profile.block_count,
            block_id,
        ) as usize;
        if data_bytes != expected {
            return WirehairResult::InvalidInput;
        }

        if self.decoded {
            return self.validate_decoded_packet_result(block_id, block_in, data_bytes);
        }

        if self.resume_state.active {
            let duplicate = self.received_slots.find(block_id).is_some();
            if duplicate {
                if self.pending_packet && block_id == self.pending_packet_id {
                    if self.pending_packet_storage[..data_bytes] != block_in[..data_bytes] {
                        return WirehairResult::InvalidInput;
                    }
                } else {
                    let mut duplicate_data = vec![0u8; self.block_bytes as usize];
                    duplicate_data[..data_bytes].copy_from_slice(block_in);
                    let mut ignored: Vec<u8> = Vec::new();
                    let consistency = resume_precode_system_for_validated_system(
                        &self.system,
                        &self.packet_config,
                        block_id,
                        &duplicate_data,
                        self.block_bytes,
                        &mut self.resume_state,
                        &mut ignored,
                        None,
                        false,
                    );
                    if consistency == WirehairResult::Oom {
                        return WirehairResult::Oom;
                    }
                    if consistency != WirehairResult::NeedMore {
                        return WirehairResult::InvalidInput;
                    }
                }
                if self.last_solve_result == WirehairResult::Oom && self.pending_packet {
                    return self.attempt_solve();
                }
                return self.last_solve_result;
            }

            if self.last_solve_result == WirehairResult::Error {
                return WirehairResult::Error;
            }
            if self.pending_packet {
                let pending_result = self.attempt_solve();
                if pending_result == WirehairResult::Success {
                    return self.decode_result(block_id, block_in);
                }
                if pending_result != WirehairResult::NeedMore {
                    return pending_result;
                }
            }
            if self.received_slots.size()
                >= self.profile.block_count as usize
                    + K_DECODER_MAXIMUM_RECEIVE_OVERHEAD as usize
            {
                return WirehairResult::ExtraInsufficient;
            }
            if self.pending_packet_storage.len() != self.block_bytes as usize {
                return WirehairResult::Error;
            }
            self.pending_packet_storage[..data_bytes].copy_from_slice(block_in);
            self.pending_packet_storage[data_bytes..].fill(0);
            if !self.received_slots.insert(block_id, u32::MAX) {
                return self.last_solve_result;
            }
            if let Some(cache) = self.systematic_packet_cache.as_mut() {
                if block_id < self.profile.block_count {
                    let start = block_id as usize * self.block_bytes as usize;
                    cache[start..start + data_bytes].copy_from_slice(block_in);
                    if self.have_systematic_packet[block_id as usize] == 0 {
                        self.have_systematic_packet[block_id as usize] = 1;
                        self.cached_systematic_packet_count += 1;
                    }
                }
            }
            if block_id < self.profile.block_count {
                self.received_count_value += 1;
            }
            self.pending_packet_id = block_id;
            self.pending_packet = true;
            return self.attempt_solve();
        }

        if let Some(duplicate_slot) = self.received_slots.find(block_id) {
            let slot = duplicate_slot as usize;
            if slot >= self.received_block_ids.len()
                || slot >= self.received_block_storage.len() / self.block_bytes as usize
                || self.received_block_ids[slot] != block_id
            {
                return WirehairResult::Error;
            }
            let start = slot * self.block_bytes as usize;
            if self.received_block_storage[start..start + data_bytes] != block_in[..data_bytes] {
                return WirehairResult::InvalidInput;
            }
            if self.last_solve_result == WirehairResult::Oom
                && self.received_block_ids.len() >= self.profile.block_count as usize
            {
                return self.attempt_solve();
            }
            return self.last_solve_result;
        }

        if self.last_solve_result == WirehairResult::Error {
            return WirehairResult::Error;
        }
        if self.received_block_ids.len()
            >= self.profile.block_count as usize
                + K_DECODER_MAXIMUM_RECEIVE_OVERHEAD as usize
        {
            return WirehairResult::ExtraInsufficient;
        }
        if self.received_block_storage.len() > usize::MAX - self.block_bytes as usize {
            return WirehairResult::Oom;
        }

        let slot = self.received_block_ids.len() as u32;
        if !self.received_slots.insert(block_id, slot) {
            return self.last_solve_result;
        }
        let old_storage_size = self.received_block_storage.len();
        self.received_block_storage.extend_from_slice(&block_in[..data_bytes]);
        if data_bytes < self.block_bytes as usize {
            self.received_block_storage
                .resize(old_storage_size + self.block_bytes as usize, 0);
        }
        self.received_block_ids.push(block_id);
        if let Some(cache) = self.systematic_packet_cache.as_mut() {
            if block_id < self.profile.block_count {
                let start = block_id as usize * self.block_bytes as usize;
                cache[start..start + data_bytes].copy_from_slice(block_in);
                if self.have_systematic_packet[block_id as usize] == 0 {
                    self.have_systematic_packet[block_id as usize] = 1;
                    self.cached_systematic_packet_count += 1;
                }
            }
        }
        if block_id < self.profile.block_count {
            self.received_count_value += 1;
        }
        self.attempt_solve()
    }

    fn recover_direct_systematic_result(
        &mut self,
        message_out: &mut [u8],
    ) -> WirehairResult {
        let k = self.profile.block_count;
        let source_order =
            self.received_count_value & K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG != 0;
        let arrival_order = !source_order;
        let valid_arrival_mapping = arrival_order
            && self.received_block_ids.len() == k as usize
            && self.received_slots.size() == k as usize;
        let retained_source_mapping = source_order
            && self.received_block_ids.len() == k as usize
            && self.received_slots.size() == k as usize;
        let released_source_mapping = source_order
            && self.received_block_ids.is_empty()
            && self.received_block_ids.capacity() == 0
            && self.received_slots.size() == 0
            && self.received_slots.storage_bytes() == 0;
        let valid_source_mapping = retained_source_mapping || released_source_mapping;
        if self.received_count_value & K_DIRECT_SYSTEMATIC_DECODED_FLAG == 0
            || k == 0
            || self.received_count_value & !K_DIRECT_SYSTEMATIC_STATE_MASK != k
            || self.message_bytes > usize::MAX as u64
            || message_block_count(self.message_bytes, self.block_bytes) != Some(k)
            || self.system.params.block_count != k
            || k as usize > usize::MAX / self.block_bytes as usize
            || self.received_block_storage.len()
                != k as usize * self.block_bytes as usize
            || (!valid_arrival_mapping && !valid_source_mapping)
        {
            return WirehairResult::Error;
        }

        let mut ordered = source_order;
        if arrival_order {
            ordered = true;
            for slot in 0..k as usize {
                if self.received_block_ids[slot] != slot as u32 {
                    ordered = false;
                    break;
                }
            }
            if !ordered {
                for slot in 0..k as usize {
                    let block_id = self.received_block_ids[slot];
                    if block_id >= k
                        || self.received_slots.find(block_id) != Some(slot as u32)
                    {
                        return WirehairResult::Error;
                    }
                }
            }
        }
        let message_bytes = message_out.len();
        if source_order || ordered {
            message_out[..message_bytes]
                .copy_from_slice(&self.received_block_storage[..message_bytes]);
        } else {
            for slot in 0..k as usize {
                let block_id = self.received_block_ids[slot];
                let bytes = packet_data_bytes(
                    self.message_bytes,
                    self.block_bytes,
                    k,
                    block_id,
                ) as usize;
                let dst = block_id as usize * self.block_bytes as usize;
                let src = slot * self.block_bytes as usize;
                message_out[dst..dst + bytes]
                    .copy_from_slice(&self.received_block_storage[src..src + bytes]);
            }
        }
        if arrival_order {
            if !ordered {
                self.received_block_storage[..message_bytes]
                    .copy_from_slice(&message_out[..message_bytes]);
                self.received_block_storage[message_bytes..].fill(0);
            }
            let mut metadata_bytes = 0usize;
            add_capacity_bytes(self.received_block_ids.capacity(), 4, &mut metadata_bytes);
            add_capacity_bytes(1, self.received_slots.storage_bytes(), &mut metadata_bytes);
            if metadata_bytes > K_DIRECT_SYSTEMATIC_RETAINED_METADATA_LIMIT {
                self.received_block_ids = Vec::new();
                self.received_slots.clear_and_release();
            }
            self.received_count_value |= K_DIRECT_SYSTEMATIC_SOURCE_ORDER_FLAG;
        }
        WirehairResult::Success
    }

    pub fn recover_result(
        &mut self,
        message_out: &mut [u8],
    ) -> WirehairResult {
        if !self.initialized || message_out.is_empty()
            || message_out.len() as u64 != self.message_bytes
        {
            return WirehairResult::InvalidInput;
        }
        if !self.decoded {
            return WirehairResult::NeedMore;
        }

        let k = self.profile.block_count;
        let cache_enabled = self.systematic_packet_cache.is_some();
        if cache_enabled
            && (self.systematic_packet_cache_size != self.message_bytes as usize
                || self.have_systematic_packet.len() != k as usize)
        {
            return WirehairResult::Error;
        }

        if self.received_count_value & K_DIRECT_SYSTEMATIC_DECODED_FLAG != 0 {
            return self.recover_direct_systematic_result(message_out);
        }

        // Preflight every rejectable condition before the first output byte.
        let p_wide = self.system.params.staircase as u64
            + self.system.params.dense_rows as u64
            + self.system.params.heavy_rows as u64;
        let intermediate_block_count = self.system.params.block_count as u64 + p_wide;
        if self.message_bytes > usize::MAX as u64
            || message_block_count(self.message_bytes, self.block_bytes)
                != Some(k)
            || self.system.params.block_count != k
            || self.system.params.block_count != k
            || p_wide > u32::MAX as u64
            || intermediate_block_count
                > usize::MAX as u64 / self.block_bytes as u64
            || !self
                .packet_runtime
                .is_valid_for(k, p_wide as u32, self.packet_config.mix_count)
        {
            return WirehairResult::Error;
        }
        let intermediate_bytes =
            intermediate_block_count as usize * self.block_bytes as usize;
        if self.intermediate_block_storage.len() != intermediate_bytes {
            return WirehairResult::Error;
        }

        let cold_reuse = !cache_enabled && !self.received_block_ids.is_empty();
        let mut cold_ids_sorted = false;
        if cold_reuse {
            if self.received_block_ids.len() > usize::MAX / self.block_bytes as usize
                || self.received_block_storage.len()
                    != self.received_block_ids.len() * self.block_bytes as usize
                || self.received_slots.size() != self.received_block_ids.len()
            {
                return WirehairResult::Error;
            }
            cold_ids_sorted = self
                .received_block_ids
                .windows(2)
                .all(|w| w[0] <= w[1]);
            if !cold_ids_sorted {
                for slot in 0..self.received_block_ids.len() {
                    let id = self.received_block_ids[slot];
                    if self.received_slots.find(id) != Some(slot as u32) {
                        return WirehairResult::Error;
                    }
                }
            }
        }

        let message_bytes = message_out.len();
        let final_bytes = packet_data_bytes(
            self.message_bytes,
            self.block_bytes,
            k,
            k - 1,
        ) as usize;
        let final_is_partial = final_bytes < self.block_bytes as usize;
        let mut final_is_cold = false;
        if cold_reuse {
            if cold_ids_sorted {
                final_is_cold = self
                    .received_block_ids
                    .binary_search(&(k - 1))
                    .is_ok();
            } else {
                final_is_cold = self.received_slots.find(k - 1).is_some();
            }
        }
        let final_is_cached = (cache_enabled
            && self.have_systematic_packet[k as usize - 1] != 0)
            || final_is_cold;
        let mut final_block: Vec<u8> = Vec::new();
        if final_is_partial && !final_is_cached {
            final_block = vec![0u8; self.block_bytes as usize];
        }

        let mut cold_cursor = 0usize;
        for block_id in 0..k {
            let bytes = packet_data_bytes(
                self.message_bytes,
                self.block_bytes,
                k,
                block_id,
            ) as usize;
            if cache_enabled && self.have_systematic_packet[block_id as usize] != 0 {
                let cache = self.systematic_packet_cache.as_ref().unwrap();
                let src = block_id as usize * self.block_bytes as usize;
                message_out[block_id as usize * self.block_bytes as usize
                    ..block_id as usize * self.block_bytes as usize + bytes]
                    .copy_from_slice(&cache[src..src + bytes]);
                continue;
            }
            let mut cold_slot = 0usize;
            let mut have_cold_packet = false;
            if cold_reuse {
                if cold_ids_sorted {
                    while cold_cursor < self.received_block_ids.len()
                        && self.received_block_ids[cold_cursor] < block_id
                    {
                        cold_cursor += 1;
                    }
                    if cold_cursor < self.received_block_ids.len()
                        && self.received_block_ids[cold_cursor] == block_id
                    {
                        cold_slot = cold_cursor;
                        have_cold_packet = true;
                    }
                } else if let Some(indexed) = self.received_slots.find(block_id) {
                    cold_slot = indexed as usize;
                    have_cold_packet = true;
                }
            }
            if have_cold_packet {
                let src = cold_slot * self.block_bytes as usize;
                let dst = block_id as usize * self.block_bytes as usize;
                message_out[dst..dst + bytes]
                    .copy_from_slice(&self.received_block_storage[src..src + bytes]);
                continue;
            }
            let is_final_partial = final_is_partial && block_id + 1 == k;
            if is_final_partial {
                if !evaluate_packet_block_for_validated_system_with_runtime(
                    &self.system,
                    &self.packet_config,
                    &self.packet_runtime,
                    &self.intermediate_block_storage,
                    self.block_bytes as usize,
                    block_id,
                    &mut final_block,
                    None,
                ) {
                    return WirehairResult::Error;
                }
                let dst = block_id as usize * self.block_bytes as usize;
                message_out[dst..dst + bytes]
                    .copy_from_slice(&final_block[..bytes]);
            } else {
                let dst_start = block_id as usize * self.block_bytes as usize;
                if !evaluate_packet_block_for_validated_system_with_runtime(
                    &self.system,
                    &self.packet_config,
                    &self.packet_runtime,
                    &self.intermediate_block_storage,
                    self.block_bytes as usize,
                    block_id,
                    &mut message_out[dst_start..dst_start + self.block_bytes as usize],
                    None,
                ) {
                    return WirehairResult::Error;
                }
            }
        }
        if cold_reuse {
            self.received_block_ids = Vec::new();
            self.received_block_storage = Vec::new();
            self.received_slots.clear_and_release();
        }
        WirehairResult::Success
    }
}

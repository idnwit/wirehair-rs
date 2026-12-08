//! Serialized V2 packet-profile contract and public `wirehair_v2_*` API.
//!
//! Port of codec/WirehairV2Profile.cpp.  Pointer-overlap preflights are
//! unnecessary in safe Rust; source-policy (Independent/BorrowedImmutable)
//! affects only input lifetime, never emitted bytes, so both are accepted
//! and treated identically.

use crate::codec::WirehairResult;
use crate::small::{self, SmallDecoder, SmallEncoder, SmallStatus};
use crate::tools::{CAT_WIREHAIR_MAX_N, CAT_WIREHAIR_MIN_N};

use super::codec::Codec;
use super::precode_encode::{
    MessagePrecodeEncoderOptions, has_message_precode_contract_state,
};
use super::seeds::{self, SeedProfile};
use super::solve::{K_PACKET_ROW_CONTRACT_VERSION, K_PRECODE_CONTRACT_VERSION, K_MAX_PACKET_SEED_ATTEMPTS};

pub const WIREHAIR_V2_PROFILE_VERSION: u32 = 1;
pub const WIREHAIR_V2_PROFILE_ENCODING_VERSION: u16 = 1;
pub const WIREHAIR_V2_PROFILE_SERIALIZED_BYTES: usize = 32;
pub const WIREHAIR_V2_PROFILE_CERTIFIED_2026_07: u64 = 0x4b29_5bbb_47f4_f9c9;
pub const WIREHAIR_V2_PROFILE_SMALL_K3_2026_09: u64 = 0x67c1_043e_caa9_e184;
pub const WIREHAIR_V2_PROFILE_SMALL_K5_2026_09: u64 = 0x8007_0c81_bfe3_75f1;
pub const WIREHAIR_V2_PROFILE_SMALL_K8_2026_09: u64 = 0x7a92_76b8_5c73_0ae0;
pub const WIREHAIR_V2_PROFILE_CURRENT: u64 = WIREHAIR_V2_PROFILE_CERTIFIED_2026_07;

pub const WIREHAIR_V2_ENCODER_OPTIONS_VERSION: u32 = 1;
pub const WIREHAIR_V2_ENCODER_SOURCE_INDEPENDENT: u32 = 1;
pub const WIREHAIR_V2_ENCODER_SOURCE_BORROWED_IMMUTABLE: u32 = 2;

const PROFILE_MAGIC: [u8; 4] = *b"WHV2";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum V2Result {
    Success = 0,
    NeedMore = 1,
    InvalidInput = 2,
    BufferTooSmall = 3,
    InvalidMagic = 4,
    UnsupportedVersion = 5,
    InvalidSize = 6,
    ReservedNonzero = 7,
    UnsupportedProfile = 8,
    InvalidDimensions = 9,
    BadSeed = 10,
    ExtraInsufficient = 11,
    Error = 12,
    Oom = 13,
    UnsupportedPlatform = 14,
}

pub fn v2_result_string(result: V2Result) -> &'static str {
    match result {
        V2Result::Success => "WirehairV2_Success",
        V2Result::NeedMore => "WirehairV2_NeedMore",
        V2Result::InvalidInput => "WirehairV2_InvalidInput",
        V2Result::BufferTooSmall => "WirehairV2_BufferTooSmall",
        V2Result::InvalidMagic => "WirehairV2_InvalidMagic",
        V2Result::UnsupportedVersion => "WirehairV2_UnsupportedVersion",
        V2Result::InvalidSize => "WirehairV2_InvalidSize",
        V2Result::ReservedNonzero => "WirehairV2_ReservedNonzero",
        V2Result::UnsupportedProfile => "WirehairV2_UnsupportedProfile",
        V2Result::InvalidDimensions => "WirehairV2_InvalidDimensions",
        V2Result::BadSeed => "WirehairV2_BadSeed",
        V2Result::ExtraInsufficient => "WirehairV2_ExtraInsufficient",
        V2Result::Error => "WirehairV2_Error",
        V2Result::Oom => "WirehairV2_OOM",
        V2Result::UnsupportedPlatform => "WirehairV2_UnsupportedPlatform",
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V2Profile {
    pub struct_bytes: u32,
    pub profile_version: u32,
    pub profile_id: u64,
    pub message_bytes: u64,
    pub block_bytes: u32,
    pub seed_attempt: u8,
    pub reserved: [u8; 3],
}

impl Default for V2Profile {
    fn default() -> Self {
        Self {
            struct_bytes: 32,
            profile_version: WIREHAIR_V2_PROFILE_VERSION,
            profile_id: 0,
            message_bytes: 0,
            block_bytes: 0,
            seed_attempt: 0,
            reserved: [0; 3],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V2EncoderOptions {
    pub struct_bytes: u32,
    pub options_version: u32,
    pub source_policy: u32,
    pub reserved: u32,
}

impl Default for V2EncoderOptions {
    fn default() -> Self {
        Self {
            struct_bytes: 16,
            options_version: WIREHAIR_V2_ENCODER_OPTIONS_VERSION,
            source_policy: WIREHAIR_V2_ENCODER_SOURCE_INDEPENDENT,
            reserved: 0,
        }
    }
}

fn block_count_wide(message_bytes: u64, block_bytes: u32) -> u64 {
    if block_bytes == 0 {
        return 0;
    }
    message_bytes / block_bytes as u64
        + u64::from(message_bytes % block_bytes as u64 != 0)
}

fn validate_dimensions(message_bytes: u64, block_bytes: u32) -> V2Result {
    if message_bytes == 0 || block_bytes == 0 || block_bytes > 0x7fff_ffff {
        return V2Result::InvalidDimensions;
    }
    let block_count = block_count_wide(message_bytes, block_bytes);
    if block_count < CAT_WIREHAIR_MIN_N as u64 || block_count > CAT_WIREHAIR_MAX_N as u64 {
        return V2Result::InvalidDimensions;
    }
    V2Result::Success
}

fn is_supported_profile_id(profile_id: u64) -> bool {
    profile_id == WIREHAIR_V2_PROFILE_CERTIFIED_2026_07
        || profile_id == WIREHAIR_V2_PROFILE_SMALL_K3_2026_09
        || profile_id == WIREHAIR_V2_PROFILE_SMALL_K5_2026_09
        || profile_id == WIREHAIR_V2_PROFILE_SMALL_K8_2026_09
}

fn is_small_profile_id(profile_id: u64) -> bool {
    profile_id == WIREHAIR_V2_PROFILE_SMALL_K3_2026_09
        || profile_id == WIREHAIR_V2_PROFILE_SMALL_K5_2026_09
        || profile_id == WIREHAIR_V2_PROFILE_SMALL_K8_2026_09
}

fn small_shape<const K: usize>(message_bytes: u64, block_bytes: u32) -> bool {
    block_bytes != 0
        && block_bytes <= 268_435_456 / (K as u32 + 1)
        && message_bytes > block_bytes as u64 * (K as u64 - 1)
        && message_bytes <= block_bytes as u64 * K as u64
}

fn options_for_profile_id(profile_id: u64) -> Option<MessagePrecodeEncoderOptions> {
    if profile_id == WIREHAIR_V2_PROFILE_CERTIFIED_2026_07 {
        Some(MessagePrecodeEncoderOptions::default())
    } else {
        None
    }
}

fn validate_host_profile(profile: &V2Profile) -> V2Result {
    if profile.struct_bytes != 32 {
        return V2Result::InvalidSize;
    }
    if profile.profile_version != WIREHAIR_V2_PROFILE_VERSION {
        return V2Result::UnsupportedVersion;
    }
    if profile.reserved != [0; 3] {
        return V2Result::ReservedNonzero;
    }
    if !is_supported_profile_id(profile.profile_id) {
        return V2Result::UnsupportedProfile;
    }
    let dimensions = validate_dimensions(profile.message_bytes, profile.block_bytes);
    if dimensions != V2Result::Success {
        return dimensions;
    }
    if is_small_profile_id(profile.profile_id) {
        let shape = match profile.profile_id {
            WIREHAIR_V2_PROFILE_SMALL_K3_2026_09 => small_shape::<3>(profile.message_bytes, profile.block_bytes),
            WIREHAIR_V2_PROFILE_SMALL_K5_2026_09 => small_shape::<5>(profile.message_bytes, profile.block_bytes),
            _ => small_shape::<8>(profile.message_bytes, profile.block_bytes),
        };
        if !shape {
            return V2Result::InvalidDimensions;
        }
        if profile.seed_attempt != 0 {
            return V2Result::BadSeed;
        }
    }
    V2Result::Success
}

fn map_result(result: WirehairResult) -> V2Result {
    match result {
        WirehairResult::Success => V2Result::Success,
        WirehairResult::NeedMore => V2Result::NeedMore,
        WirehairResult::InvalidInput => V2Result::InvalidInput,
        WirehairResult::BadDenseSeed | WirehairResult::BadPeelSeed => V2Result::BadSeed,
        WirehairResult::BadInputSmallN | WirehairResult::BadInputLargeN => {
            V2Result::InvalidDimensions
        }
        WirehairResult::ExtraInsufficient => V2Result::ExtraInsufficient,
        WirehairResult::Oom => V2Result::Oom,
        WirehairResult::UnsupportedPlatform => V2Result::UnsupportedPlatform,
        WirehairResult::Error => V2Result::Error,
    }
}

fn map_small_result(result: SmallStatus) -> V2Result {
    match result {
        SmallStatus::Success => V2Result::Success,
        SmallStatus::NeedMore => V2Result::NeedMore,
        SmallStatus::InvalidInput => V2Result::InvalidInput,
        SmallStatus::BufferTooSmall => V2Result::BufferTooSmall,
        SmallStatus::OutOfMemory => V2Result::Oom,
        SmallStatus::Conflict => V2Result::Error,
        _ => V2Result::Error,
    }
}

fn stage_encoder_options(options: Option<&V2EncoderOptions>) -> V2Result {
    let Some(o) = options else {
        return V2Result::InvalidInput;
    };
    if o.struct_bytes != 16 {
        return V2Result::InvalidSize;
    }
    if o.options_version != WIREHAIR_V2_ENCODER_OPTIONS_VERSION {
        return V2Result::UnsupportedVersion;
    }
    if o.reserved != 0 {
        return V2Result::ReservedNonzero;
    }
    if o.source_policy != WIREHAIR_V2_ENCODER_SOURCE_INDEPENDENT
        && o.source_policy != WIREHAIR_V2_ENCODER_SOURCE_BORROWED_IMMUTABLE
    {
        return V2Result::InvalidInput;
    }
    V2Result::Success
}

/// Host-native profile validation (no serialization).
pub fn profile_validate_host(profile: &V2Profile) -> V2Result {
    validate_host_profile(profile)
}

/// Validate and serialize a host-native profile to the canonical 32-byte form.
pub fn profile_serialize(profile: &V2Profile) -> Result<[u8; WIREHAIR_V2_PROFILE_SERIALIZED_BYTES], V2Result> {
    let validation = validate_host_profile(profile);
    if validation != V2Result::Success {
        return Err(validation);
    }
    let mut encoded = [0u8; WIREHAIR_V2_PROFILE_SERIALIZED_BYTES];
    encoded[..4].copy_from_slice(&PROFILE_MAGIC);
    encoded[4..6].copy_from_slice(&WIREHAIR_V2_PROFILE_ENCODING_VERSION.to_le_bytes());
    encoded[6..8].copy_from_slice(&(WIREHAIR_V2_PROFILE_SERIALIZED_BYTES as u16).to_le_bytes());
    encoded[8..16].copy_from_slice(&profile.profile_id.to_le_bytes());
    encoded[16..24].copy_from_slice(&profile.message_bytes.to_le_bytes());
    encoded[24..28].copy_from_slice(&profile.block_bytes.to_le_bytes());
    encoded[28] = profile.seed_attempt;
    encoded[29..32].copy_from_slice(&profile.reserved);
    Ok(encoded)
}

/// Parse the canonical 32-byte serialized profile.
pub fn profile_deserialize(
    serialized: &[u8],
) -> Result<V2Profile, V2Result> {
    let mut profile = V2Profile::default();
    if serialized.len() < 4 {
        return Err(V2Result::InvalidSize);
    }
    if serialized[..4] != PROFILE_MAGIC {
        return Err(V2Result::InvalidMagic);
    }
    if serialized.len() < 8 {
        return Err(V2Result::InvalidSize);
    }
    let version = u16::from_le_bytes([serialized[4], serialized[5]]);
    if version != WIREHAIR_V2_PROFILE_ENCODING_VERSION {
        return Err(V2Result::UnsupportedVersion);
    }
    let declared = u16::from_le_bytes([serialized[6], serialized[7]]) as usize;
    if declared != WIREHAIR_V2_PROFILE_SERIALIZED_BYTES || serialized.len() != declared {
        return Err(V2Result::InvalidSize);
    }
    let mut snap = [0u8; WIREHAIR_V2_PROFILE_SERIALIZED_BYTES];
    snap.copy_from_slice(&serialized[..WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]);
    profile.profile_id = u64::from_le_bytes(snap[8..16].try_into().unwrap());
    profile.message_bytes = u64::from_le_bytes(snap[16..24].try_into().unwrap());
    profile.block_bytes = u32::from_le_bytes(snap[24..28].try_into().unwrap());
    profile.seed_attempt = snap[28];
    profile.reserved = [snap[29], snap[30], snap[31]];
    let validation = validate_host_profile(&profile);
    if validation != V2Result::Success {
        return Err(validation);
    }
    Ok(profile)
}

/// Validate a serialized profile without producing host state.
pub fn profile_validate(serialized: &[u8]) -> V2Result {
    match profile_deserialize(serialized) {
        Ok(_) => V2Result::Success,
        Err(e) => e,
    }
}

fn expand_profile(profile: &V2Profile) -> SeedProfile {
    let Some(options) = options_for_profile_id(profile.profile_id) else {
        return SeedProfile::default();
    };
    let block_count = block_count_wide(profile.message_bytes, profile.block_bytes) as u32;
    let mut expanded = seeds::select_seed_profile(block_count, profile.block_bytes);

    let mut params = super::precode::PrecodeParams::default();
    let mut packet_config = super::solve::PacketRowConfig::default();
    super::precode_encode::make_message_precode_configuration(
        &expanded, &options, &mut params, &mut packet_config,
    );
    params.staircase = expanded.dense_count as u32;
    params.dense_anchors = options.dense_anchors;
    params.dense_identity_corner = options.dense_identity_corner;
    params = super::solve::precode_params_for_attempt(&params, profile.seed_attempt as u32);
    packet_config = super::solve::packet_config_for_attempt(&packet_config, profile.seed_attempt as u32);

    let mut system = super::precode::PrecodeSystem::default();
    system.params = params;
    super::precode_encode::bind_message_precode_profile(
        &mut expanded, &options, &system, &packet_config, profile.seed_attempt as u32,
    );
    expanded
}

fn make_public_profile(
    expanded: &SeedProfile,
    message_bytes: u64,
    profile_id: u64,
) -> Result<V2Profile, V2Result> {
    let Some(expected_options) = options_for_profile_id(profile_id) else {
        return Err(V2Result::Error);
    };
    if !expanded.v2_seed_selected
        || expanded.v2_seed_attempt >= K_MAX_PACKET_SEED_ATTEMPTS
        || expanded.v2_precode_contract_version != K_PRECODE_CONTRACT_VERSION
        || expanded.v2_packet_row_contract_version != K_PACKET_ROW_CONTRACT_VERSION
        || expanded.v2_recovery_mix_count != expected_options.recovery_mix_count
        || expanded.v2_dense_anchor_layout != expected_options.dense_anchors as u32
        || expanded.v2_dense_identity_corner != expected_options.dense_identity_corner
        || expanded.v2_precode_seed_salt != expected_options.precode_seed_salt
        || expanded.v2_recovery_row_seed_salt != expected_options.recovery_row_seed_salt
    {
        return Err(V2Result::Error);
    }
    let mut profile = V2Profile::default();
    profile.profile_id = profile_id;
    profile.message_bytes = message_bytes;
    profile.block_bytes = expanded.block_bytes;
    profile.seed_attempt = expanded.v2_seed_attempt as u8;
    let validation = validate_host_profile(&profile);
    if validation != V2Result::Success {
        return Err(validation);
    }
    let canonical = expand_profile(&profile);
    if canonical.block_count != expanded.block_count
        || canonical.block_bytes != expanded.block_bytes
        || canonical.dense_count != expanded.dense_count
        || canonical.peel_seed != expanded.peel_seed
        || canonical.dense_seed != expanded.dense_seed
        || canonical.v2_seed_attempt != expanded.v2_seed_attempt
        || canonical.v2_precode_contract_version != expanded.v2_precode_contract_version
        || canonical.v2_packet_row_contract_version != expanded.v2_packet_row_contract_version
        || canonical.v2_staircase_count != expanded.v2_staircase_count
        || canonical.v2_dense_row_count != expanded.v2_dense_row_count
        || canonical.v2_heavy_row_count != expanded.v2_heavy_row_count
        || canonical.v2_source_hits != expanded.v2_source_hits
        || canonical.v2_precode_seed != expanded.v2_precode_seed
        || canonical.v2_packet_peel_seed != expanded.v2_packet_peel_seed
        || canonical.v2_recovery_mix_count != expanded.v2_recovery_mix_count
        || canonical.v2_dense_anchor_layout != expanded.v2_dense_anchor_layout
        || canonical.v2_dense_identity_corner != expanded.v2_dense_identity_corner
        || canonical.v2_precode_seed_salt != expanded.v2_precode_seed_salt
        || canonical.v2_recovery_row_seed_salt != expanded.v2_recovery_row_seed_salt
    {
        return Err(V2Result::Error);
    }
    Ok(profile)
}

//------------------------------------------------------------------------------
// Public codec handle

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CodecMode {
    Encoder,
    Decoder,
}

#[derive(Clone, Copy)]
enum SmallKind {
    K3,
    K5,
    K8,
}

enum SmallState {
    Enc3(SmallEncoder<'static, 3>),
    Dec3(SmallDecoder<3>),
    Enc5(SmallEncoder<'static, 5>),
    Dec5(SmallDecoder<5>),
    Enc8(SmallEncoder<'static, 8>),
    Dec8(SmallDecoder<8>),
}

/// Opaque encoder or decoder created by the serialized V2 API.
pub struct PublicCodec {
    kind: PublicCodecKind,
    message_bytes: u64,
    block_bytes: u32,
    mode: CodecMode,
    decoded: bool,
}

enum PublicCodecKind {
    Certified(Codec),
    Small(SmallKind, SmallState),
}

fn small_lookup(kind: SmallKind) -> &'static [u8] {
    match kind {
        SmallKind::K3 => small::k3_lookup(),
        SmallKind::K5 => small::k5_lookup(),
        SmallKind::K8 => small::k8_lookup(),
    }
}

impl PublicCodec {
    fn message_block_count(&self) -> u64 {
        block_count_wide(self.message_bytes, self.block_bytes)
    }
}

fn create_encoder_for_profile(
    message: &[u8],
    profile: &V2Profile,
) -> Result<PublicCodec, V2Result> {
    if message.is_empty() {
        return Err(V2Result::InvalidInput);
    }
    if profile.message_bytes > usize::MAX as u64 {
        return Err(V2Result::UnsupportedPlatform);
    }
    if profile.message_bytes != message.len() as u64 {
        return Err(V2Result::InvalidInput);
    }
    let small = match profile.profile_id {
        WIREHAIR_V2_PROFILE_SMALL_K3_2026_09 => Some((SmallKind::K3, 3usize)),
        WIREHAIR_V2_PROFILE_SMALL_K5_2026_09 => Some((SmallKind::K5, 5)),
        WIREHAIR_V2_PROFILE_SMALL_K8_2026_09 => Some((SmallKind::K8, 8)),
        _ => None,
    };
    if let Some((kind, k)) = small {
        let lookup = small_lookup(kind);
        let state = match k {
            3 => {
                let (enc, _) = SmallEncoder::<3>::new(message, profile.block_bytes, lookup)
                    .map_err(map_small_result)?;
                SmallState::Enc3(enc)
            }
            5 => {
                let (enc, _) = SmallEncoder::<5>::new(message, profile.block_bytes, lookup)
                    .map_err(map_small_result)?;
                SmallState::Enc5(enc)
            }
            _ => {
                let (enc, _) = SmallEncoder::<8>::new(message, profile.block_bytes, lookup)
                    .map_err(map_small_result)?;
                SmallState::Enc8(enc)
            }
        };
        return Ok(PublicCodec {
            kind: PublicCodecKind::Small(kind, state),
            message_bytes: profile.message_bytes,
            block_bytes: profile.block_bytes,
            mode: CodecMode::Encoder,
            decoded: false,
        });
    }
    let expanded = expand_profile(profile);
    let mut codec = Codec::new();
    let result = codec.initialize_precode_encoder(
        message,
        profile.message_bytes,
        profile.block_bytes,
        Some(&expanded),
        None,
    );
    if result != WirehairResult::Success {
        return Err(map_result(result));
    }
    Ok(PublicCodec {
        kind: PublicCodecKind::Certified(codec),
        message_bytes: profile.message_bytes,
        block_bytes: profile.block_bytes,
        mode: CodecMode::Encoder,
        decoded: false,
    })
}

fn create_decoder_for_profile(profile: &V2Profile) -> Result<PublicCodec, V2Result> {
    if profile.message_bytes > usize::MAX as u64 {
        return Err(V2Result::UnsupportedPlatform);
    }
    let small = match profile.profile_id {
        WIREHAIR_V2_PROFILE_SMALL_K3_2026_09 => Some((SmallKind::K3, 3usize)),
        WIREHAIR_V2_PROFILE_SMALL_K5_2026_09 => Some((SmallKind::K5, 5)),
        WIREHAIR_V2_PROFILE_SMALL_K8_2026_09 => Some((SmallKind::K8, 8)),
        _ => None,
    };
    if let Some((kind, k)) = small {
        let lookup = small_lookup(kind);
        let state = match k {
            3 => SmallState::Dec3(
                SmallDecoder::<3>::with_dimensions(lookup, profile.message_bytes, profile.block_bytes)
                    .map_err(map_small_result)?,
            ),
            5 => SmallState::Dec5(
                SmallDecoder::<5>::with_dimensions(lookup, profile.message_bytes, profile.block_bytes)
                    .map_err(map_small_result)?,
            ),
            _ => SmallState::Dec8(
                SmallDecoder::<8>::with_dimensions(lookup, profile.message_bytes, profile.block_bytes)
                    .map_err(map_small_result)?,
            ),
        };
        return Ok(PublicCodec {
            kind: PublicCodecKind::Small(kind, state),
            message_bytes: profile.message_bytes,
            block_bytes: profile.block_bytes,
            mode: CodecMode::Decoder,
            decoded: false,
        });
    }
    let expanded = expand_profile(profile);
    let mut codec = Codec::new();
    let result = codec.initialize_precode_decoder(
        profile.message_bytes,
        profile.block_bytes,
        Some(&expanded),
        None,
    );
    if result != WirehairResult::Success {
        return Err(map_result(result));
    }
    Ok(PublicCodec {
        kind: PublicCodecKind::Certified(codec),
        message_bytes: profile.message_bytes,
        block_bytes: profile.block_bytes,
        mode: CodecMode::Decoder,
        decoded: false,
    })
}

/// `wirehair_v2_encoder_create`: certified V2 precode encoder for the
/// CURRENT profile, small K3 for three-block messages.
pub fn encoder_create(message: &[u8], block_bytes: u32) -> Result<(PublicCodec, V2Profile), V2Result> {
    let message_bytes = message.len() as u64;
    if small_shape::<3>(message_bytes, block_bytes) {
        return encoder_create_profile_id(WIREHAIR_V2_PROFILE_SMALL_K3_2026_09, message, block_bytes);
    }
    let dimensions = validate_dimensions(message_bytes, block_bytes);
    if dimensions != V2Result::Success {
        return Err(dimensions);
    }
    if message.is_empty() {
        return Err(V2Result::InvalidInput);
    }
    let options = MessagePrecodeEncoderOptions::default();
    let mut codec = Codec::new();
    let result = codec.initialize_precode_encoder(
        message, message_bytes, block_bytes, None, Some(&options),
    );
    if result != WirehairResult::Success {
        return Err(map_result(result));
    }
    let profile = make_public_profile(codec.profile(), message_bytes, WIREHAIR_V2_PROFILE_CURRENT)?;
    Ok((
        PublicCodec {
            kind: PublicCodecKind::Certified(codec),
            message_bytes,
            block_bytes,
            mode: CodecMode::Encoder,
            decoded: false,
        },
        profile,
    ))
}

/// `wirehair_v2_encoder_create_profile_id`: explicit profile id selection.
pub fn encoder_create_profile_id(
    profile_id: u64,
    message: &[u8],
    block_bytes: u32,
) -> Result<(PublicCodec, V2Profile), V2Result> {
    if !is_supported_profile_id(profile_id) {
        return Err(V2Result::UnsupportedProfile);
    }
    if is_small_profile_id(profile_id) {
        let message_bytes = message.len() as u64;
        let shape_ok = match profile_id {
            WIREHAIR_V2_PROFILE_SMALL_K3_2026_09 => small_shape::<3>(message_bytes, block_bytes),
            WIREHAIR_V2_PROFILE_SMALL_K5_2026_09 => small_shape::<5>(message_bytes, block_bytes),
            _ => small_shape::<8>(message_bytes, block_bytes),
        };
        if !shape_ok {
            return Err(V2Result::InvalidDimensions);
        }
        let mut profile = V2Profile::default();
        profile.profile_id = profile_id;
        profile.message_bytes = message_bytes;
        profile.block_bytes = block_bytes;
        profile.seed_attempt = 0;
        let v = validate_host_profile(&profile);
        if v != V2Result::Success { return Err(v); }
        let codec = create_encoder_for_profile(message, &profile)?;
        return Ok((codec, profile));
    }
    if profile_id != WIREHAIR_V2_PROFILE_CERTIFIED_2026_07 {
        return Err(V2Result::UnsupportedProfile);
    }
    // Same as encoder_create but binds the explicit certified id.
    let message_bytes = message.len() as u64;
    let dimensions = validate_dimensions(message_bytes, block_bytes);
    if dimensions != V2Result::Success {
        return Err(dimensions);
    }
    if message.is_empty() {
        return Err(V2Result::InvalidInput);
    }
    let options = MessagePrecodeEncoderOptions::default();
    let mut codec = Codec::new();
    let result = codec.initialize_precode_encoder(
        message, message_bytes, block_bytes, None, Some(&options),
    );
    if result != WirehairResult::Success {
        return Err(map_result(result));
    }
    let profile = make_public_profile(codec.profile(), message_bytes, profile_id)?;
    Ok((
        PublicCodec {
            kind: PublicCodecKind::Certified(codec),
            message_bytes,
            block_bytes,
            mode: CodecMode::Encoder,
            decoded: false,
        },
        profile,
    ))
}

/// `wirehair_v2_decoder_create`: decoder from a serialized profile.
pub fn decoder_create(serialized_profile: &[u8]) -> Result<PublicCodec, V2Result> {
    let profile = profile_deserialize(serialized_profile)?;
    create_decoder_for_profile(&profile)
}

/// `wirehair_v2_encode`.
pub fn encode(
    codec: &mut PublicCodec,
    block_id: u32,
    block_data_out: &mut [u8],
    output_capacity: u32,
) -> Result<u32, V2Result> {
    if codec.mode != CodecMode::Encoder {
        return Err(V2Result::InvalidInput);
    }
    let block_count = codec.message_block_count();
    let mut required = codec.block_bytes;
    if block_count != 0 && block_id as u64 == block_count - 1 {
        required = (codec.message_bytes - (block_count - 1) * codec.block_bytes as u64) as u32;
    }
    if block_data_out.is_empty() {
        return Err(V2Result::InvalidInput);
    }
    if (block_data_out.len() as u64) < required as u64 {
        return Err(V2Result::BufferTooSmall);
    }
    let _ = output_capacity;
    match &mut codec.kind {
        PublicCodecKind::Small(kind, SmallState::Enc3(enc)) if matches!(kind, SmallKind::K3) => {
            let r = enc.encode_into(small_lookup(SmallKind::K3), block_id, block_data_out);
            let v = map_small_result(r.status);
            if v != V2Result::Success { return Err(v); }
            Ok(r.bytes_written as u32)
        }
        PublicCodecKind::Small(kind, SmallState::Enc5(enc)) if matches!(kind, SmallKind::K5) => {
            let r = enc.encode_into(small_lookup(SmallKind::K5), block_id, block_data_out);
            let v = map_small_result(r.status);
            if v != V2Result::Success { return Err(v); }
            Ok(r.bytes_written as u32)
        }
        PublicCodecKind::Small(kind, SmallState::Enc8(enc)) if matches!(kind, SmallKind::K8) => {
            let r = enc.encode_into(small_lookup(SmallKind::K8), block_id, block_data_out);
            let v = map_small_result(r.status);
            if v != V2Result::Success { return Err(v); }
            Ok(r.bytes_written as u32)
        }
        PublicCodecKind::Certified(c) => {
            let mut data_bytes = 0u32;
            let r = c.encode(block_id, block_data_out, codec.block_bytes, &mut data_bytes);
            if r != WirehairResult::Success {
                return Err(map_result(r));
            }
            Ok(data_bytes)
        }
        _ => Err(V2Result::InvalidInput),
    }
}

/// `wirehair_v2_decode`.
pub fn decode(
    codec: &mut PublicCodec,
    block_id: u32,
    block_data: &[u8],
) -> V2Result {
    if codec.mode != CodecMode::Decoder || block_data.is_empty() {
        return V2Result::InvalidInput;
    }
    let result = match &mut codec.kind {
        PublicCodecKind::Small(kind, SmallState::Dec3(dec)) if matches!(kind, SmallKind::K3) => {
            map_small_result(dec.feed(small_lookup(SmallKind::K3), block_id, block_data).status)
        }
        PublicCodecKind::Small(kind, SmallState::Dec5(dec)) if matches!(kind, SmallKind::K5) => {
            map_small_result(dec.feed(small_lookup(SmallKind::K5), block_id, block_data).status)
        }
        PublicCodecKind::Small(kind, SmallState::Dec8(dec)) if matches!(kind, SmallKind::K8) => {
            map_small_result(dec.feed(small_lookup(SmallKind::K8), block_id, block_data).status)
        }
        PublicCodecKind::Certified(c) => map_result(c.decode(block_id, block_data)),
        _ => V2Result::InvalidInput,
    };
    if result == V2Result::Success {
        codec.decoded = true;
    }
    result
}

/// `wirehair_v2_recover`.
pub fn recover(codec: &mut PublicCodec, message_out: &mut [u8]) -> V2Result {
    if codec.mode != CodecMode::Decoder {
        return V2Result::InvalidInput;
    }
    if message_out.len() as u64 != codec.message_bytes {
        return V2Result::BufferTooSmall;
    }
    if !codec.decoded {
        return V2Result::NeedMore;
    }
    match &mut codec.kind {
        PublicCodecKind::Small(kind, SmallState::Dec3(dec)) if matches!(kind, SmallKind::K3) => {
            map_small_result(dec.recover_into(message_out).status)
        }
        PublicCodecKind::Small(kind, SmallState::Dec5(dec)) if matches!(kind, SmallKind::K5) => {
            map_small_result(dec.recover_into(message_out).status)
        }
        PublicCodecKind::Small(kind, SmallState::Dec8(dec)) if matches!(kind, SmallKind::K8) => {
            map_small_result(dec.recover_into(message_out).status)
        }
        PublicCodecKind::Certified(c) => map_result(c.recover(message_out)),
        _ => V2Result::InvalidInput,
    }
}

/// `wirehair_v2_encoder_detach_input`: no-op for the safe API (the encoder
/// never borrows the message beyond initialization).
pub fn encoder_detach_input(_codec: &mut PublicCodec) -> V2Result {
    V2Result::Success
}

/// `wirehair_v2_free`: dropping the handle frees everything.
pub fn free(_codec: PublicCodec) {}

/// Options-staging validation shared by the `*_with_options` variants.
pub fn stage_encoder_options_check(options: &V2EncoderOptions) -> V2Result {
    stage_encoder_options(Some(options))
}

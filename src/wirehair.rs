//! Safe Rust API mirroring the legacy `wirehair_*` C API (wirehair.h).
//!
//! The encoder always copies the input message (equivalent to
//! `wirehair_encoder_create_owned`); block bytes produced are identical to
//! the C library for the same profile.

use crate::codec::{Codec, Mode, WirehairResult, WireProfile};

pub const WIREHAIR_VERSION: i32 = 2;
pub const WIREHAIR_WIRE_PROFILE_VERSION: u32 = 1;

pub const WIREHAIR_LEGACY_PROFILE_PRE_FIXUP: u64 = 0xe1b9_f77f_1c90_f680;
pub const WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07: u64 = 0x4d24_1359_db07_bb07;
pub const WIREHAIR_LEGACY_PROFILE_CURRENT: u64 = WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07;

pub const WIREHAIR_ENCODER_OWN_INPUT: u32 = 1;

#[derive(Clone, Copy)]
pub struct WireProfileDescriptor {
    pub profile_id: u64,
}

impl WireProfileDescriptor {
    pub fn new(profile_id: u64) -> Result<Self, WirehairResult> {
        match profile_id {
            WIREHAIR_LEGACY_PROFILE_PRE_FIXUP | WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07 => {
                Ok(Self { profile_id })
            }
            _ => Err(WirehairResult::InvalidInput),
        }
    }
}

fn check(result: WirehairResult) -> Result<(), WirehairResult> {
    if result == WirehairResult::Success {
        Ok(())
    } else {
        Err(result)
    }
}

fn resolve_profile(profile_id: u64) -> Result<WireProfile, WirehairResult> {
    match profile_id {
        WIREHAIR_LEGACY_PROFILE_PRE_FIXUP => Ok(WireProfile::LegacyPreFixup),
        WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07 | WIREHAIR_LEGACY_PROFILE_CURRENT => {
            Ok(WireProfile::LegacyCurrent)
        }
        _ => Err(WirehairResult::InvalidInput),
    }
}

//------------------------------------------------------------------------------
// Encoder

pub struct Encoder {
    codec: Codec,
}

impl Encoder {
    /// Create an encoder, copying `message` (message_bytes = message.len()).
    pub fn new(message: &[u8], block_bytes: u32) -> Result<Self, WirehairResult> {
        Self::with_profile(message, block_bytes, WIREHAIR_LEGACY_PROFILE_CURRENT)
    }

    pub fn with_profile(
        message: &[u8],
        block_bytes: u32,
        profile_id: u64,
    ) -> Result<Self, WirehairResult> {
        let profile = resolve_profile(profile_id)?;
        let mut codec = Codec::new();
        codec.set_wire_profile(profile);
        check(codec.initialize_encoder(message.len() as u64, block_bytes))?;
        check(codec.encode_feed(message, true))?;
        Ok(Self { codec })
    }

    /// Number of message blocks N.
    pub fn block_count(&self) -> u32 {
        self.codec.block_count as u32
    }

    /// Bytes per block.
    pub fn block_bytes(&self) -> u32 {
        self.codec.block_bytes as u32
    }

    /// Bytes in the final (possibly partial) block of the *message*.
    pub fn message_bytes(&self) -> u64 {
        (self.codec.block_count as u64 - 1) * self.codec.block_bytes as u64
            + self.codec.input_final_bytes as u64
    }

    /// Encode block `block_id` into `out`.  Returns bytes written.
    /// Systematic blocks (id < N) return the original data.
    pub fn encode(&mut self, block_id: u32, out: &mut [u8]) -> Result<u32, WirehairResult> {
        if !self.codec.can_encode() {
            return Err(WirehairResult::InvalidInput);
        }
        let written = self.codec.encode(block_id, out);
        if written == 0 {
            return Err(WirehairResult::InvalidInput);
        }
        Ok(written)
    }

    /// Release the staged copy of the input message.
    pub fn detach_input(&mut self) -> WirehairResult {
        self.codec.detach_input()
    }

    /// Consume into the inner codec (advanced use).
    pub fn into_codec(self) -> Codec {
        self.codec
    }
}

//------------------------------------------------------------------------------
// Decoder

pub struct Decoder {
    codec: Codec,
}

impl Decoder {
    /// Create a decoder for a message of `message_bytes` split into
    /// `block_bytes`-sized blocks.
    pub fn new(message_bytes: u64, block_bytes: u32) -> Result<Self, WirehairResult> {
        Self::with_profile(message_bytes, block_bytes, WIREHAIR_LEGACY_PROFILE_CURRENT)
    }

    pub fn with_profile(
        message_bytes: u64,
        block_bytes: u32,
        profile_id: u64,
    ) -> Result<Self, WirehairResult> {
        let profile = resolve_profile(profile_id)?;
        let mut codec = Codec::new();
        codec.set_wire_profile(profile);
        check(codec.initialize_decoder(message_bytes, block_bytes))?;
        Ok(Self { codec })
    }

    pub fn block_count(&self) -> u32 {
        self.codec.block_count as u32
    }

    pub fn block_bytes(&self) -> u32 {
        self.codec.block_bytes as u32
    }

    /// Feed one received block.  `data` must be `block_bytes` long, except
    /// for the final systematic block which may be `output_final_bytes`.
    pub fn decode(&mut self, block_id: u32, data: &[u8]) -> WirehairResult {
        if !self.codec.can_decode() {
            return WirehairResult::InvalidInput;
        }
        self.codec.decode_feed(block_id, data)
    }

    /// Reconstruct the whole message into `out` (must be exactly message size).
    pub fn recover(&mut self, out: &mut [u8]) -> WirehairResult {
        self.codec.reconstruct_output(out)
    }

    /// Reconstruct a single message block (0..N-1).
    pub fn recover_block(&mut self, block_id: u32, out: &mut [u8]) -> Result<u32, WirehairResult> {
        if block_id > 0xffff {
            return Err(WirehairResult::InvalidInput);
        }
        let (result, written) = self.codec.reconstruct_block(
            block_id as u16,
            out,
            out.len() as u32,
        );
        if result != WirehairResult::Success {
            return Err(result);
        }
        Ok(written)
    }

    /// Convert a completed decoder into an encoder for the same message.
    pub fn becomes_encoder(mut self) -> Result<Encoder, WirehairResult> {
        if self.codec.mode != Mode::DecodeComplete {
            return Err(WirehairResult::InvalidInput);
        }
        check(self.codec.initialize_encoder_from_decoder())?;
        Ok(Encoder { codec: self.codec })
    }

    /// Consume into the inner codec (advanced use).
    pub fn into_codec(self) -> Codec {
        self.codec
    }
}

//------------------------------------------------------------------------------
// Convenience round-trip helpers (used by tests/benches)

/// Encode `message` and return all `block_count + extra` encoded blocks is
/// caller-driven; this helper just does create+feed.
pub fn encoder_create(
    message: &[u8],
    block_bytes: u32,
) -> Result<Encoder, WirehairResult> {
    Encoder::new(message, block_bytes)
}

pub fn decoder_create(
    message_bytes: u64,
    block_bytes: u32,
) -> Result<Decoder, WirehairResult> {
    Decoder::new(message_bytes, block_bytes)
}

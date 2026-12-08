//! V2 codec facade: dispatches between the WH1 codec and the V2 precode
//! encoder/decoder, mirroring codec/WirehairV2Codec.cpp.

use crate::codec::{Codec as Wh1Codec, WirehairResult};
use crate::tools::{CAT_WIREHAIR_MAX_N, CAT_WIREHAIR_MIN_N};

use super::precode_encode::{
    MessagePrecodeEncoder, MessagePrecodeEncoderOptions, has_message_precode_contract_state,
};
use super::precode_decode::MessagePrecodeDecoder;
use super::seeds::{self, SeedProfile};

fn block_count_wide(message_bytes: u64, block_bytes: u32) -> u64 {
    message_bytes / block_bytes as u64
        + u64::from(message_bytes % block_bytes as u64 != 0)
}

fn validate_codec_input(message_bytes: u64, block_bytes: u32) -> WirehairResult {
    if message_bytes < 1 || block_bytes < 1 {
        return WirehairResult::InvalidInput;
    }
    let block_count = block_count_wide(message_bytes, block_bytes);
    if block_count < CAT_WIREHAIR_MIN_N as u64 {
        return WirehairResult::BadInputSmallN;
    }
    if block_count > CAT_WIREHAIR_MAX_N as u64 {
        return WirehairResult::BadInputLargeN;
    }
    WirehairResult::Success
}

pub struct Codec {
    impl_: Option<Wh1Codec>,
    precode_impl: Option<MessagePrecodeEncoder>,
    precode_decoder_impl: Option<MessagePrecodeDecoder>,
    current_profile: SeedProfile,
}

impl Codec {
    pub fn new() -> Self {
        Self {
            impl_: None,
            precode_impl: None,
            precode_decoder_impl: None,
            current_profile: SeedProfile::default(),
        }
    }

    pub fn initialize_encoder(
        &mut self,
        message: &[u8],
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
    ) -> WirehairResult {
        if message.is_empty() {
            return WirehairResult::InvalidInput;
        }
        let input_result = validate_codec_input(message_bytes, block_bytes);
        if input_result != WirehairResult::Success {
            return input_result;
        }
        let block_count = block_count_wide(message_bytes, block_bytes) as u32;
        if let Some(p) = seed_override {
            if p.block_count != block_count
                || p.block_bytes != block_bytes
                || has_message_precode_contract_state(p)
            {
                return WirehairResult::InvalidInput;
            }
        }
        let profile = match seed_override {
            Some(p) => p.clone(),
            None => seeds::select_seed_profile(block_count, block_bytes),
        };

        let mut next = Wh1Codec::new();
        next.override_seeds(profile.dense_count, profile.peel_seed, profile.dense_seed);
        let mut result = next.initialize_encoder(message_bytes, block_bytes);
        if result == WirehairResult::Success {
            result = next.encode_feed(message, true);
        }
        if result != WirehairResult::Success {
            return result;
        }
        self.current_profile = profile;
        self.impl_ = Some(next);
        self.precode_impl = None;
        self.precode_decoder_impl = None;
        WirehairResult::Success
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize_precode_encoder(
        &mut self,
        message: &[u8],
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
        options: Option<&MessagePrecodeEncoderOptions>,
    ) -> WirehairResult {
        if message.is_empty() {
            return WirehairResult::InvalidInput;
        }
        let input_result = validate_codec_input(message_bytes, block_bytes);
        if input_result != WirehairResult::Success {
            return input_result;
        }
        let block_count = block_count_wide(message_bytes, block_bytes) as u32;
        if let Some(p) = seed_override {
            if p.block_count != block_count || p.block_bytes != block_bytes {
                return WirehairResult::InvalidInput;
            }
        }

        let mut next = MessagePrecodeEncoder::new();
        let result = next.initialize_result(
            message,
            message_bytes,
            block_bytes,
            seed_override,
            options,
        );
        if result != WirehairResult::Success {
            return result;
        }
        self.current_profile = next.profile.clone();
        self.precode_impl = Some(next);
        self.precode_decoder_impl = None;
        self.impl_ = None;
        WirehairResult::Success
    }

    pub fn initialize_decoder(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
    ) -> WirehairResult {
        let input_result = validate_codec_input(message_bytes, block_bytes);
        if input_result != WirehairResult::Success {
            return input_result;
        }
        let block_count = block_count_wide(message_bytes, block_bytes) as u32;
        if let Some(p) = seed_override {
            if p.block_count != block_count
                || p.block_bytes != block_bytes
                || has_message_precode_contract_state(p)
            {
                return WirehairResult::InvalidInput;
            }
        }
        let profile = match seed_override {
            Some(p) => p.clone(),
            None => seeds::select_seed_profile(block_count, block_bytes),
        };

        let mut next = Wh1Codec::new();
        next.override_seeds(profile.dense_count, profile.peel_seed, profile.dense_seed);
        let result = next.initialize_decoder(message_bytes, block_bytes);
        if result != WirehairResult::Success {
            return result;
        }
        self.current_profile = profile;
        self.impl_ = Some(next);
        self.precode_impl = None;
        self.precode_decoder_impl = None;
        WirehairResult::Success
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize_precode_decoder(
        &mut self,
        message_bytes: u64,
        block_bytes: u32,
        seed_override: Option<&SeedProfile>,
        options: Option<&MessagePrecodeEncoderOptions>,
    ) -> WirehairResult {
        let input_result = validate_codec_input(message_bytes, block_bytes);
        if input_result != WirehairResult::Success {
            return input_result;
        }
        let block_count = block_count_wide(message_bytes, block_bytes) as u32;
        if let Some(p) = seed_override {
            if p.block_count != block_count || p.block_bytes != block_bytes {
                return WirehairResult::InvalidInput;
            }
        }

        let mut next = MessagePrecodeDecoder::new();
        let result = next.initialize_result(
            message_bytes,
            block_bytes,
            seed_override,
            options,
        );
        if result != WirehairResult::Success {
            return result;
        }
        self.current_profile = next.profile.clone();
        self.precode_decoder_impl = Some(next);
        self.precode_impl = None;
        self.impl_ = None;
        WirehairResult::Success
    }

    pub fn encode(
        &mut self,
        block_id: u32,
        block_out: &mut [u8],
        out_bytes: u32,
        data_bytes_out: &mut u32,
    ) -> WirehairResult {
        if block_out.is_empty() {
            return WirehairResult::InvalidInput;
        }
        if let Some(enc) = self.precode_impl.as_mut() {
            if enc.is_initialized() {
                return enc.encode_result(block_id, block_out, out_bytes, data_bytes_out, None);
            }
        }
        if self.precode_decoder_impl.is_some() {
            return WirehairResult::InvalidInput;
        }
        let Some(codec) = self.impl_.as_mut() else {
            *data_bytes_out = 0;
            return WirehairResult::InvalidInput;
        };
        let written = codec.encode(block_id, block_out);
        *data_bytes_out = written;
        if written == 0 {
            return WirehairResult::InvalidInput;
        }
        WirehairResult::Success
    }

    pub fn release_precode_encoder_systematic_cache(&mut self) -> WirehairResult {
        match self.precode_impl.as_mut() {
            Some(enc) if enc.is_initialized() => {
                enc.release_systematic_source_cache();
                WirehairResult::Success
            }
            _ => WirehairResult::InvalidInput,
        }
    }

    pub fn release_precode_decoder_systematic_cache(&mut self) -> WirehairResult {
        match self.precode_decoder_impl.as_mut() {
            Some(dec) if dec.is_initialized() => {
                dec.release_systematic_packet_cache();
                WirehairResult::Success
            }
            _ => WirehairResult::InvalidInput,
        }
    }

    pub fn decode(&mut self, block_id: u32, block_in: &[u8]) -> WirehairResult {
        if block_in.is_empty() {
            return WirehairResult::InvalidInput;
        }
        if self.precode_impl.is_some() {
            return WirehairResult::InvalidInput;
        }
        if let Some(dec) = self.precode_decoder_impl.as_mut() {
            if dec.is_initialized() {
                return dec.decode_result(block_id, block_in);
            }
        }
        let Some(codec) = self.impl_.as_mut() else {
            return WirehairResult::InvalidInput;
        };
        codec.decode_feed(block_id, block_in)
    }

    pub fn recover(&mut self, message_out: &mut [u8]) -> WirehairResult {
        if message_out.is_empty() {
            return WirehairResult::InvalidInput;
        }
        if self.precode_impl.is_some() {
            return WirehairResult::InvalidInput;
        }
        if let Some(dec) = self.precode_decoder_impl.as_mut() {
            if dec.is_initialized() {
                return dec.recover_result(message_out);
            }
        }
        let Some(codec) = self.impl_.as_mut() else {
            return WirehairResult::InvalidInput;
        };
        codec.reconstruct_output(message_out)
    }

    pub fn profile(&self) -> &SeedProfile {
        &self.current_profile
    }
}

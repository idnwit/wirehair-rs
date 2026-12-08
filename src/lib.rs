pub mod codec;
pub mod k6;
mod k6_lookup;
mod small_k3_lookup;
mod small_k5_lookup;
mod small_k8_lookup;
pub mod small;
pub mod v2;
pub mod gf256;
pub mod gf256_simd;
pub mod tables;
pub mod tools;
pub mod wirehair;

pub use codec::WirehairResult;
pub use wirehair::{Decoder, Encoder};

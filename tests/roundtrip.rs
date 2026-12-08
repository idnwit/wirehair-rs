//! End-to-end roundtrip tests for every codec family.
//!
//! Byte-identical wire compatibility with the C reference is verified
//! separately by the cross-check harnesses; these tests guarantee each
//! codec can encode and recover its own output.

use wirehair_rs::k6::{self, K6Status};
use wirehair_rs::small::{self, SmallStatus};
use wirehair_rs::v2::profile as vp;
use wirehair_rs::{Decoder, Encoder, WirehairResult};

fn message(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_add(i as u8).wrapping_mul(31)).collect()
}

//------------------------------------------------------------------------------
// WH1 (legacy codec)

#[test]
fn wh1_roundtrip() {
    for &(nblocks, bb) in &[(2u64, 100u32), (40, 512), (200, 1400)] {
        let msg = message(7, (nblocks * bb as u64) as usize);
        let mut enc = Encoder::new(&msg, bb).unwrap();
        let n = enc.block_count() as u32;

        let mut dec = Decoder::new(msg.len() as u64, bb).unwrap();
        let mut buf = vec![0u8; bb as usize];
        // Feed all systematic + 16 recovery blocks.
        for id in 0..n + 16 {
            let w = enc.encode(id, &mut buf).unwrap() as usize;
            let r = dec.decode(id, &buf[..w]);
        assert!(matches!(r, WirehairResult::Success | WirehairResult::NeedMore), "WH1 decode -> {:?}", r);
        }
        let mut out = vec![0u8; msg.len()];
        assert_eq!(dec.recover(&mut out), WirehairResult::Success);
        assert_eq!(out, msg, "WH1 n={} bb={}", nblocks, bb);
    }
}

#[test]
fn wh1_lossy_decode() {
    let nblocks = 60u64;
    let bb = 400u32;
    let msg = message(3, (nblocks * bb as u64) as usize);
    let mut enc = Encoder::new(&msg, bb).unwrap();
    let n = enc.block_count() as u32;
    let mut dec = Decoder::new(msg.len() as u64, bb).unwrap();
    let mut buf = vec![0u8; bb as usize];
    // Drop every 4th systematic block; still enough equations.
    for id in 0..n + 40 {
        if id < n && id % 4 == 1 {
            continue;
        }
        let w = enc.encode(id, &mut buf).unwrap() as usize;
        let r = dec.decode(id, &buf[..w]);
        assert!(matches!(r, WirehairResult::Success | WirehairResult::NeedMore), "WH1 decode -> {:?}", r);
    }
    let mut out = vec![0u8; msg.len()];
    assert_eq!(dec.recover(&mut out), WirehairResult::Success);
    assert_eq!(out, msg);
}

//------------------------------------------------------------------------------
// WH2 / V2 (certified precode profile)

#[test]
fn v2_roundtrip() {
    for &(msgbytes, bb) in &[(1000u64 * 1400, 1400u32), (5000 * 1000, 1000), (300 * 4096, 4096)] {
        let msg = message(11, msgbytes as usize);
        let (mut enc, profile) = vp::encoder_create(&msg, bb).unwrap();

        // Serialized profile must round-trip.
        let ser = vp::profile_serialize(&profile).unwrap();
        assert_eq!(vp::profile_validate(&ser), vp::V2Result::Success);
        assert_eq!(vp::profile_deserialize(&ser).unwrap().message_bytes, msgbytes);

        let mut dec = vp::decoder_create(&ser).unwrap();
        let n = vp::profile_deserialize(&ser).unwrap();
        let block_count = (msgbytes + bb as u64 - 1) / bb as u64;
        let mut buf = vec![0u8; bb as usize];
        for id in 0..(block_count as u32) + 50 {
            let w = vp::encode(&mut enc, id, &mut buf, bb).unwrap() as usize;
            let r = vp::decode(&mut dec, id, &buf[..w]);
            assert!(r == vp::V2Result::Success || r == vp::V2Result::NeedMore);
        }
        let _ = n;
        let mut out = vec![0u8; msgbytes as usize];
        assert_eq!(vp::recover(&mut dec, &mut out), vp::V2Result::Success);
        assert_eq!(out, msg, "V2 {} bytes bb={}", msgbytes, bb);
    }
}

#[test]
fn v2_lossy_decode() {
    let msgbytes = 1000u64 * 1400;
    let bb = 1400u32;
    let msg = message(5, msgbytes as usize);
    let (mut enc, profile) = vp::encoder_create(&msg, bb).unwrap();
    let ser = vp::profile_serialize(&profile).unwrap();
    let mut dec = vp::decoder_create(&ser).unwrap();
    let block_count = msgbytes / bb as u64;
    let mut buf = vec![0u8; bb as usize];
    // Drop ~4% of systematic ids, keep all recovery.
    for id in 0..(block_count as u32) + 80 {
        if (id as u64) < block_count && id % 25 == 7 {
            continue;
        }
        let w = vp::encode(&mut enc, id, &mut buf, bb).unwrap() as usize;
        let r = vp::decode(&mut dec, id, &buf[..w]);
        assert!(r == vp::V2Result::Success || r == vp::V2Result::NeedMore);
    }
    let mut out = vec![0u8; msgbytes as usize];
    assert_eq!(vp::recover(&mut dec, &mut out), vp::V2Result::Success);
    assert_eq!(out, msg);
}

//------------------------------------------------------------------------------
// Small codecs (K3 public API, K5/K8 core)

#[test]
fn small_k3_roundtrip() {
    let bb = 500u32;
    let msg = message(9, 3 * bb as usize);
    let (enc, profile) = small::k3::encoder_create(&msg, bb).unwrap();
    assert_eq!(small::k3::profile_validate(&profile), SmallStatus::Success);
    let mut dec = small::k3::decoder_create(&profile).unwrap();
    let mut buf = vec![0u8; bb as usize];
    for id in 0..8u32 {
        let w = enc.encode_into(small::k3_lookup(), id, &mut buf).bytes_written as usize;
        dec.feed(small::k3_lookup(), id, &buf[..w]);
    }
    let mut out = vec![0u8; msg.len()];
    dec.recover_into(&mut out);
    assert_eq!(out, msg);
}

#[test]
fn small_k5_k8_roundtrip() {
    for (k, bb) in [(5usize, 300u32), (8, 200)] {
        let msg2 = message(4, k * bb as usize);
        match k {
            5 => {
                let (e, _prof) = small::SmallEncoder::<5>::new(&msg2, bb, small::k5_lookup()).unwrap();
                let mut d = small::SmallDecoder::<5>::with_dimensions(small::k5_lookup(), msg2.len() as u64, bb).unwrap();
                let mut buf = vec![0u8; bb as usize];
                for id in 0..12u32 {
                    let w = e.encode_into(small::k5_lookup(), id, &mut buf).bytes_written as usize;
                    d.feed(small::k5_lookup(), id, &buf[..w]);
                }
                let mut out = vec![0u8; msg2.len()];
                d.recover_into(&mut out);
                assert_eq!(out, msg2, "small K5");
            }
            _ => {
                let (e, _prof) = small::SmallEncoder::<8>::new(&msg2, bb, small::k8_lookup()).unwrap();
                let mut d = small::SmallDecoder::<8>::with_dimensions(small::k8_lookup(), msg2.len() as u64, bb).unwrap();
                let mut buf = vec![0u8; bb as usize];
                for id in 0..16u32 {
                    let w = e.encode_into(small::k8_lookup(), id, &mut buf).bytes_written as usize;
                    d.feed(small::k8_lookup(), id, &buf[..w]);
                }
                let mut out = vec![0u8; msg2.len()];
                d.recover_into(&mut out);
                assert_eq!(out, msg2, "small K8");
            }
        }
    }
}

//------------------------------------------------------------------------------
// K6 codec

#[test]
fn k6_roundtrip() {
    let bb = 1000u32;
    let msg = message(6, 6 * bb as usize);
    let (enc, profile) = k6::Encoder::new(&msg, bb).unwrap();
    assert_eq!(k6::profile_validate(&profile), K6Status::Success);
    let mut dec = k6::Decoder::new(&profile).unwrap();
    let mut buf = vec![0u8; bb as usize];
    for id in 0..10u32 {
        let w = enc.encode_into(id, &mut buf).bytes_written as usize;
        dec.feed(id, &buf[..w]);
    }
    let mut out = vec![0u8; msg.len()];
    dec.recover_into(&mut out);
    assert_eq!(out, msg);
}

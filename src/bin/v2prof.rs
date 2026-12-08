//! Rust cross-check harness mirroring v2prof.cpp.
//!
//!   v2prof enc <msgfile> <bb> <count> <outblocks> <outprofile>
//!   v2prof dec <profilefile> <blocks> <out>

use std::io::Write;
use wirehair_rs::v2::profile as vp;

fn read_file(path: &str) -> Vec<u8> {
    std::fs::read(path).expect("read file")
}

fn do_enc(msgpath: &str, bb: u32, count: u32, outblocks: &str, outprof: &str) {
    let msg = read_file(msgpath);
    let (mut codec, profile) = vp::encoder_create(&msg, bb).expect("encoder_create");
    let ser = vp::profile_serialize(&profile).expect("serialize");
    let mut out = Vec::new();
    out.extend_from_slice(&(count as u32).to_le_bytes());
    let mut buf = vec![0u8; bb as usize];
    for id in 0..count {
        let w = vp::encode(&mut codec, id, &mut buf, bb).expect("encode") as usize;
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(w as u32).to_le_bytes());
        out.extend_from_slice(&buf[..w]);
    }
    std::fs::File::create(outblocks).unwrap().write_all(&out).unwrap();
    std::fs::File::create(outprof).unwrap().write_all(&ser).unwrap();
}

fn do_dec(profpath: &str, blocks: &str, outpath: &str) {
    let prof = read_file(profpath);
    let mut codec = vp::decoder_create(&prof).expect("decoder_create");
    let bl = read_file(blocks);
    let mut pos = 0usize;
    let rd32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bl[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let n = rd32(&mut pos);
    for _ in 0..n {
        let id = rd32(&mut pos);
        let len = rd32(&mut pos) as usize;
        let data = bl[pos..pos + len].to_vec();
        pos += len;
        let r = vp::decode(&mut codec, id, &data);
        assert!(r == vp::V2Result::Success || r == vp::V2Result::NeedMore, "decode id={} -> {:?}", id, r);
    }
    let parsed = vp::profile_deserialize(&prof).unwrap();
    let mut out = vec![0u8; parsed.message_bytes as usize];
    let r = vp::recover(&mut codec, &mut out);
    assert_eq!(r, vp::V2Result::Success, "recover -> {:?}", r);
    std::fs::File::create(outpath).unwrap().write_all(&out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "enc" => do_enc(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), &args[5], &args[6]),
        "dec" => do_dec(&args[2], &args[3], &args[4]),
        _ => std::process::exit(2),
    }
}

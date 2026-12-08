//! Rust cross-check harness mirroring cwh.cpp CLI.
//!
//!   rswh enc <msgfile> <block_bytes> <count> <profile_id_dec> <out.bin>
//!   rswh dec <message_bytes> <block_bytes> <blocks.bin> <keepfile|-> <profile_id_dec> <out.bin>
//!   rswh encdec <msgfile> <block_bytes> <dropcount> <seed> <profile_id_dec> <out.bin>

use std::io::{Read, Write};
use wirehair_rs::codec::WirehairResult;
use wirehair_rs::wirehair::{
    Decoder, Encoder, WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07,
    WIREHAIR_LEGACY_PROFILE_PRE_FIXUP,
};

fn profile(profile_id: u64) -> u64 {
    if profile_id == 0 {
        WIREHAIR_LEGACY_PROFILE_FIXUPS_2026_07
    } else {
        profile_id
    }
}

fn read_file(path: &str) -> Vec<u8> {
    std::fs::read(path).expect("read file")
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn do_enc(msgpath: &str, bb: u32, count: u32, prof: u64, outpath: &str) {
    let msg = read_file(msgpath);
    let mut enc = Encoder::with_profile(&msg, bb, profile(prof)).expect("encoder create");
    let mut out = Vec::new();
    write_u32(&mut out, count);
    let mut buf = vec![0u8; bb as usize];
    for id in 0..count {
        buf.fill(0xAA);
        let written = enc.encode(id, &mut buf).expect("encode") as usize;
        write_u32(&mut out, id);
        write_u32(&mut out, written as u32);
        out.extend_from_slice(&buf[..written]);
    }
    std::fs::File::create(outpath).unwrap().write_all(&out).unwrap();
}

struct Block {
    id: u32,
    data: Vec<u8>,
}

fn read_blocks(path: &str) -> Vec<Block> {
    let mut f = std::fs::File::open(path).unwrap();
    let mut all = Vec::new();
    f.read_to_end(&mut all).unwrap();
    let mut pos = 0usize;
    let rd32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(all[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let n = rd32(&mut pos);
    let mut blocks = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let id = rd32(&mut pos);
        let len = rd32(&mut pos) as usize;
        let data = all[pos..pos + len].to_vec();
        pos += len;
        blocks.push(Block { id, data });
    }
    blocks
}

fn do_dec(msgbytes: u64, bb: u32, blocks: &str, keep: &str, prof: u64, outpath: &str) {
    let bl = read_blocks(blocks);
    let keepids: Option<Vec<u32>> = if keep == "-" {
        None
    } else {
        let txt = std::fs::read_to_string(keep).unwrap();
        Some(txt.split_whitespace().map(|s| s.parse().unwrap()).collect())
    };
    let mut dec = Decoder::with_profile(msgbytes, bb, profile(prof)).expect("decoder create");
    let mut fed = 0;
    let mut last = WirehairResult::Success;
    for b in &bl {
        if let Some(k) = &keepids {
            if !k.contains(&b.id) {
                continue;
            }
        }
        last = dec.decode(b.id, &b.data);
        fed += 1;
        if matches!(
            last,
            WirehairResult::InvalidInput
                | WirehairResult::Error
                | WirehairResult::Oom
                | WirehairResult::BadDenseSeed
                | WirehairResult::BadPeelSeed
        ) {
            eprintln!("decode id={} -> {:?}", b.id, last);
            break;
        }
    }
    eprintln!("fed={} last={:?}", fed, last);
    let mut out = vec![0u8; msgbytes as usize];
    let rr = dec.recover(&mut out);
    eprintln!("recover={:?}", rr);
    if rr == WirehairResult::Success {
        std::fs::write(outpath, &out).unwrap();
    }
}

fn do_encdec(msgpath: &str, bb: u32, dropcount: u32, seed: u32, prof: u64, outpath: &str) {
    let msg = read_file(msgpath);
    let mut enc = Encoder::with_profile(&msg, bb, profile(prof)).expect("enc create");
    let msglen = msg.len() as u64;
    let n = (msglen + bb as u64 - 1) / bb as u64;
    let total = (n + 8) as u32;
    let mut dropmap = vec![false; total as usize];
    let mut rng = if seed != 0 { seed } else { 12345 };
    for _ in 0..dropcount {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        dropmap[(rng % total) as usize] = true;
    }
    let mut dec = Decoder::with_profile(msglen, bb, profile(prof)).expect("dec create");
    let mut buf = vec![0u8; bb as usize];
    let mut last = WirehairResult::Success;
    for id in 0..total {
        if dropmap[id as usize] {
            continue;
        }
        let written = enc.encode(id, &mut buf).expect("enc") as usize;
        last = dec.decode(id, &buf[..written]);
        if matches!(last, WirehairResult::InvalidInput | WirehairResult::Error) {
            eprintln!("dec id={} -> {:?}", id, last);
            break;
        }
    }
    eprintln!("last={:?}", last);
    let mut out = vec![0u8; msglen as usize];
    let rr = dec.recover(&mut out);
    eprintln!("recover={:?}", rr);
    if rr == WirehairResult::Success {
        std::fs::write(outpath, &out).unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "enc" => do_enc(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), args[5].parse().unwrap(), &args[6]),
        "dec" => do_dec(args[2].parse().unwrap(), args[3].parse().unwrap(), &args[4], &args[5], args[6].parse().unwrap(), &args[7]),
        "encdec" => do_encdec(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), args[5].parse().unwrap(), args[6].parse().unwrap(), &args[7]),
        _ => std::process::exit(2),
    }
}

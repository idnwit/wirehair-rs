//! Rust cross-check harness mirroring v2wh.cpp CLI.
//!
//!   v2wh enc <msgfile> <block_bytes> <count> <out.bin>
//!   v2wh dec <message_bytes> <block_bytes> <blocks.bin> <out.bin>

use std::io::Write;
use wirehair_rs::codec::WirehairResult;
use wirehair_rs::v2::codec::Codec;

fn read_file(path: &str) -> Vec<u8> {
    std::fs::read(path).expect("read file")
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn do_enc(msgpath: &str, bb: u32, count: u32, outpath: &str) {
    let msg = read_file(msgpath);
    let mut codec = Codec::new();
    let r = codec.initialize_precode_encoder(&msg, msg.len() as u64, bb, None, None);
    assert_eq!(r, WirehairResult::Success, "enc init -> {:?}", r);
    let mut out = Vec::new();
    write_u32(&mut out, count);
    let mut buf = vec![0u8; bb as usize];
    for id in 0..count {
        let mut written = 0u32;
        let r = codec.encode(id, &mut buf, bb, &mut written);
        assert_eq!(r, WirehairResult::Success, "encode id={} -> {:?}", id, r);
        write_u32(&mut out, id);
        write_u32(&mut out, written);
        out.extend_from_slice(&buf[..written as usize]);
    }
    std::fs::File::create(outpath).unwrap().write_all(&out).unwrap();
}

struct Block {
    id: u32,
    data: Vec<u8>,
}

fn read_blocks(path: &str) -> Vec<Block> {
    let all = read_file(path);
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

fn do_dec(msgbytes: u64, bb: u32, blocks: &str, outpath: &str) {
    let bl = read_blocks(blocks);
    let mut codec = Codec::new();
    let r = codec.initialize_precode_decoder(msgbytes, bb, None, None);
    assert_eq!(r, WirehairResult::Success, "dec init -> {:?}", r);
    for b in &bl {
        let r = codec.decode(b.id, &b.data);
        assert!(
            r == WirehairResult::Success || r == WirehairResult::NeedMore,
            "decode id={} -> {:?}",
            b.id,
            r
        );
    }
    let mut out = vec![0u8; msgbytes as usize];
    let r = codec.recover(&mut out);
    assert_eq!(r, WirehairResult::Success, "recover -> {:?}", r);
    std::fs::File::create(outpath).unwrap().write_all(&out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "enc" => do_enc(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), &args[5]),
        "dec" => do_dec(
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            &args[4],
            &args[5],
        ),
        _ => std::process::exit(2),
    }
}

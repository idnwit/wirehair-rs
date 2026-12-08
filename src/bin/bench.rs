use std::time::Instant;
use wirehair_rs::codec::WirehairResult;
use wirehair_rs::wirehair::{Decoder, Encoder};

fn rf(p: &str) -> Vec<u8> { std::fs::read(p).unwrap() }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = &a[1];
    let msg = rf(&a[2]);
    let bb: u32 = a[3].parse().unwrap();
    let iters: usize = a[4].parse().unwrap();
    let ml = msg.len() as u64;
    let t0 = Instant::now();
    if mode == "enc" {
        let n = ((ml + bb as u64 - 1) / bb as u64) as u32;
        let total = n + 16;
        for _ in 0..iters {
            let mut enc = Encoder::new(&msg, bb).unwrap();
            let mut buf = vec![0u8; bb as usize];
            for id in 0..total {
                enc.encode(id, &mut buf).unwrap();
            }
        }
    } else {
        let n = ((ml + bb as u64 - 1) / bb as u64) as u32;
        let total = n + 16;
        let mut enc = Encoder::new(&msg, bb).unwrap();
        let mut blocks = vec![0u8; total as usize * bb as usize];
        let mut ws = vec![0u32; total as usize];
        let mut buf = vec![0u8; bb as usize];
        for id in 0..total {
            ws[id as usize] = enc.encode(id, &mut buf).unwrap();
            blocks[id as usize * bb as usize..(id as usize + 1) * bb as usize]
                .copy_from_slice(&buf);
        }
        for _ in 0..iters {
            let mut dec = Decoder::new(ml, bb).unwrap();
            for id in 0..total {
                let s = id as usize * bb as usize;
                let e = s + ws[id as usize] as usize;
                let r = dec.decode(id, &blocks[s..e]);
                assert!(matches!(r, WirehairResult::Success | WirehairResult::NeedMore), "decode id={} -> {:?}", id, r);
            }
            let mut out = vec![0u8; ml as usize];
            assert_eq!(dec.recover(&mut out), WirehairResult::Success);
        }
    }
    println!("{} {:.1} ms/iter", mode, t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
}

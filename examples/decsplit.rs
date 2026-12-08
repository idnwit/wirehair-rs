use wirehair_rs::{Decoder, Encoder};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let msgbytes: u64 = a[1].parse().unwrap();
    let bb: u32 = a[2].parse().unwrap();
    let iters: u32 = a[3].parse().unwrap();
    let fiters: u32 = a[4].parse().unwrap();
    let msg = vec![0xABu8; msgbytes as usize];
    let mut enc = Encoder::new(&msg, bb).unwrap();
    let nc = enc.block_count() as u32 + 16;
    let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(nc as usize);
    let mut buf = vec![0u8; bb as usize];
    for id in 0..nc {
        let w = enc.encode(id, &mut buf).unwrap() as usize;
        blocks.push(buf[..w].to_vec());
    }
    drop(enc);
    // dec init-only
    let t = Instant::now();
    for _ in 0..iters { let _d = Decoder::new(msgbytes, bb).unwrap(); }
    println!("Rust dec-init: {:.3} ms", t.elapsed().as_secs_f64()*1e3/iters as f64);
    // dec total: create + feed + recover
    let t = Instant::now();
    let mut out = vec![0u8; msgbytes as usize];
    for _ in 0..fiters {
        let mut d = Decoder::new(msgbytes, bb).unwrap();
        for (i, b) in blocks.iter().enumerate() {
            d.decode(i as u32, b);
        }
        d.recover(&mut out);
    }
    println!("Rust dec-total: {:.3} ms/iter", t.elapsed().as_secs_f64()*1e3/fiters as f64);
}

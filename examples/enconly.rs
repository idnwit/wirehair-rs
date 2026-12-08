use wirehair_rs::Encoder;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let msgbytes: u64 = a[1].parse().unwrap();
    let bb: u32 = a[2].parse().unwrap();
    let iters: u32 = a[3].parse().unwrap();
    let msg = vec![0xABu8; msgbytes as usize];
    let mut enc = Encoder::new(&msg, bb).unwrap();
    let nc = enc.block_count() as u32 + 16;
    let mut buf = vec![0u8; bb as usize];
    let t = Instant::now();
    let mut tot = 0u64;
    for _ in 0..iters {
        for id in 0..nc { tot += enc.encode(id, &mut buf).unwrap() as u64; }
    }
    println!("Rust encode-only: {:.3} ms/iter tot={}", t.elapsed().as_secs_f64()*1e3/iters as f64, tot);
}

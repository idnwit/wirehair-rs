use std::time::Instant;
use wirehair_rs::v2::profile as vp;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let msgbytes: u64 = a[1].parse().unwrap();
    let bb: u32 = a[2].parse().unwrap();
    let iters: u32 = a[3].parse().unwrap();
    let msg = vec![0xABu8; msgbytes as usize];
    let t0 = Instant::now();
    let mut total = 0u64;
    for _ in 0..iters {
        let (mut c, _p) = vp::encoder_create(&msg, bb).unwrap();
        let n = ((msgbytes + bb as u64 - 1) / bb as u64) as u32;
        let mut buf = vec![0u8; bb as usize];
        for id in 0..n + 16 {
            let w = vp::encode(&mut c, id, &mut buf, bb).unwrap() as usize;
            total += w as u64;
        }
    }
    println!("Rust enc: {:.1} ms total={}", t0.elapsed().as_secs_f64() * 1e3, total);
}

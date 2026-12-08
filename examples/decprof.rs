use wirehair_rs::{Decoder, Encoder};
fn main() {
    let msgbytes = 20_000_000u64; let bb = 1000u32;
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
    let mut out = vec![0u8; msgbytes as usize];
    for _ in 0..30 {
        let mut d = Decoder::new(msgbytes, bb).unwrap();
        for (i, b) in blocks.iter().enumerate() {
            d.decode(i as u32, b);
        }
        d.recover(&mut out);
    }
    std::hint::black_box(&out);
}

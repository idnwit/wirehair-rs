use wirehair_rs::k6::{Decoder, Encoder, K6Status};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let msg = std::fs::read(&a[2]).unwrap();
    let bb: u32 = a[3].parse().unwrap();
    let count: u32 = a[4].parse().unwrap();
    let (enc, _prof) = Encoder::new(&msg, bb).unwrap();
    let mut dec = Decoder::new(&_prof).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&bb.to_le_bytes());
    for id in 0..count {
        let (st, data) = enc.encode(id);
        assert_eq!(st, K6Status::Success, "encode id={}", id);
        let ds = dec.feed(id, &data).status;
        assert!(matches!(ds, K6Status::Success | K6Status::NeedMore), "feed id={} -> {:?}", id, ds);
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&data);
    }
    let (st, rec) = dec.recover();
    eprintln!("recover={:?} written={}", st, rec.len());
    assert_eq!(st, K6Status::Success);
    out.extend_from_slice(&rec);
    std::fs::File::create(&a[5]).unwrap().write_all(&out).unwrap();
}

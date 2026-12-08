use wirehair_rs::small::{k3_lookup, SmallDecoder, SmallEncoder, SmallStatus};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let msg = std::fs::read(&a[2]).unwrap();
    let bb: u32 = a[3].parse().unwrap();
    let count: u32 = a[4].parse().unwrap();
    let src: &'static [u8] = Box::leak(msg.clone().into_boxed_slice());
    let lookup = k3_lookup();
    let (enc, prof) = SmallEncoder::<3>::new(src, bb, lookup).unwrap();
    let mut dec = SmallDecoder::<3>::from_profile(lookup, &prof).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&bb.to_le_bytes());
    for id in 0..count {
        let mut buf = vec![0u8; bb as usize];
        let r = enc.encode_into(lookup, id, &mut buf);
        assert_eq!(r.status, SmallStatus::Success, "encode id={}", id);
        let w = r.bytes_written as usize;
        let ds = dec.feed(lookup, id, &buf[..w]).status;
        assert!(matches!(ds, SmallStatus::Success | SmallStatus::NeedMore), "feed id={} -> {:?}", id, ds);
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(w as u64).to_le_bytes());
        out.extend_from_slice(&buf[..w]);
    }
    let mut rec = vec![0u8; msg.len()];
    let rr = dec.recover_into(&mut rec);
    eprintln!("recover={:?} written={}", rr.status, rr.bytes_written);
    assert_eq!(rr.status, SmallStatus::Success);
    out.extend_from_slice(&rec);
    std::fs::File::create(&a[5]).unwrap().write_all(&out).unwrap();
}

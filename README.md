# wirehair-rs

A Rust port of [Wirehair](https://github.com/catid/wirehair), the erasure
coding library. The goal is **byte-identical output** to the C library with
better performance.

## Status

| Component | State |
|---|---|
| GF(256) arithmetic (`gf256`) | Done |
| Tools layer (PCG PRNG, row iterators, seeds, shuffles) | Done |
| WH1 core codec (`WirehairCodec.cpp`) | Done — verified byte-identical |
| WH2 codec (`WirehairV2*`) incl. serialized-profile API | Done — verified byte-identical |
| Small codecs (`WirehairSmall*`) K3/K5/K8 core | Done — verified byte-identical |
| K6 codec (`WirehairK6*`) | Done — verified byte-identical |

### WH1 verification

Encoder output was diffed block-by-block against the C reference
(`libwirehair.a`) across ~20 `(message, block_bytes)` combinations —
including N=2, partial final blocks, and 1 MB messages — with **zero
differences**. Decode is fully interoperable in both directions, including
recovery-only decode (no systematic blocks received).

Early benchmarks (N=715, 1400-byte blocks): decode ~23% faster than C,
encode ~37% slower — optimization pass pending.

## Usage

```rust
use wirehair_rs::wirehair::{Encoder, Decoder};

let message = b"hello wirehair";

// Encode
let mut enc = Encoder::new(message, 1400).unwrap();
let mut block = vec![0u8; 1400];
let written = enc.encode(0, &mut block).unwrap();

// Decode (feed any N blocks, systematic or recovery)
let mut dec = Decoder::new(message.len() as u64, 1400).unwrap();
dec.decode(0, &block[..written]).unwrap();

let mut out = vec![0u8; message.len()];
dec.recover(&mut out).unwrap();
assert_eq!(out, message);
```

## Layout

- `src/gf256.rs` — GF(2⁸) tables and ops (poly `0x14D`)
- `src/tools.rs` — PCG PRNG, peel/mix row iterators, seeds, deck shuffles
- `src/tables.rs` — generated constant tables
- `src/codec/` — WH1 codec: `peel`, `compress`, `ge`, `subst`, `api`
- `src/wirehair.rs` — safe `Encoder`/`Decoder` API mirroring `wirehair.h`
- `src/bin/rswh.rs` — CLI cross-check harness (matches the C test tool)

## License

Same as upstream Wirehair (MIT).

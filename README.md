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

### Tests

`cargo test --release` runs:

- `tests/roundtrip.rs` — encode→decode roundtrips for WH1, WH2/V2
  (certified profile + lossy feeds), Small K3/K5/K8, and K6.
- `tests/golden.rs` — compares encoded blocks, serialized profiles, and
  recovered messages **byte-for-byte** against golden fixtures generated
  from the C reference (`catid/wirehair` @ `c9f3d49`).

Fixtures live in `tests/fixtures/` and are produced by
`tests/cross/gen_golden.cpp`. GitHub Actions (`.github/workflows/ci.yml`)
rebuilds the pinned C library, regenerates the fixtures, diffs them against
the committed copies, and runs `cargo test` — so byte-identity with upstream
is enforced on every push.

### WH1 verification

Encoder output was diffed block-by-block against the C reference
(`libwirehair.a`) across ~20 `(message, block_bytes)` combinations —
including N=2, partial final blocks, and 1 MB messages — with **zero
differences**. Decode is fully interoperable in both directions, including
recovery-only decode (no systematic blocks received).

### Performance (vs C reference, same machine)

#### Encoder

One-time initialization (`Encoder::new` / `wirehair_encoder_create` —
GE solve + recovery precompute):

| Message / block size | C | Rust | Result |
|---|---|---|---|
| 1 MB / 1400 B | 0.577 ms | 0.680 ms | ~15% slower |

Steady-state throughput (encoder reused; all blocks encoded per iteration):

| Message / block size | C | Rust | Speedup |
|---|---|---|---|
| 1 MB / 1400 B | 0.027 ms | 0.022 ms | **1.23x** |
| 3.5 MB / 500 B | 0.104 ms | 0.085 ms | **1.22x** |
| 156 KB / 2600 B | 0.010 ms | 0.010 ms | parity |
| 20 MB / 1000 B | 0.992 ms | 0.959 ms | **1.03x** |

#### Decoder

One-time initialization (`Decoder::new` / `wirehair_decoder_create`):

| Message / block size | C | Rust | Result |
|---|---|---|---|
| 1 MB / 1400 B | 0.046 ms | 0.044 ms | faster |
| 3.5 MB / 500 B | 0.174 ms | 0.328 ms | ~1.9x slower |
| 156 KB / 2600 B | 0.046 ms | 0.068 ms | ~1.5x slower |
| 20 MB / 1000 B | 2.421 ms | 0.973 ms | **2.5x faster** |

Decode total (init + feed all blocks + recover):

| Message / block size | C | Rust | Speedup |
|---|---|---|---|
| 1 MB / 1400 B | 0.831 ms | 0.328 ms | **2.5x** |
| 3.5 MB / 500 B | 3.221 ms | 2.507 ms | **1.29x** |
| 156 KB / 2600 B | 0.198 ms | 0.111 ms | **1.78x** |
| 20 MB / 1000 B | 19.893 ms | ~15.7 ms | **1.27x** |

#### Optimizations

fat LTO, `codegen-units=1`, `target-cpu=native`; AVX2 GF(256) multiply
kernels (`vpshufb` nibble tables in `src/gf256_simd.rs`); fused
single-pass `xor4set_mem` in the substitution and recovery encode paths;
and a fast multiply-mix 128-bit packet fingerprint replacing the C
reference's dual SipHash-2-4 (internal duplicate detection only — it
never affects emitted or recovered bytes).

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
- `src/gf256_simd.rs` — AVX2 kernels: GF multiply + fused XOR paths
- `src/tools.rs` — PCG PRNG, peel/mix row iterators, seeds, deck shuffles
- `src/tables.rs` — generated constant tables
- `src/codec/` — WH1 codec: `peel`, `compress`, `ge`, `subst`, `api`
- `src/v2/` — WH2 codec: seeds, policy, plan, peel, precode, solve,
  precode encode/decode, serialized-profile public API (`wirehair_v2_*`)
- `src/small.rs` — Small codec core (K3/K5/K8) + K3 public facade
- `src/k6.rs` — K6 codec + `wirehair_k6_*` profile API
- `src/wirehair.rs` — safe `Encoder`/`Decoder` API mirroring `wirehair.h`
- `src/bin/` — CLI harnesses: `rswh` (WH1), `v2wh`/`v2prof` (WH2),
  `rk6`, `rsmall`, `bench`, `enconly`

## License

Same as upstream Wirehair (MIT).

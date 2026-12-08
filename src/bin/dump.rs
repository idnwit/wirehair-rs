//! Dump codec internal state after encode_feed — mirrors dump.cpp output.
use wirehair_rs::codec::{Codec, MARK_DEFER, MARK_PEEL};

fn phex_u64s(out: &mut String, words: &[u64]) {
    for &w in words {
        for k in 0..8 {
            out.push_str(&format!("{:02x}", (w >> (8 * k)) & 0xff));
        }
    }
}

fn phex_bytes(out: &mut String, bytes: &[u8]) {
    for &b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let msg = std::fs::read(&args[1]).unwrap();
    let bb: u32 = args[2].parse().unwrap();
    let outpath = args.get(3).map(|s| s.as_str()).unwrap_or("dump_r.txt");

    let mut codec = Codec::new();
    let r = codec.initialize_encoder(msg.len() as u64, bb);
    assert_eq!(r, wirehair_rs::codec::WirehairResult::Success, "init {:?}", r);
    let r = codec.encode_feed(&msg, true);
    assert_eq!(r, wirehair_rs::codec::WirehairResult::Success, "feed {:?}", r);

    let mut o = String::new();
    o.push_str(&format!(
        "PARAMS bb={} bc={} bnp={} dense={} pseed={} dseed={} mix={} mnp={} defer={} extra={} row_count={} rec_rows={} ge_pitch={} ge_rows={} ge_cols={} heavy_pitch={} heavy_rows={} heavy_cols={} fhc={} fhp={} pivots={} next_pivot={} mode={}\n",
        codec.block_bytes, codec.block_count, codec.block_next_prime, codec.dense_count,
        codec.p_seed, codec.d_seed, codec.mix_count, codec.mix_next_prime,
        codec.defer_count, codec.extra_count, codec.row_count, codec.recovery_rows,
        codec.ge_pitch, codec.ge_rows, codec.ge_cols, codec.heavy_pitch, codec.heavy_rows,
        codec.heavy_columns, codec.first_heavy_column, codec.first_heavy_pivot,
        codec.pivot_count, codec.next_pivot, codec.mode as u8,
    ));
    for i in 0..codec.block_count as usize {
        let c = &codec.peel_cols[i];
        o.push_str(&format!(
            "PCOL {} next={} w2r={} mark={}\n",
            i, c.next, c.weight2_refs, c.mark
        ));
    }
    for i in 0..codec.block_count as usize {
        let r = &codec.peel_rows[i];
        // Post-solve C union view: Unmarked[] aliases Result{PeelColumn,IsCopied}
        o.push_str(&format!(
            "PROW {} recid={} next={} pc={} pf={} pa={} mf={} ma={} uc={} u0={} u1={} rp={} rc={}\n",
            i, r.recovery_id, r.next_row, r.params.peel_count, r.params.peel_first,
            r.params.peel_add, r.params.mix_first, r.params.mix_add, r.unmarked_count,
            r.result_peel_column, r.result_is_copied as u16,
            r.result_peel_column, r.result_is_copied,
        ));
    }
    for i in 0..codec.ge_cols {
        o.push_str(&format!("COLMAP {} {}\n", i, codec.ge_col_map[i]));
    }
    for i in 0..codec.ge_cols + codec.extra_count as usize {
        o.push_str(&format!("ROWMAP {} {}\n", i, codec.ge_row_map[i]));
    }
    for i in 0..codec.pivot_count {
        o.push_str(&format!("PIVOT {} {}\n", i, codec.pivots[i]));
    }
    let pitch = codec.ge_pitch;
    for r in 0..codec.block_count as usize {
        o.push_str(&format!("COMP {} ", r));
        phex_u64s(&mut o, &codec.compress_matrix[r * pitch..(r + 1) * pitch]);
        o.push('\n');
    }
    for r in 0..codec.ge_rows {
        o.push_str(&format!("GE {} ", r));
        phex_u64s(&mut o, &codec.ge_matrix[r * pitch..(r + 1) * pitch]);
        o.push('\n');
    }
    let hp = codec.heavy_pitch;
    for r in 0..codec.heavy_rows {
        o.push_str(&format!("HEAVY {} ", r));
        phex_bytes(&mut o, &codec.heavy_matrix[r * hp..(r + 1) * hp]);
        o.push('\n');
    }
    let bb = codec.block_bytes;
    for r in 0..codec.recovery_rows as usize {
        o.push_str(&format!("REC {} ", r));
        phex_bytes(&mut o, &codec.recovery_blocks[r * bb..(r + 1) * bb]);
        o.push('\n');
    }
    std::fs::write(outpath, o).unwrap();
    let _ = (MARK_PEEL, MARK_DEFER);
}

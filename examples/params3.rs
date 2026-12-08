use wirehair_rs::tools::*;
fn main() {
    let n: u16 = std::env::args().nth(1).unwrap().parse().unwrap();
    let dense = get_dense_count(n as u32);
    let mix = dense + 6;
    let pseed = get_peel_seed(n as u32) as u32;
    for id in 0u32..(n as u32 + 40) {
        let mut p = PeelRowParameters::default();
        p.initialize(id, pseed, n, mix as u16);
        let mut it = PeelRowIterator::new(&p, n, next_prime16(n));
        print!("id={} pc={} pf={} pa={} mf={} ma={} peel=[", id, p.peel_count, p.peel_first, p.peel_add, p.mix_first, p.mix_add);
        loop { print!("{} ", it.get_column()); if !it.iterate() { break; } }
        let mi = RowMixIterator::new(&p, mix as u16, next_prime16(mix as u16));
        println!("] mix=[{} {} {}]", mi.columns[0], mi.columns[1], mi.columns[2]);
    }
}

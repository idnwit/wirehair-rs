use wirehair_rs::tools::*;
fn main() {
    let n: u16 = std::env::args().nth(1).unwrap().parse().unwrap();
    let dense = get_dense_count(n as u32);
    let mix = dense + 6;
    let pseed = get_peel_seed(n as u32);
    println!("N={} dense={} mix={} pseed={} dseed={}", n, dense, mix, pseed, get_dense_seed(n as u32, dense));
    for id in 0u32..12 {
        let mut p = PeelRowParameters::default();
        p.initialize(id, pseed as u32, n, mix);
        let mut it = PeelRowIterator::new(&p, n, next_prime16(n));
        print!("id={} peel=[", id);
        loop { print!("{} ", it.get_column()); if !it.iterate() { break; } }
        let mi = RowMixIterator::new(&p, mix, next_prime16(mix));
        println!("] mix=[{} {} {}]", mi.columns[0], mi.columns[1], mi.columns[2]);
    }
}

//! Compare the overhead of `for_each` with Rayon's.
//!
//! Run with `cargo run --release --example compare_rayon -- [rayon|rten]`.
//! Each pool is measured in a separate process, so that idle threads of one
//! pool don't compete with the other.

use std::hint::black_box;
use std::time::Instant;

use rten_parallel::prelude::*;

fn work(index: usize, work: usize) -> u64 {
    let mut acc = index as u64;
    for k in 0..work {
        acc = black_box(acc.wrapping_mul(31).wrapping_add(k as u64));
    }
    acc
}

mod rayon_impl {
    use rayon::prelude::*;

    pub fn run(data: &mut [u64], work: usize) {
        data.par_iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = super::work(i, work));
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or("rten".to_string());
    let use_rayon = match mode.as_str() {
        "rayon" => true,
        "rten" => false,
        _ => panic!("mode must be \"rayon\" or \"rten\""),
    };

    // (number of items, work per item)
    let configs = [
        (8, 10),
        (64, 10),
        (64, 1000),
        (1024, 100),
        (1024, 1000),
        (16384, 100),
    ];
    let iters = 500;

    for (len, work_per_item) in configs {
        let mut data = vec![0u64; len];
        let mut min_us = f64::MAX;
        let mut total_us = 0.;
        for _ in 0..iters {
            let start = Instant::now();
            if use_rayon {
                rayon_impl::run(&mut data, work_per_item);
            } else {
                data.par_iter_mut()
                    .enumerate()
                    .for_each(|(i, x)| *x = work(i, work_per_item));
            }
            let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
            min_us = min_us.min(elapsed_us);
            total_us += elapsed_us;
        }
        println!(
            "{mode} len {len:5} work {work_per_item:4}: mean {:8.1}us min {:8.1}us",
            total_us / iters as f64,
            min_us
        );
    }
}

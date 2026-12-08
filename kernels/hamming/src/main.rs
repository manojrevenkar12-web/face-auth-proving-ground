//! hamming-search: for every query code, the nearest gallery code by Hamming distance.
//!
//! Input (little-endian): u32 n_gallery, u32 n_query, u32 words, then n_gallery*words u64, then n_query*words u64.
//! Output (little-endian): for each query, u32 best distance and u32 best gallery index (ties: lowest index).
//! Usage: hamming-search <input> <output> [threads]
//!
//! This is the loop a uniqueness check runs against a growing identity set; in production it runs inside
//! secret-shared computation, but the arithmetic per comparison is the same popcount over XOR.

use std::env;
use std::fs;
use std::thread;

fn read_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn search(gallery: &[u64], queries: &[u64], words: usize) -> Vec<(u32, u32)> {
    queries
        .chunks_exact(words)
        .map(|q| {
            let mut best = (u32::MAX, 0u32);
            for (i, g) in gallery.chunks_exact(words).enumerate() {
                let mut d = 0u32;
                for w in 0..words {
                    d += (q[w] ^ g[w]).count_ones();
                }
                if d < best.0 {
                    best = (d, i as u32);
                }
            }
            best
        })
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: hamming-search <input> <output> [threads]");
        std::process::exit(2);
    }
    let threads: usize = args.get(3).and_then(|t| t.parse().ok()).unwrap_or(1).max(1);
    let b = fs::read(&args[1]).expect("read input");
    let (ng, nq, words) = (read_u32(&b, 0) as usize, read_u32(&b, 4) as usize, read_u32(&b, 8) as usize);
    let need = 12 + (ng + nq) * words * 8;
    if b.len() != need {
        eprintln!("input is {} bytes, expected {}", b.len(), need);
        std::process::exit(2);
    }
    let codes: Vec<u64> = b[12..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let (gallery, queries) = codes.split_at(ng * words);
    let per = nq.div_ceil(threads).max(1);
    let results: Vec<(u32, u32)> = thread::scope(|s| {
        let handles: Vec<_> = queries
            .chunks(per * words)
            .map(|chunk| s.spawn(move || search(gallery, chunk, words)))
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(nq * 8);
    for (d, i) in results {
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&i.to_le_bytes());
    }
    fs::write(&args[2], out).expect("write output");
}

#[cfg(test)]
mod tests {
    use super::search;

    #[test]
    fn finds_the_nearest_code_and_breaks_ties_low() {
        let gallery = vec![0b1111u64, 0b0000, 0b0001, 0b0000];
        let queries = vec![0b0011u64];
        assert_eq!(search(&gallery, &queries, 1), vec![(1, 2)]);
        assert_eq!(search(&gallery, &[0u64], 1), vec![(0, 1)]);
    }
}

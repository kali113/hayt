//! A quick hasher for tables of our own on the paths of each draw and heap slot, in place of the standard one.
//!
//! Every word written counts, so it takes pairs and whole keys, and each step folds the high half of a 128-bit
//! product into the low one, so the low bits are spread too: addresses (their low bits are all 0) and ids that
//! share their low bits with the whole shard they are in do not crowd a few places.
//! `descriptor::metal`'s `KeyHasher` has neither, and is for single words already spread.
//! The keys are addresses, ids and descriptions the layer itself works with, never text from outside, so the
//! standard hasher's guard against chosen keys is not needed. Plain std, so its tests run everywhere.

use std::hash::{BuildHasherDefault, Hasher};

pub(crate) struct MixHasher(u64);

pub(crate) type MixMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<MixHasher>>;
pub(crate) type MixSet<K> = std::collections::HashSet<K, BuildHasherDefault<MixHasher>>;

impl Default for MixHasher {
    #[inline]
    fn default() -> Self {
        // Not 0, so a first word of 0 moves it.
        Self(0x243f_6a88_85a3_08d3)
    }
}

impl Hasher for MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        let wide = u128::from(self.0 ^ n) * 0x9e37_79b9_7f4a_7c15;
        // (The sum keeps what came before when a word equals the state and the product is 0.)
        self.0 = (wide as u64 ^ (wide >> 64) as u64).wrapping_add(self.0.rotate_left(23));
    }
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(n.into());
    }
    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.write_u64(n.into());
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n.into());
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, Hash};

    fn hash<K: Hash>(key: K) -> u64 {
        BuildHasherDefault::<MixHasher>::default().hash_one(key)
    }

    /// The most keys in one of 1,024 places by the low bits (where a table looks first), for 4,096 keys: 4 each if
    /// spread evenly; and how many of the 128 top-bit tags are in use.
    fn crowding<K: Hash>(keys: impl Iterator<Item = K>) -> (usize, usize) {
        let (mut places, mut tags) = ([0usize; 1024], [false; 128]);
        let mut n = 0;
        for key in keys {
            let h = hash(key);
            places[h as usize & 1023] += 1;
            tags[(h >> 57) as usize] = true;
            n += 1;
        }
        assert_eq!(n, 4096);
        (places.into_iter().max().unwrap_or(0), tags.into_iter().filter(|&t| t).count())
    }

    #[test]
    fn keys_as_the_tables_have_them_are_spread() {
        let good = |(most, tags): (usize, usize), what: &str| {
            assert!(most <= 20, "{what}: {most} keys in one place");
            assert!(tags >= 120, "{what}: {tags} tags");
        };
        good(crowding((0..4096u64).map(|i| i * 64 + 5)), "ids of one shard of 64");
        good(crowding((0..4096usize).map(|i| 0x1_2000_0000 + i * 0x1_0000)), "addresses of 64 KiB steps");
        good(crowding((0..4096usize).map(|i| 0x7f00_0000_0000 + i * 1024)), "addresses of our own objects");
        good(crowding((0..4096u32).map(|i| (0x7f00_1234_5600usize + (i as usize & 3) * 4096, i >> 2))), "heap and chunk");
        // Views of one texture: format, type, first level, levels, first slice, slices, swizzle.
        let view = |i: u32| (70u64 + u64::from(i & 1), 3u64, (i >> 1) & 15, 1u32, i >> 5, 1u32, 0u64);
        good(crowding((0..4096).map(view)), "views");
    }

    #[test]
    fn every_word_and_its_place_count() {
        assert_ne!(hash((1u64, 7u32)), hash((2u64, 7u32)), "the first of a pair");
        assert_ne!(hash((1u64, 2u64)), hash((2u64, 1u64)), "the order");
        assert_ne!(hash(0u64), hash((0u64, 0u64)));
        // A word equal to the state does not wipe what came before.
        let after = |first: u64| {
            let mut h = MixHasher::default();
            h.write_u64(first);
            h.write_u64(h.0);
            h.finish()
        };
        assert_ne!(after(1), after(2));
    }

    #[test]
    fn the_tables_textures_are_found_by_their_whole_key() {
        // SAFETY: `ResourceDesc` is a `#[repr(C)]` struct of plain integer fields.
        let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
        desc.dimension = 3;
        desc.height = 64;
        desc.depth_or_array_size = 1;
        desc.mip_levels = 1;
        desc.format = 28;
        desc.sample_count = 1;
        desc.layout = 1;
        let mut map = MixMap::default();
        let key = |address: u64, width: u64, class: u64, desc: &mut crate::resource::ResourceDesc| {
            desc.width = width;
            (crate::resource::memory_key(address, desc).expect("a texture"), class)
        };
        for i in 0..1024u64 {
            for width in [64, 128] {
                for class in [0, 9] {
                    assert!(map.insert(key(0x1_0000_0000 + i * 0x1_0000, width, class, &mut desc), (i, width, class)).is_none());
                }
            }
        }
        for i in 0..1024u64 {
            for width in [64, 128] {
                for class in [0, 9] {
                    assert_eq!(map.get(&key(0x1_0000_0000 + i * 0x1_0000, width, class, &mut desc)), Some(&(i, width, class)));
                }
            }
        }
        assert!(!map.contains_key(&key(0x1_0000_0000, 256, 0, &mut desc)));
    }

    /// Nanoseconds a look-up, beside the standard hasher: `cargo test --release -p hayt-gpu --lib mix_hash -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, for reading"]
    fn look_ups_timed() {
        fn time<K: Hash + Eq + Copy, S: BuildHasher + Default>(keys: &[K]) -> f64 {
            let mut map = std::collections::HashMap::<K, u64, S>::default();
            map.extend(keys.iter().map(|&k| (k, 1)));
            let begun = std::time::Instant::now();
            let mut sum = 0;
            for _ in 0..2000 {
                sum += keys.iter().map(|k| map[std::hint::black_box(k)]).sum::<u64>();
            }
            assert_eq!(sum, 2000 * keys.len() as u64);
            begun.elapsed().as_nanos() as f64 / sum as f64
        }
        fn both<K: Hash + Eq + Copy>(what: &str, keys: &[K]) {
            type Std = std::collections::hash_map::RandomState;
            println!("{what}: {:.1} ns, was {:.1} ns", time::<K, BuildHasherDefault<MixHasher>>(keys), time::<K, Std>(keys));
        }
        both("id", &(0..2048u64).map(|i| i * 64 + 5).collect::<Vec<_>>());
        both("view", &(0..64u32).map(|i| (70u64, 3u64, i & 15, 1u32, i >> 4, 1u32, 0u64)).collect::<Vec<_>>());
        // SAFETY: `ResourceDesc` is a `#[repr(C)]` struct of plain integer fields.
        let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
        (desc.dimension, desc.width, desc.height, desc.depth_or_array_size) = (3, 64, 64, 1);
        (desc.mip_levels, desc.format, desc.sample_count, desc.layout) = (1, 28, 1, 1);
        let keys: Vec<_> = (0..2048u64).filter_map(|i| Some((crate::resource::memory_key(i << 16, &desc)?, 0u64))).collect();
        both("texture", &keys);
    }
}

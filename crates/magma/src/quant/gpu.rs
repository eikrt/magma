//! Weight layouts used on the GPU.
//!
//! Weights stay quantized in video memory, but blocks are repacked so that shaders can read
//! them as arrays of 32-bit words: block sizes become multiples of four bytes and the
//! half-float block scales are widened to f32 (which also removes any need for 16-bit or
//! 8-bit shader types).

use half::f16;

use crate::gguf::GgmlType;

/// How a tensor type is stored on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLayout {
    /// Name of the matmul kernel that reads this layout.
    pub kernel: &'static str,
    /// Elements per block; a weight row must be a whole number of blocks.
    pub block_elems: usize,
    /// 32-bit words per block on the GPU.
    pub block_words: usize,
    /// Bytes per block in the GGUF file.
    pub src_block_bytes: usize,
}

impl GpuLayout {
    pub fn of(ty: GgmlType) -> Option<Self> {
        let (kernel, block_elems, block_words, src_block_bytes) = match ty {
            GgmlType::F32 => ("matmul_f32", 32, 32, 128),
            GgmlType::F16 => ("matmul_f16", 32, 16, 64),
            GgmlType::BF16 => ("matmul_bf16", 32, 16, 64),
            GgmlType::Q4_0 => ("matmul_q4_0", 32, 5, 18),
            GgmlType::Q5_0 => ("matmul_q5_0", 32, 6, 22),
            GgmlType::Q8_0 => ("matmul_q8_0", 32, 9, 34),
            GgmlType::Q3K => ("matmul_q3k", 256, 29, 110),
            GgmlType::Q4K => ("matmul_q4k", 256, 37, 144),
            GgmlType::Q5K => ("matmul_q5k", 256, 45, 176),
            GgmlType::Q6K => ("matmul_q6k", 256, 53, 210),
            GgmlType::IQ2XXS => ("matmul_iq2_xxs", 256, 17, 66),
            GgmlType::IQ2XS => ("matmul_iq2_xs", 256, 19, 74),
            GgmlType::IQ2S => ("matmul_iq2_s", 256, 21, 82),
            GgmlType::IQ3XXS => ("matmul_iq3_xxs", 256, 25, 98),
            GgmlType::IQ4NL => ("matmul_iq4_nl", 32, 5, 18),
            GgmlType::IQ4XS => ("matmul_iq4_xs", 256, 35, 136),
            _ => return None,
        };
        Some(Self {
            kernel,
            block_elems,
            block_words,
            src_block_bytes,
        })
    }

    pub fn block_bytes(&self) -> usize {
        self.block_words * 4
    }

    /// GPU byte size of `n_elements` elements (which must be a whole number of blocks).
    pub fn gpu_bytes(&self, n_elements: usize) -> usize {
        debug_assert_eq!(n_elements % self.block_elems, 0);
        n_elements / self.block_elems * self.block_bytes()
    }
}

fn widen(h: &[u8]) -> [u8; 4] {
    f16::from_le_bytes([h[0], h[1]]).to_f32().to_le_bytes()
}

/// Repack whole blocks from file layout (`src`) to GPU layout (`dst`).
///
/// Panics if the slices are not the same whole number of blocks of `ty`, or if `ty` has no
/// GPU layout; callers size both from [`GpuLayout`].
pub fn repack(ty: GgmlType, src: &[u8], dst: &mut [u8]) {
    let layout = GpuLayout::of(ty).expect("type has a GPU layout");
    let (sb, db) = (layout.src_block_bytes, layout.block_bytes());
    assert_eq!(src.len() % sb, 0, "source is not whole blocks");
    assert_eq!(src.len() / sb, dst.len() / db, "block count mismatch");
    assert_eq!(dst.len() % db, 0, "destination is not whole blocks");

    match ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => dst.copy_from_slice(src),
        // file: d(2) payload
        // gpu:  d(4) payload
        GgmlType::Q4_0
        | GgmlType::Q5_0
        | GgmlType::Q8_0
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ3XXS
        | GgmlType::IQ4NL => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[0..2]));
                d[4..].copy_from_slice(&s[2..]);
            }
        }
        // file: hmask(32) qs(64) scales(12, packed 6-bit) d(2)
        // gpu:  d(4) scales(16, signed bytes) codes(96)
        // The codes are the 256 elements in order, three bits each, as one little-endian
        // bit stream: two low bits from qs and the hmask bit on top, so that an element's
        // value is its code minus four. Each group of 32 elements fills three words.
        GgmlType::Q3K => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[108..110]));
                d[4..20].copy_from_slice(bytemuck::cast_slice(&super::q3_k_scales(&s[96..108])));
                let word = |at: usize| u32::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3]]);
                for g in 0..8 {
                    let mut group = 0u128;
                    for k in 0..8 {
                        // Four elements at a time: a code per byte, then squeezed together.
                        let low = (word(32 + 32 * (g / 4) + 4 * k) >> (2 * (g % 4))) & 0x0303_0303;
                        let high = (word(4 * k) >> g) & 0x0101_0101;
                        let t = low | (high << 2);
                        let quad = (t & 0x7) | ((t >> 5) & 0x38) | ((t >> 10) & 0x1C0) | ((t >> 15) & 0xE00);
                        group |= (quad as u128) << (12 * k);
                    }
                    d[20 + 12 * g..][..12].copy_from_slice(&group.to_le_bytes()[..12]);
                }
            }
        }
        // file: d(2) dmin(2) scales(12) qs(128)
        // gpu:  d(4) dmin(4) scales(12) qs(128)
        GgmlType::Q4K => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[0..2]));
                d[4..8].copy_from_slice(&widen(&s[2..4]));
                d[8..148].copy_from_slice(&s[4..144]);
            }
        }
        // file: d(2) dmin(2) scales(12) qh(32) qs(128)
        // gpu:  d(4) dmin(4) scales(12) qh(32) qs(128)
        GgmlType::Q5K => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[0..2]));
                d[4..8].copy_from_slice(&widen(&s[2..4]));
                d[8..180].copy_from_slice(&s[4..176]);
            }
        }
        // file: ql(128) qh(64) scales(16) d(2)
        // gpu:  d(4) scales(16) qh(64) ql(128)
        GgmlType::Q6K => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[208..210]));
                d[4..20].copy_from_slice(&s[192..208]);
                d[20..84].copy_from_slice(&s[128..192]);
                d[84..212].copy_from_slice(&s[0..128]);
            }
        }
        // file: d(2) high scale bits(2) low scale bits(4) qs(128)
        // gpu:  d(4) scales(8, signed bytes) qs(128)
        GgmlType::IQ4XS => {
            for (s, d) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(db)) {
                d[0..4].copy_from_slice(&widen(&s[0..2]));
                d[4..12].copy_from_slice(bytemuck::cast_slice(&super::iq4_xs_scales(&s[2..8])));
                d[12..140].copy_from_slice(&s[8..136]);
            }
        }
        _ => unreachable!("GpuLayout::of returned a layout"),
    }
}

/// The code book that the weights of this type refer to, if it is a large one.
pub fn grid(ty: GgmlType) -> Option<&'static [u16]> {
    use super::grids::*;
    match ty {
        GgmlType::IQ2XXS => Some(&IQ2_GRID_256),
        GgmlType::IQ2XS => Some(&IQ2_GRID_512),
        GgmlType::IQ2S => Some(&IQ2_GRID_1024),
        GgmlType::IQ3XXS => Some(&IQ3_GRID_256),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_word_aligned_and_consistent() {
        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q8_0,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::BF16,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
        ] {
            let l = GpuLayout::of(ty).unwrap();
            assert_eq!(
                ty.byte_size(l.block_elems as u64),
                Some(l.src_block_bytes as u64),
                "{ty}"
            );
            assert!(l.block_bytes() >= l.src_block_bytes);
        }
        assert!(GpuLayout::of(GgmlType::Q2K).is_none());
    }

    #[test]
    fn small_blocks_and_q3k_repack() {
        let mut src: Vec<u8> = (0..34u32).map(|i| i as u8).collect();
        src[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        let mut dst = vec![0u8; 36];
        repack(GgmlType::Q8_0, &src, &mut dst);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 2.0);
        assert_eq!(&dst[4..], &src[2..]);

        let mut src: Vec<u8> = (0..110u32).map(|i| i as u8).collect();
        src[96..108].fill(0);
        src[96] = 0x07;
        src[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let mut dst = vec![0u8; 116];
        repack(GgmlType::Q3K, &src, &mut dst);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 0.5);
        assert_eq!((dst[4] as i8, dst[5] as i8), (7 - 32, -32));
        // Every element's code is its two qs bits with its hmask bit on top.
        for e in 0..256 {
            let (g, l) = (e / 32, e % 32);
            let low = (src[32 + 32 * (g / 4) + l] >> (2 * (g % 4))) & 3;
            let high = (src[l] >> g) & 1;
            let bit = 3 * e;
            let code = (u16::from_le_bytes([dst[20 + bit / 8], *dst.get(21 + bit / 8).unwrap_or(&0)]) >> (bit % 8)) & 7;
            assert_eq!(code as u8, low | (high << 2), "element {e}");
        }
    }

    #[test]
    fn q6k_fields_move_to_their_slots() {
        let mut src = vec![0u8; 420];
        // second block
        src[210] = 0xAB; // ql[0]
        src[210 + 128] = 0xCD; // qh[0]
        src[210 + 192] = 0xEF; // scales[0]
        src[210 + 208..420].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        let mut dst = vec![0u8; 424];
        repack(GgmlType::Q6K, &src, &mut dst);
        let b = &dst[212..];
        assert_eq!(f32::from_le_bytes(b[0..4].try_into().unwrap()), 0.25);
        assert_eq!((b[4], b[20], b[84]), (0xEF, 0xCD, 0xAB));
        assert!(dst[..212].iter().all(|&x| x == 0));
    }

    #[test]
    fn q4k_and_q5k_keep_payload_after_widened_scales() {
        let mut src: Vec<u8> = (0..144u32).map(|i| i as u8).collect();
        src[0..2].copy_from_slice(&f16::from_f32(-1.5).to_le_bytes());
        let mut dst = vec![0u8; 148];
        repack(GgmlType::Q4K, &src, &mut dst);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), -1.5);
        assert_eq!(&dst[8..], &src[4..]);

        let src: Vec<u8> = (0..176u32).map(|i| i as u8).collect();
        let mut dst = vec![0u8; 180];
        repack(GgmlType::Q5K, &src, &mut dst);
        assert_eq!(&dst[8..], &src[4..]);
    }
}

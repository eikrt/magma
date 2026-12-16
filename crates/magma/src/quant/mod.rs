//! CPU dequantization of GGML tensor data. This is the reference the GPU kernels are tested
//! against; block layouts follow `ggml-quants.c`.

pub mod gpu;
pub(crate) mod grids;

use half::f16;

use crate::error::{Error, Result};
use crate::gguf::GgmlType;
use grids::IQ4_VALUES;

/// Elements per K-quant super-block.
pub const QK_K: usize = 256;

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

/// 6-bit scale and min for sub-block `j` (0..8) from the 12 packed bytes of Q4_K/Q5_K.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn q4_k(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(144).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        let min = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for (g, (q, y)) in qs.chunks_exact(32).zip(y.chunks_exact_mut(64)).enumerate() {
            let (sc1, m1) = scale_min_k4(2 * g, scales);
            let (sc2, m2) = scale_min_k4(2 * g + 1, scales);
            let (d1, m1) = (d * sc1 as f32, min * m1 as f32);
            let (d2, m2) = (d * sc2 as f32, min * m2 as f32);
            let (lo, hi) = y.split_at_mut(32);
            for l in 0..32 {
                lo[l] = d1 * (q[l] & 0xF) as f32 - m1;
                hi[l] = d2 * (q[l] >> 4) as f32 - m2;
            }
        }
    }
}

fn q5_k(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(176).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        let min = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        for (g, (q, y)) in qs.chunks_exact(32).zip(y.chunks_exact_mut(64)).enumerate() {
            let (sc1, m1) = scale_min_k4(2 * g, scales);
            let (sc2, m2) = scale_min_k4(2 * g + 1, scales);
            let (d1, m1) = (d * sc1 as f32, min * m1 as f32);
            let (d2, m2) = (d * sc2 as f32, min * m2 as f32);
            let (lo, hi) = y.split_at_mut(32);
            for l in 0..32 {
                let h1 = ((qh[l] >> (2 * g)) & 1) << 4;
                let h2 = ((qh[l] >> (2 * g + 1)) & 1) << 4;
                lo[l] = d1 * ((q[l] & 0xF) + h1) as f32 - m1;
                hi[l] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
            }
        }
    }
}

fn q6_k(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(210).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 208);
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let y = &mut y[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

fn q8_0(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
        let d = f16_at(blk, 0);
        for (y, &q) in y.iter_mut().zip(&blk[2..]) {
            *y = d * (q as i8) as f32;
        }
    }
}

fn q4_0(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
        let d = f16_at(blk, 0);
        for (j, &q) in blk[2..].iter().enumerate() {
            y[j] = d * ((q & 0xF) as i32 - 8) as f32;
            y[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
}

fn q5_0(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
        let d = f16_at(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        for (j, &q) in blk[6..].iter().enumerate() {
            let lo = (q & 0xF) as i32 | (((qh >> j) & 1) << 4) as i32;
            let hi = (q >> 4) as i32 | (((qh >> (j + 16)) & 1) << 4) as i32;
            y[j] = d * (lo - 16) as f32;
            y[j + 16] = d * (hi - 16) as f32;
        }
    }
}

/// The sixteen sub-block scales of a Q3_K block (already offset by -32), from its twelve
/// packed scale bytes: four low bits each in the first eight bytes, two high bits each in
/// the last four.
pub(crate) fn q3_k_scales(packed: &[u8]) -> [i8; 16] {
    const LOW: u32 = 0x0f0f_0f0f;
    const HIGH: u32 = 0x0303_0303;
    let word = |i: usize| u32::from_le_bytes([packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]]);
    let (a, b, t) = (word(0), word(1), word(2));
    let words = [
        (a & LOW) | ((t & HIGH) << 4),
        (b & LOW) | (((t >> 2) & HIGH) << 4),
        ((a >> 4) & LOW) | (((t >> 4) & HIGH) << 4),
        ((b >> 4) & LOW) | (((t >> 6) & HIGH) << 4),
    ];
    let mut scales = [0i8; 16];
    for (i, s) in scales.iter_mut().enumerate() {
        *s = ((words[i / 4] >> (8 * (i % 4))) & 0xFF) as i8 - 32;
    }
    scales
}

fn q3_k(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
        let (hmask, qs) = (&blk[0..32], &blk[32..96]);
        let scales = q3_k_scales(&blk[96..108]);
        let d = f16_at(blk, 108);
        // Sub-block `is` holds 16 elements; the element at position `l` of group `g` (of 32)
        // has its two low bits in byte `l` of the group's half at bit `2 * (g % 4)`, and
        // the complement of its sign-like third bit at bit `g` of hmask byte `l`.
        for g in 0..8 {
            let q = &qs[32 * (g / 4)..][..32];
            for l in 0..32 {
                let dl = d * scales[2 * g + l / 16] as f32;
                let low = ((q[l] >> (2 * (g % 4))) & 3) as i32;
                let high = if hmask[l] & (1 << g) != 0 { 0 } else { 4 };
                y[32 * g + l] = dl * (low - high) as f32;
            }
        }
    }
}

/// 16 packed bytes to 32 values: low nibbles first, then high nibbles.
#[inline]
fn iq4_half_block(qs: &[u8], scale: f32, y: &mut [f32]) {
    let (lo, hi) = y.split_at_mut(16);
    for j in 0..16 {
        lo[j] = scale * IQ4_VALUES[(qs[j] & 0xF) as usize] as f32;
        hi[j] = scale * IQ4_VALUES[(qs[j] >> 4) as usize] as f32;
    }
}

fn iq4_nl(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
        iq4_half_block(&blk[2..18], f16_at(blk, 0), y);
    }
}

/// The eight sub-block scales of an IQ4_XS block (already offset by -32): two high bits each
/// in the first two bytes, four low bits each in the other four.
pub(crate) fn iq4_xs_scales(packed: &[u8]) -> [i8; 8] {
    let high = u16::from_le_bytes([packed[0], packed[1]]);
    std::array::from_fn(|i| {
        let low = (packed[2 + i / 2] >> (4 * (i % 2))) & 0xF;
        (low | (((high >> (2 * i)) & 3) << 4) as u8) as i8 - 32
    })
}

fn iq4_xs(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(136).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        let scales = iq4_xs_scales(&blk[2..8]);
        for ((qs, y), &s) in blk[8..136].chunks_exact(16).zip(y.chunks_exact_mut(32)).zip(&scales) {
            iq4_half_block(qs, d * s as f32, y);
        }
    }
}

/// The eight signs (one bit each, set for negative) that IQ2_XXS, IQ2_XS and IQ3_XXS store
/// in seven bits: the number of negative ones is even.
#[inline]
fn even_signs(bits: u32) -> u8 {
    let bits = bits & 127;
    (bits | ((bits.count_ones() & 1) << 7)) as u8
}

/// Eight values from an entry of an IQ2 grid.
#[inline]
fn iq2_eight(entry: u16, signs: u8, scale: f32, y: &mut [f32]) {
    for (j, y) in y.iter_mut().enumerate() {
        let v = scale * grids::IQ2_VALUES[(entry >> (2 * j)) as usize & 3] as f32;
        *y = if signs & (1 << j) != 0 { -v } else { v };
    }
}

// The IQ2 and IQ3 types decode 32 elements at a time, as four entries of eight.

fn iq2_xxs(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(66).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        for (q, y) in blk[2..].chunks_exact(8).zip(y.chunks_exact_mut(32)) {
            // Four grid indices, then four times seven signs and a 4-bit scale.
            let rest = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            let scale = d * (0.5 + (rest >> 28) as f32) * 0.25;
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                iq2_eight(grids::IQ2_GRID_256[q[l] as usize], even_signs(rest >> (7 * l)), scale, y);
            }
        }
    }
}

fn iq2_xs(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(74).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        for (g, (q, y)) in blk[2..66].chunks_exact(8).zip(y.chunks_exact_mut(32)).enumerate() {
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                // A 9-bit grid index and seven signs; a 4-bit scale for every 16 elements.
                let code = u16::from_le_bytes([q[2 * l], q[2 * l + 1]]);
                let scale = d * (0.5 + ((blk[66 + g] >> (4 * (l / 2))) & 0xF) as f32) * 0.25;
                iq2_eight(grids::IQ2_GRID_512[code as usize & 511], even_signs(code as u32 >> 9), scale, y);
            }
        }
    }
}

fn iq2_s(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(82).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        for (g, y) in y.chunks_exact_mut(32).enumerate() {
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                // Eight low bits of the grid index, two high ones elsewhere, all eight signs.
                let high = (blk[66 + g] >> (2 * l)) as usize & 3;
                let index = blk[2 + 4 * g + l] as usize | (high << 8);
                let scale = d * (0.5 + ((blk[74 + g] >> (4 * (l / 2))) & 0xF) as f32) * 0.25;
                iq2_eight(grids::IQ2_GRID_1024[index], blk[34 + 4 * g + l], scale, y);
            }
        }
    }
}

fn iq3_xxs(src: &[u8], dst: &mut [f32]) {
    for (blk, y) in src.chunks_exact(98).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        for (g, y) in y.chunks_exact_mut(32).enumerate() {
            let rest = &blk[66 + 4 * g..];
            let rest = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
            let scale = d * (0.5 + (rest >> 28) as f32) * 0.5;
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let signs = even_signs(rest >> (7 * l));
                for (j, y) in y.iter_mut().enumerate() {
                    // Four elements for each grid index.
                    let entry = grids::IQ3_GRID_256[blk[2 + 8 * g + 2 * l + j / 4] as usize];
                    let v = scale * grids::IQ3_VALUES[(entry >> (3 * (j % 4))) as usize & 7] as f32;
                    *y = if signs & (1 << j) != 0 { -v } else { v };
                }
            }
        }
    }
}

/// Whether [`dequantize`] can decode this type.
pub fn is_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ4NL
            | GgmlType::IQ4XS
    )
}

/// Decode `src` (raw tensor bytes of type `ty`) into `dst`.
///
/// `src` may be any whole number of blocks; `dst.len()` must be the matching element count.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    if !is_supported(ty) {
        return Err(Error::Unsupported(format!("tensor type {ty} cannot be dequantized yet")));
    }
    if ty.byte_size(dst.len() as u64) != Some(src.len() as u64) {
        return Err(Error::InvalidInput(format!(
            "dequantize {ty}: {} bytes do not hold {} elements",
            src.len(),
            dst.len()
        )));
    }
    match ty {
        GgmlType::F32 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *y = f32::from_le_bytes(b.try_into().expect("chunk width"));
            }
        }
        GgmlType::F16 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        GgmlType::Q4_0 => q4_0(src, dst),
        GgmlType::Q5_0 => q5_0(src, dst),
        GgmlType::Q8_0 => q8_0(src, dst),
        GgmlType::Q3K => q3_k(src, dst),
        GgmlType::Q4K => q4_k(src, dst),
        GgmlType::Q5K => q5_k(src, dst),
        GgmlType::Q6K => q6_k(src, dst),
        GgmlType::IQ2XXS => iq2_xxs(src, dst),
        GgmlType::IQ2XS => iq2_xs(src, dst),
        GgmlType::IQ2S => iq2_s(src, dst),
        GgmlType::IQ3XXS => iq3_xxs(src, dst),
        GgmlType::IQ4NL => iq4_nl(src, dst),
        GgmlType::IQ4XS => iq4_xs(src, dst),
        _ => unreachable!("is_supported covers every decodable type"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(v: f32) -> [u8; 2] {
        f16::from_f32(v).to_le_bytes()
    }

    #[test]
    fn iq4_blocks_decode() {
        // IQ4_NL: a scale, then 32 codes into the value table, low nibbles first.
        let mut block = f16_bytes(0.5).to_vec();
        block.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        let mut out = [0f32; 32];
        dequantize(GgmlType::IQ4NL, &block, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], 0.5 * IQ4_VALUES[j] as f32, "low nibble {j}");
            assert_eq!(out[16 + j], 0.5 * IQ4_VALUES[15 - j] as f32, "high nibble {j}");
        }

        // IQ4_XS: eight sub-blocks, each with a 6-bit scale (offset by 32) split over
        // `scales_l` (low four bits) and `scales_h` (high two).
        let scales: [u8; 8] = [0, 31, 32, 33, 63, 16, 48, 40];
        let mut block = f16_bytes(2.0).to_vec();
        let high = scales.iter().enumerate().fold(0u16, |h, (ib, &s)| h | (((s >> 4) as u16) << (2 * ib)));
        block.extend(high.to_le_bytes());
        block.extend(scales.chunks(2).map(|pair| (pair[0] & 0xF) | ((pair[1] & 0xF) << 4)));
        for ib in 0..8u8 {
            block.extend((0..16u8).map(|j| ((j + ib) & 0xF) | (j << 4)));
        }
        assert_eq!(block.len(), 136);
        let mut out = [0f32; 256];
        dequantize(GgmlType::IQ4XS, &block, &mut out).unwrap();
        for (ib, &s) in scales.iter().enumerate() {
            let scale = 2.0 * (s as f32 - 32.0);
            for j in 0..16 {
                assert_eq!(out[ib * 32 + j], scale * IQ4_VALUES[(j + ib) & 0xF] as f32, "sub-block {ib} low {j}");
                assert_eq!(out[ib * 32 + 16 + j], scale * IQ4_VALUES[j] as f32, "sub-block {ib} high {j}");
            }
        }
    }

    #[test]
    fn iq2_and_iq3_blocks_decode() {
        // The last group of 32 elements of a block and its second entry of eight, whose
        // signs say that elements 0 and 1 are negative, or 0 and 7 (the eighth evens them).
        let (g, l) = (7, 1);
        let at = 32 * g + 8 * l;
        let decode = |ty: GgmlType, block: &[u8]| {
            let mut out = vec![0f32; 256];
            dequantize(ty, block, &mut out).unwrap();
            out[at..at + 8].to_vec()
        };
        let iq2 = |entry: u16, negative: [usize; 2], scale: f32| -> Vec<f32> {
            let value = |j: usize| scale * [8.0, 25.0, 43.0][(entry >> (2 * j)) as usize & 3];
            (0..8).map(|j| if negative.contains(&j) { -value(j) } else { value(j) }).collect()
        };

        let mut b = vec![0u8; 66];
        b[..2].copy_from_slice(&f16_bytes(2.0));
        b[2 + 8 * g + l] = 200;
        b[2 + 8 * g + 4..][..4].copy_from_slice(&((0b11u32 << (7 * l)) | (5 << 28)).to_le_bytes());
        assert_eq!(decode(GgmlType::IQ2XXS, &b), iq2(grids::IQ2_GRID_256[200], [0, 1], 2.0 * 5.5 / 4.0));

        let mut b = vec![0u8; 74];
        b[..2].copy_from_slice(&f16_bytes(2.0));
        b[2 + 8 * g + 2 * l..][..2].copy_from_slice(&(400u16 | (1 << 9)).to_le_bytes());
        b[66 + g] = 0x93;
        assert_eq!(decode(GgmlType::IQ2XS, &b), iq2(grids::IQ2_GRID_512[400], [0, 7], 2.0 * 3.5 / 4.0));

        let mut b = vec![0u8; 82];
        b[..2].copy_from_slice(&f16_bytes(2.0));
        b[2 + 4 * g + l] = 0x55;
        b[66 + g] = 0b10 << (2 * l);
        b[34 + 4 * g + l] = 0b1000_0001;
        b[74 + g] = 0x93;
        assert_eq!(decode(GgmlType::IQ2S, &b), iq2(grids::IQ2_GRID_1024[0x255], [0, 7], 2.0 * 3.5 / 4.0));

        let mut b = vec![0u8; 98];
        b[..2].copy_from_slice(&f16_bytes(2.0));
        b[2 + 8 * g + 2 * l] = 100;
        b[2 + 8 * g + 2 * l + 1] = 255;
        b[66 + 4 * g..][..4].copy_from_slice(&((0b11u32 << (7 * l)) | (5 << 28)).to_le_bytes());
        let want: Vec<f32> = (0..8)
            .map(|j| {
                let entry = grids::IQ3_GRID_256[[100, 255][j / 4]];
                let v = 2.0 * 5.5 / 2.0 * grids::IQ3_VALUES[(entry >> (3 * (j % 4))) as usize & 7] as f32;
                if j < 2 { -v } else { v }
            })
            .collect();
        assert_eq!(decode(GgmlType::IQ3XXS, &b), want);
    }

    #[test]
    fn scale_min_unpacking() {
        // Sub-blocks 0..4 live in the low 6 bits; 4..8 are split across the high 2 bits of
        // bytes 0..8 and the nibbles of bytes 8..12.
        let mut q = [0u8; 12];
        q[0] = 5 | (0b10 << 6); // scale0 = 5, high bits of scale4
        q[4] = 7 | (0b01 << 6); // min0 = 7, high bits of min4
        q[8] = 0x3 | (0x9 << 4); // low nibbles of scale4 / min4
        assert_eq!(scale_min_k4(0, &q), (5, 7));
        assert_eq!(scale_min_k4(4, &q), (0x3 | (0b10 << 4), 0x9 | (0b01 << 4)));
    }

    #[test]
    fn q4_k_block() {
        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&f16_bytes(0.5));
        blk[2..4].copy_from_slice(&f16_bytes(0.25));
        blk[4] = 2; // scale of sub-block 0
        blk[8] = 3; // min of sub-block 0
        blk[5] = 4; // scale of sub-block 1
        blk[16] = 0x7 | (0xA << 4);
        let mut y = vec![0f32; 256];
        dequantize(GgmlType::Q4K, &blk, &mut y).unwrap();
        // element 0: sub-block 0, low nibble: 0.5*2*7 - 0.25*3
        assert_eq!(y[0], 7.0 - 0.75);
        // element 32: sub-block 1, high nibble of the same byte: 0.5*4*10 - 0
        assert_eq!(y[32], 20.0);
        assert_eq!(y[1], -0.75);
        assert_eq!(y[64], 0.0);
    }

    #[test]
    fn q5_k_high_bit() {
        let mut blk = vec![0u8; 176];
        blk[0..2].copy_from_slice(&f16_bytes(1.0));
        blk[4] = 1; // scale sub-block 0
        blk[5] = 1; // scale sub-block 1
        blk[16] = 0b10; // qh[0]: bit 1 -> +16 for element 32
        blk[48] = 0x2 | (0x3 << 4);
        let mut y = vec![0f32; 256];
        dequantize(GgmlType::Q5K, &blk, &mut y).unwrap();
        assert_eq!(y[0], 2.0);
        assert_eq!(y[32], 19.0);
    }

    #[test]
    fn q6_k_block() {
        let mut blk = vec![0u8; 210];
        blk[208..210].copy_from_slice(&f16_bytes(0.5));
        blk[192] = (-3i8) as u8; // scale for elements 0..16
        blk[192 + 2] = 2; // scale for elements 32..48
        blk[0] = 0x5; // ql[0] low nibble -> q1
        blk[32] = 0x1; // ql[32] low nibble -> q2
        blk[128] = 0b0000_0110; // qh[0]: q1 high = 2, q2 high = 1
        let mut y = vec![0f32; 256];
        dequantize(GgmlType::Q6K, &blk, &mut y).unwrap();
        assert_eq!(y[0], 0.5 * -3.0 * ((5 | (2 << 4)) - 32) as f32);
        assert_eq!(y[32], 0.5 * 2.0 * ((1 | (1 << 4)) - 32) as f32);
        // an all-zero code is -32 times a zero scale
        assert_eq!(y[200], 0.0);
    }

    #[test]
    fn simple_types() {
        let mut y = [0f32; 2];
        dequantize(GgmlType::F16, &[f16_bytes(1.5), f16_bytes(-2.0)].concat(), &mut y).unwrap();
        assert_eq!(y, [1.5, -2.0]);
        dequantize(GgmlType::BF16, &[0x80, 0x3f, 0x00, 0xc0], &mut y).unwrap();
        assert_eq!(y, [1.0, -2.0]);

        let mut blk = vec![0u8; 34];
        blk[0..2].copy_from_slice(&f16_bytes(0.5));
        blk[2] = (-4i8) as u8;
        let mut y = vec![0f32; 32];
        dequantize(GgmlType::Q8_0, &blk, &mut y).unwrap();
        assert_eq!(y[0], -2.0);

        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&f16_bytes(2.0));
        blk[2] = 0x9 | (0x0 << 4);
        dequantize(GgmlType::Q4_0, &blk, &mut y).unwrap();
        assert_eq!((y[0], y[16]), (2.0, -16.0));
    }

    #[test]
    fn q5_0_takes_the_fifth_bit_from_qh() {
        let mut blk = vec![0u8; 22];
        blk[0..2].copy_from_slice(&f16_bytes(0.5));
        blk[2..6].copy_from_slice(&((1u32 << 3) | (1u32 << 17)).to_le_bytes());
        blk[6 + 3] = 0x21; // element 3: low nibble 1, element 19: high nibble 2
        blk[6 + 1] = 0xF0; // element 1: 0, element 17: 15
        let mut y = [0f32; 32];
        dequantize(GgmlType::Q5_0, &blk, &mut y).unwrap();
        assert_eq!(y[3], 0.5 * (1.0 + 16.0 - 16.0));
        assert_eq!(y[19], 0.5 * (2.0 - 16.0));
        assert_eq!(y[1], 0.5 * (0.0 - 16.0));
        assert_eq!(y[17], 0.5 * (15.0 + 16.0 - 16.0));
        assert_eq!(y[0], -8.0);
    }

    #[test]
    fn q3_k_scales_and_bits() {
        // Scale i has low nibble in byte i (i < 8) or the high nibble of byte i - 8, and its
        // two high bits in byte 8 + i % 4 at bit 2 * (i / 4).
        let mut packed = [0u8; 12];
        packed[0] = 0x05; // scale 0 low = 5
        packed[8] = 0b10; // scale 0 high = 2 -> 37 - 32 = 5
        packed[1] = 0x90; // scale 9 low = 9
        packed[9] = 0b11 << 4; // scale 9 high = 3 -> 57 - 32 = 25
        let scales = q3_k_scales(&packed);
        assert_eq!((scales[0], scales[9], scales[1]), (5, 25, -32));

        let mut blk = vec![0u8; 110];
        blk[96..108].copy_from_slice(&packed);
        blk[108..110].copy_from_slice(&f16_bytes(0.25));
        // Element 0 (group 0): low bits 3, hmask bit set -> 3.
        blk[32] = 0b11;
        blk[0] = 0b1;
        // Element 32 * 4 + 16 = 144 (group 4, position 16, sub-block 9): low bits 2 at bit 0
        // of the second half of qs, hmask bit 4 clear -> 2 - 4 = -2.
        blk[32 + 32 + 16] = 0b10;
        let mut y = vec![0f32; 256];
        dequantize(GgmlType::Q3K, &blk, &mut y).unwrap();
        assert_eq!(y[0], 0.25 * 5.0 * 3.0);
        assert_eq!(y[144], 0.25 * 25.0 * -2.0);
        // Element 1: low bits 0, hmask clear -> -4 with scale 0.
        assert_eq!(y[1], 0.25 * 5.0 * -4.0);
    }

    #[test]
    fn rejects_size_mismatch_and_unknown() {
        let mut y = vec![0f32; 256];
        assert!(dequantize(GgmlType::Q4K, &[0u8; 143], &mut y).is_err());
        assert!(dequantize(GgmlType::Q2K, &[0u8; 84], &mut y).is_err());
    }
}

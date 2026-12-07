//! IEEE half precision and bfloat16, in software (exact, every bit pattern).
//! The kernels convert in hardware (`arch::cvt_f32_f16`), which agrees on
//! every value but signalling NaNs, which it quietens.

/// Half (binary16 bits) to float, exactly.
#[inline]
pub fn half_to_float(half: u16) -> f32 {
    let h = half as u32;
    let sign = (h & 0x8000) << 16;
    let mut exponent = (h >> 10) & 0x1F;
    let mut mantissa = h & 0x3FF;
    let bits = if exponent == 0x1F {
        sign | 0x7F80_0000 | (mantissa << 13) // infinity or NaN
    } else if exponent != 0 {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    } else if mantissa != 0 {
        // Subnormal half: shift the mantissa up until its leading bit is implicit.
        exponent = 113;
        while mantissa & 0x400 == 0 {
            mantissa <<= 1;
            exponent -= 1;
        }
        sign | (exponent << 23) | ((mantissa & 0x3FF) << 13)
    } else {
        sign
    };
    f32::from_bits(bits)
}

/// Float to half, rounding to nearest with ties to even.
#[inline]
pub fn float_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mut mantissa = bits & 0x7F_FFFF;

    if (bits >> 23) & 0xFF == 0xFF {
        // infinity or NaN
        return (sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 }) as u16;
    }
    if exponent >= 0x1F {
        return (sign | 0x7C00) as u16; // overflow to infinity
    }
    if exponent <= 0 {
        if exponent < -10 {
            return sign as u16; // underflow to zero
        }
        // Subnormal half: include the implicit bit and shift right, rounding to nearest even.
        mantissa |= 0x80_0000;
        let shift = (14 - exponent) as u32;
        let mut half = mantissa >> shift;
        let remainder = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && half & 1 != 0) {
            half += 1;
        }
        return (sign | half) as u16;
    }
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1FFF;
    if remainder > 0x1000 || (remainder == 0x1000 && half & 1 != 0) {
        half += 1; // may carry into the exponent, correctly
    }
    (sign | half) as u16
}

/// bfloat16 to float: the top half of the float's bits.
#[inline]
pub fn bfloat_to_float(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Widens `count` halves at `src` (any alignment: tensor bytes) to floats.
pub unsafe fn widen_f16(src: *const u8, out: *mut f32, count: usize) {
    for i in 0..count {
        // SAFETY: the caller provides `count` halves and floats.
        unsafe { *out.add(i) = half_to_float(src.cast::<u16>().add(i).read_unaligned()) };
    }
}

/// Widens `count` bfloat16 values at `src` (any alignment) to floats.
pub unsafe fn widen_bf16(src: *const u8, out: *mut f32, count: usize) {
    for i in 0..count {
        // SAFETY: as widen_f16.
        unsafe { *out.add(i) = bfloat_to_float(src.cast::<u16>().add(i).read_unaligned()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_trip() {
        for h in 0..=u16::MAX {
            let f = half_to_float(h);
            if !f.is_nan() {
                assert_eq!(float_to_half(f), h, "{h:#06x}");
            }
        }
        // 1 + 2^-11 lies exactly between two halves and rounds to the even one.
        assert_eq!(float_to_half(1.0 + 1.0 / 2048.0), 0x3C00);
        assert_eq!(float_to_half(1.0 + 3.0 / 2048.0), 0x3C02);
        assert_eq!(float_to_half(65520.0), 0x7C00); // rounds up to infinity
        assert_eq!(float_to_half(1e-8), 0);
        assert_eq!(bfloat_to_float(0x3F80), 1.0);
    }

    #[test]
    fn widening_reads_unaligned_bytes() {
        let bytes = [0u8, 0x00, 0x3C, 0x00, 0xC0];
        let mut out = [0.0f32; 2];
        unsafe { widen_f16(bytes.as_ptr().add(1), out.as_mut_ptr(), 2) };
        assert_eq!(out, [1.0, -2.0]);
    }
}

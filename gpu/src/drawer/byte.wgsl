// Shared by the list pass and the resolve.

// The core's 8-bit coverage of an f32 area (`composite::area_coverage`,
// `((area as f64).clamp(0, 1) * 255 + 0.5) as u8`), exactly: v * 255 is exact in binary64, and so
// is v * 255 + 0.5 wherever it can reach 1.
fn coverage_byte(bits: u32) -> u32 {
    let e = (bits >> 23u) & 255u;
    if ((bits & 0x80000000u) != 0u || (e == 255u && (bits & 0x7fffffu) != 0u) || bits == 0u) {
        return 0u;
    }
    if (e >= 127u) {
        return 255u;
    }
    var m = bits & 0x7fffffu;
    var k = 149u;
    if (e != 0u) {
        m |= 0x800000u;
        k = 150u - e;
    }
    if (k - 1u >= 32u) {
        return 0u;
    }
    return (((m * 255u) >> (k - 1u)) + 1u) >> 1u;
}

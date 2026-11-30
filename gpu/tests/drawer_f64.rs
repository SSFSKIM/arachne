//! The drawer's soft binary64 (`f64.wgsl`, IEEE binary64 on two 32-bit words) is Rust's `f64` and
//! the `libm` crate the core computes with, bit for bit: each of its public functions (but
//! `d_bits`, which only packs two words), run on the software adapter in a compute shader of its
//! own, gives Rust's result on 100,000 inputs. The inputs are special values against one another
//! (both zeros, both infinities, quiet and signalling NaNs of either sign and several payloads,
//! the least and greatest subnormals, the least normal, the greatest finite value, 1 and its
//! neighbours); operands built to land on rounding boundaries (sums and products exactly halfway
//! between two doubles, so that ties go to even; products and quotients exactly halfway between
//! two subnormals; square roots within a hair of a midpoint, as near as a binary square root
//! comes; results that overflow to infinity or round up to it, that underflow into and through
//! the subnormals, sums that cancel exactly); operands whose exponents lie far apart; the argument
//! ranges where `hypot` rescales and `atan2` reduces; and random bit patterns. Addition,
//! subtraction, multiplication, division and square root round to nearest, ties to even, as
//! Rust's operators and `f64::sqrt`; `d_hypot` and `d_atan2` are `libm` 0.2.16's `hypot` and
//! `atan2`; `d_eq`, `d_lt`, `d_le`, `d_gt`, `d_ge`, `d_total_cmp` and `d_clamp` are Rust's, NaN
//! operands included; `d_neg`, `d_abs`, `d_is_nan`, `d_is_finite` and `d_is_inf` are Rust's, NaN
//! payloads included; `d_from_u32` and `d_from_i32` are Rust's `as f64`. `d_to_f32_down` and
//! `d_to_f32_up` are the greatest f32 not above the value and the least f32 not below it, with no
//! subnormal result: as their comments say, a value between 0 and the least normal f32 gives 0 or
//! that normal, its sign kept. `d_to_f32` truncates toward zero, infinite past the greatest f32
//! and zero below the least normal, as its comment says; it is not Rust's `as f32`, which rounds to
//! nearest and which `d_to_f32_rne` is (ties to even, subnormals and overflow included). `d_floor`
//! and `d_ceil` are Rust's `floor` and `ceil`, signed zeros included; `d_from_f32` is Rust's `as
//! f64` of an f32 (a NaN quieted, its payload kept, as the x86 runner converts it). The 8-bit
//! coverage of an f32 area (`byte.wgsl`'s `coverage_byte`, both passes') is the core's
//! `composite::area_coverage`, on every step's boundary as an f32 and its neighbours (0x3b008080,
//! just below the first step, among them).
//!
//! What a NaN is compared as. Rust leaves the sign and payload of a NaN that arithmetic produces
//! to the platform, so no Rust result fixes them; the library documents its own rule (at
//! `d_add`), and its other arithmetic follows it: the first NaN operand with its quiet bit set
//! (of `d_sub`, `b` negated; of `d_atan2`, `x` before `y`, as `libm` adds them), else the
//! positive default NaN. `d_add`, `d_sub`, `d_mul`, `d_div`, `d_sqrt` and `d_atan2` give a NaN
//! exactly where Rust does, and that NaN is the rule's, bit for bit. A NaN `d_hypot` gives is
//! `libm`'s own bits (an operand's magnitude) and is compared exactly. `f64::min` and `f64::max`
//! leave the choice between -0 and +0, between two NaNs, and with a signalling NaN to the
//! platform: `d_min` and `d_max` are compared with the rule they document (a NaN operand yields
//! the other, equal operands yield the first), and the rule is checked against Rust's result
//! wherever Rust fixes it. An f32 NaN that a conversion gives is compared as a NaN only, since no
//! comment fixes its payload.

use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::Instant;

use wgpu::util::DeviceExt;

const F64: &str = concat!(
    include_str!("../src/drawer/f64.wgsl"),
    include_str!("../src/drawer/byte.wgsl")
);

/// Cases per function.
const CASES: usize = 100_000;
/// Cases per dispatch.
const CHUNK: usize = 25_000;

const SIGN: u64 = 1 << 63;
const FRAC: u64 = (1 << 52) - 1;
const QUIET: u64 = 1 << 51;
const DEFAULT_NAN: u64 = 0x7FF8_0000_0000_0000;

fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

fn exp(bits: u64) -> i64 {
    ((bits >> 52) & 0x7FF) as i64
}

// ------------------------------------------------------------------------------------------
// The kernel: one call of the function under test per invocation.

/// The kernel's inputs are three binary64 per case (six words), its outputs the result's two
/// words and a word marking the case as run.
fn kernel(result: &str) -> String {
    format!(
        "{F64}
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&outp) / 3u) {{ return; }}
    let a = vec2<u32>(inp[6u * i], inp[6u * i + 1u]);
    let b = vec2<u32>(inp[6u * i + 2u], inp[6u * i + 3u]);
    let c = vec2<u32>(inp[6u * i + 4u], inp[6u * i + 5u]);
    let r: vec2<u32> = {result};
    outp[3u * i] = r.x;
    outp[3u * i + 1u] = r.y;
    outp[3u * i + 2u] = i ^ 0xA5A5A5A5u;
}}
"
    )
}

fn gpu() -> &'static (wgpu::Device, wgpu::Queue) {
    static GPU: OnceLock<(wgpu::Device, wgpu::Queue)> = OnceLock::new();
    GPU.get_or_init(|| {
        arachne_gpu::testing::software_device()
            .unwrap_or_else(|e| panic!("a device on the software adapter: {e}"))
    })
}

/// The kernel's result for each case, its two words as one u64.
fn run(name: &str, result: &str, cases: &[[u64; 3]]) -> Vec<u64> {
    let (device, queue) = gpu();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(kernel(result).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    let mut out = Vec::with_capacity(cases.len());
    for chunk in cases.chunks(CHUNK) {
        let bytes: Vec<u8> = chunk
            .iter()
            .flat_map(|case| case.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("f64 cases"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (chunk.len() * 12) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f64 results"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f64 results read back"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(name) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(chunk.len().div_ceil(64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        let submission = queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap_or_else(|e| panic!("{name}: waiting for the dispatch: {e}"));
        receiver
            .recv()
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|e| panic!("{name}: mapping the results: {e}"));
        let words: Vec<u32> = slice
            .get_mapped_range()
            .unwrap_or_else(|e| panic!("{name}: reading the results: {e}"))
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        staging.unmap();
        for (i, w) in words.chunks_exact(3).enumerate() {
            assert_eq!(
                w[2],
                i as u32 ^ 0xA5A5_A5A5,
                "{name}: case {i} of a chunk never ran"
            );
            out.push(u64::from(w[0]) | (u64::from(w[1]) << 32));
        }
    }
    out
}

// ------------------------------------------------------------------------------------------
// References.

/// An arithmetic result: Rust's, or when it is a NaN, the library's rule over `operands` (in the
/// order the library looks at them): the first NaN quieted, else the default NaN.
fn arith(r: f64, operands: &[u64]) -> u64 {
    if !r.is_nan() {
        return r.to_bits();
    }
    operands
        .iter()
        .find(|&&o| f(o).is_nan())
        .map_or(DEFAULT_NAN, |&o| o | QUIET)
}

/// Rust's `f64::min` (`max` when `max`) by the rule the library documents, checked against Rust's
/// own result where Rust specifies it: not between two NaNs, nor between -0 and +0, nor with a
/// signalling NaN (which Rust allows to give a NaN).
fn min_max(a: u64, b: u64, max: bool) -> u64 {
    let (x, y) = (f(a), f(b));
    let rule = if x.is_nan() {
        b
    } else if y.is_nan() || (if max { y <= x } else { x <= y }) {
        a
    } else {
        b
    };
    let rust = if max { x.max(y) } else { x.min(y) };
    let signalling = |v: u64| f(v).is_nan() && v & QUIET == 0;
    if x.is_nan() && y.is_nan() {
        assert!(rust.is_nan());
    } else if !(x == y && a != b) && !signalling(a) && !signalling(b) {
        assert_eq!(
            rust.to_bits(),
            rule,
            "Rust's f64::{}({a:#018x}, {b:#018x})",
            if max { "max" } else { "min" }
        );
    }
    rule
}

/// The greatest f32 not above `x`, never subnormal; a zero keeps its sign.
fn to_f32_down(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let mut v = x as f32;
    if f64::from(v) > x {
        v = v.next_down();
    }
    if v > 0.0 && v < f32::MIN_POSITIVE {
        v = 0.0;
    }
    if v < 0.0 && v > -f32::MIN_POSITIVE {
        v = -f32::MIN_POSITIVE;
    }
    v
}

/// The least f32 not below `x`, never subnormal; a zero keeps its sign.
fn to_f32_up(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let mut v = x as f32;
    if f64::from(v) < x {
        v = v.next_up();
    }
    if v > 0.0 && v < f32::MIN_POSITIVE {
        v = f32::MIN_POSITIVE;
    }
    if v < 0.0 && v > -f32::MIN_POSITIVE {
        v = -0.0;
    }
    v
}

/// `x` truncated toward zero to an f32: infinite past the greatest f32, zero below the least
/// normal.
fn to_f32_trunc(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let ax = x.abs();
    let m = if ax > f64::from(f32::MAX) {
        f32::INFINITY
    } else if ax < f64::from(f32::MIN_POSITIVE) {
        0.0
    } else {
        to_f32_down(ax)
    };
    if x.is_sign_negative() { -m } else { m }
}

fn flag(b: bool) -> u64 {
    u64::from(b)
}

fn f32_word(v: f32) -> u64 {
    u64::from(v.to_bits())
}

// ------------------------------------------------------------------------------------------
// Inputs.

struct Rng(u64);

impl Rng {
    /// splitmix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    fn bit(&mut self) -> u64 {
        self.next() & 1
    }
    fn word(&mut self) -> u64 {
        self.next() >> 32
    }
    fn unit(&mut self) -> f64 {
        self.word() as f64 / 4_294_967_296.0
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

fn mk(sign: u64, e: i64, m: u64) -> u64 {
    (sign << 63) | ((e as u64) << 52) | (m & FRAC)
}

/// A fraction field shaped to stress rounding: random, short, sparse, nearly all ones, all ones.
fn mant(r: &mut Rng) -> u64 {
    match r.below(7) {
        0 | 1 => r.next() & FRAC,
        2 => {
            let k = r.range(0, 30) as u32;
            ((r.next() & FRAC) >> (52 - k)) << (52 - k)
        }
        3 => {
            let mut v = 0;
            for _ in 0..r.range(1, 4) {
                v |= 1 << r.range(0, 51);
            }
            v
        }
        4 => {
            let k = r.range(0, 52) as u32;
            (FRAC ^ ((1u64 << k) - 1)) | r.bit()
        }
        5 => FRAC,
        _ => (1u64 << r.range(1, 52)) - 1,
    }
}

/// A fraction field whose top `1..=maxk` bits are random and the rest zero.
fn short_mant(r: &mut Rng, maxk: i64) -> u64 {
    let k = r.range(1, maxk) as u32;
    ((r.next() & ((1u64 << k) - 1)) << (52 - k)) & FRAC
}

fn any_exp(r: &mut Rng) -> i64 {
    match r.below(16) {
        0..=5 => r.range(0, 0x7FF),
        6..=8 => r.range(0x3FF - 40, 0x3FF + 40),
        9 | 10 => r.range(0, 4),
        11 | 12 => r.range(0x7F8, 0x7FE),
        13 => 0x7FF,
        _ => r.range(1, 0x7FE),
    }
}

/// Any value: random bits one time in eight, else a stressed fraction under a stressed exponent.
fn val(r: &mut Rng) -> u64 {
    if r.below(8) == 0 {
        return r.next();
    }
    let e = any_exp(r);
    mk(r.bit(), e, mant(r))
}

/// A finite value of biased exponent `e` (clamped to the finite range).
fn fin(e: i64, r: &mut Rng) -> u64 {
    mk(r.bit(), e.clamp(0, 0x7FE), mant(r))
}

fn pow2(p: i64) -> f64 {
    f64::from_bits(((p + 1023) as u64) << 52)
}

/// `k * 2^p`, exact while it is a normal double.
fn scaled(k: f64, mut p: i64) -> f64 {
    let mut x = k;
    while p > 1023 {
        x *= pow2(1023);
        p -= 1023;
    }
    while p < -1022 {
        x *= pow2(-1022);
        p += 1022;
    }
    x * pow2(p)
}

/// An odd 54-bit integer's two odd factors: their product lies exactly halfway between two doubles.
fn tie_factors(r: &mut Rng) -> (u64, u64) {
    loop {
        let p = (1 << 26) | (r.next() & ((1 << 26) - 1)) | 1;
        let lo = (1u64 << 53).div_ceil(p);
        let hi = ((1u64 << 54) - 1) / p;
        let q = (lo + r.below(hi - lo + 1)) | 1;
        if q <= hi && p * q >= 1 << 53 {
            return (p, q);
        }
    }
}

/// `m * 2^(-1074 - s)` scaled up by `2^k` (a normal double), with `2^k` (a normal double): their
/// quotient, and the product with `2^-k`, fall between two subnormals, exactly halfway when the
/// low `s` bits of `m` are 100..0.
fn subnormal_tie(r: &mut Rng) -> (u64, i64) {
    let width = r.range(1, 53) as u32;
    let mut m = r.next() & ((1u64 << width) - 1);
    let s = r.range(1, 4);
    if r.bit() == 1 {
        m = (m & !((1u64 << s) - 1)) | (1u64 << (s - 1));
    }
    let m = m.max(1);
    let k = r.range(110, 1022);
    (scaled(m as f64, k - 1074 - s).to_bits(), k)
}

/// Special values, each with both signs.
fn edges() -> Vec<u64> {
    let mut out = Vec::new();
    for v in [
        0x0000_0000_0000_0000u64,
        0x0000_0000_0000_0001,
        0x0000_0000_0000_0002,
        0x0000_0000_0000_0003,
        0x000F_FFFF_FFFF_FFFF,
        0x0008_0000_0000_0000,
        0x0010_0000_0000_0000,
        0x0010_0000_0000_0001,
        0x001F_FFFF_FFFF_FFFF,
        0x3FF0_0000_0000_0000,
        0x3FF0_0000_0000_0001,
        0x3FEF_FFFF_FFFF_FFFF,
        0x4000_0000_0000_0000,
        0x3FF8_0000_0000_0000,
        0x3FE0_0000_0000_0000,
        0x7FEF_FFFF_FFFF_FFFF,
        0x7FE0_0000_0000_0000,
        0x7C90_0000_0000_0000, // half an ulp of the greatest finite value
        0x7C8F_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000,
        0x7FF8_0000_0000_0000,
        0x7FF8_0000_0000_0001,
        0x7FFC_0000_DEAD_BEEF,
        0x7FFF_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0001,
        0x7FF4_0000_0000_0000,
        0x7FF0_0000_0000_0100,
        0x7FF7_FFFF_FFFF_FFFF,
        0x4009_21FB_5444_2D18,
        0x3FDC_0000_0000_0000,
        0x3FE6_0000_0000_0000,
        0x3FF3_0000_0000_0000,
        0x4003_8000_0000_0000,
        0x3E40_0000_0000_0000,
        0x4410_0000_0000_0000,
        0x43F0_0000_0000_0000,
        0x3BF0_0000_0000_0000,
        0x5FEF_FFFF_FFFF_FFFF,
        0x2000_0000_0000_0000,
        0x47EF_FFFF_E000_0000,
        0x47EF_FFFF_E000_0001,
        0x47EF_FFFF_F000_0000,
        0x47F0_0000_0000_0000,
        0x3810_0000_0000_0000,
        0x380F_FFFF_FFFF_FFFF,
        0x36A0_0000_0000_0000,
        0x3690_0000_0000_0000,
        0x7E37_E43C_8800_759C,
        0x01A5_6E1F_C2F8_F359,
        0x3FB9_9999_9999_999A,
        0x4340_0000_0000_0000,
        0x4330_0000_0000_0000,
        0x3CA0_0000_0000_0000,
        0x3CB0_0000_0000_0000,
        0x7FDF_FFFF_FFFF_FFFF,
        0x0000_0000_8000_0000,
    ] {
        out.push(v);
        out.push(v | SIGN);
    }
    out
}

type Gen = fn(&mut Rng, &[u64]) -> [u64; 3];

fn gen_unary(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    let a = if r.below(10) == 0 {
        r.pick(edge)
    } else {
        val(r)
    };
    [a, 0, 0]
}

/// One operand from the special values one time in ten, the other one time in ten.
fn edge_mix(r: &mut Rng, edge: &[u64]) -> Option<[u64; 3]> {
    match r.below(10) {
        0 => Some([r.pick(edge), val(r), 0]),
        1 => Some([val(r), r.pick(edge), 0]),
        _ => None,
    }
}

fn gen_add(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    if let Some(c) = edge_mix(r, edge) {
        return c;
    }
    let a = val(r);
    let ea = exp(a);
    let b = match r.below(11) {
        0 => val(r),
        1 => fin(ea + r.range(-3, 3), r),
        // Exponents just past the sticky bit's reach, and far past it.
        2 => fin(ea - r.range(50, 58), r),
        3 => fin(ea - r.range(59, 2100), r),
        // Near cancellation, and exact cancellation.
        4 => (a ^ (r.next() & ((1 << r.range(0, 31)) - 1))) ^ (r.bit() << 63),
        5 => a ^ (r.bit() << 63),
        6 => return [fin(r.range(0, 3), r), fin(r.range(0, 3), r), 0],
        // Sums that overflow, or round up to infinity.
        7 => {
            let e = r.range(0x7F0, 0x7FE);
            let s = r.bit();
            return [
                mk(s, e, mant(r)),
                mk(s, (e - r.range(0, 2)).clamp(0, 0x7FE), mant(r)),
                0,
            ];
        }
        8 => fin(ea - r.range(1, 2), r) ^ (a & SIGN) ^ SIGN,
        // Odd multiples of half of a's ulp: halfway between two doubles while the sum stays in a's
        // binade; and their neighbours.
        9 if (1..0x7FF).contains(&ea) => {
            let k = r.pick(&[1.0, 3.0, 5.0, 7.0]);
            let b = scaled(k, ea - 1023 - 53).to_bits();
            let b = if r.below(4) == 0 {
                b.wrapping_add_signed(r.range(-1, 1))
            } else {
                b
            };
            b | (r.bit() << 63)
        }
        _ => val(r),
    };
    [a, b, 0]
}

/// A product's operands with the product's biased exponent near `target`.
fn mul_exps(r: &mut Rng) -> (i64, i64) {
    let ea = r.range(1, 0x7FE);
    let target = match r.below(10) {
        0 => r.range(-60, 2),
        1 => r.range(0x7FC, 0x801),
        _ => r.range(1, 0x7FE),
    };
    (ea, (target - ea + 1023).clamp(1, 0x7FE))
}

fn gen_mul(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    if let Some(c) = edge_mix(r, edge) {
        return c;
    }
    let a = val(r);
    let ea = exp(a);
    match r.below(9) {
        0 => [a, val(r), 0],
        // Products near and into the subnormals.
        1 => [a, fin(1024 - r.range(-5, 60) - ea, r), 0],
        // Products near the overflow threshold.
        2 => [a, fin(0x7FE + 0x3FF - ea + r.range(-3, 2), r), 0],
        3 => {
            let ex = r.range(1, 0x7FE);
            let ey = if r.bit() == 1 {
                r.range(1, 0x7FE)
            } else {
                (1024 - r.range(-5, 60) - ex).clamp(0, 0x7FE)
            };
            let (sa, sb) = (r.bit(), r.bit());
            [
                mk(sa, ex, short_mant(r, 27)),
                mk(sb, ey, short_mant(r, 27)),
                0,
            ]
        }
        4 => [
            fin(r.range(0, 60), r),
            fin(r.range(0x3FF - 60, 0x3FF + 60), r),
            0,
        ],
        // Exactly halfway between two doubles (or two subnormals, or past the greatest finite).
        5 | 6 => {
            let (p, q) = tie_factors(r);
            let (ex, ey) = mul_exps(r);
            let (sa, sb) = (r.bit(), r.bit());
            let pa = mk(sa, ex, (p as f64).to_bits());
            let qb = mk(sb, ey, (q as f64).to_bits());
            [pa, qb, 0]
        }
        // Exactly halfway, or not, between two subnormals.
        7 => {
            let (x, k) = subnormal_tie(r);
            [x | (r.bit() << 63), pow2(-k).to_bits() | (r.bit() << 63), 0]
        }
        _ => [val(r), val(r), 0],
    }
}

fn gen_div(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    if let Some(c) = edge_mix(r, edge) {
        return c;
    }
    let a = val(r);
    let ea = exp(a);
    match r.below(9) {
        0 => [a, val(r), 0],
        // Quotients near and into the subnormals.
        1 => [a, fin(ea + 1022 + r.range(-60, 60), r), 0],
        // Quotients near the overflow threshold.
        2 => [a, fin(ea - 1023 + r.range(-2, 3), r), 0],
        // Exact quotients, and their neighbours.
        3 => {
            let b = fin(r.range(1, 0x7FE), r);
            let k = r.range(1, 27) as u32;
            let q = ((r.next() & ((1u64 << k) - 1)).max(1)) as f64;
            let p = f(b) * q * 2f64.powi(r.range(-40, 40) as i32);
            [p.to_bits().wrapping_add_signed(r.range(-1, 1)), b, 0]
        }
        // Equal fractions.
        4 => [
            mk(r.bit(), ea.clamp(0, 0x7FE), a),
            mk(r.bit(), r.range(0, 0x7FE), a),
            0,
        ],
        // Exactly halfway, or not, between two subnormals: a binary quotient falls on a midpoint
        // nowhere else.
        5 | 6 => {
            let (x, k) = subnormal_tie(r);
            let b = if r.below(3) == 0 {
                scaled(r.pick(&[3.0, 5.0, 7.0, 9.0]), k).to_bits()
            } else {
                pow2(k).to_bits()
            };
            [x | (r.bit() << 63), b | (r.bit() << 63), 0]
        }
        7 => [
            fin(r.range(0x7F0, 0x7FE), r),
            fin(r.range(0x3E0, 0x3FF), r),
            0,
        ],
        _ => [val(r), val(r), 0],
    }
}

fn gen_sqrt(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    match r.below(7) {
        // Exact squares and their neighbours.
        0 => {
            let e = r.range(1, 0x7FE);
            let x = f(mk(0, e, short_mant(r, 26)));
            [(x * x).to_bits().wrapping_add_signed(r.range(-1, 1)), 0, 0]
        }
        // Squares of midpoints between two doubles, rounded each way: their roots lie within a
        // hair of a midpoint.
        1 | 2 => {
            let m = u128::from((1u64 << 53) | (r.next() & ((1 << 53) - 1)) | 1);
            let sq = m * m;
            let shift = 128 - sq.leading_zeros() - 53;
            let mut sig = (sq >> shift) as u64;
            let step = r.range(-1, 1);
            if sig > 1 << 52 && sig < (1 << 53) - 1 {
                sig = sig.wrapping_add_signed(step);
            }
            let parity = (1023 + 52 + i64::from(shift)) & 1;
            let mut e = r.range(1, 0x7FE);
            if e & 1 != parity {
                e += if e == 0x7FE { -1 } else { 1 };
            }
            [mk(0, e, sig), 0, 0]
        }
        3 => [fin(r.range(0, 3), r), 0, 0],
        4 => [mk(0, r.range(0, 0x7FE), mant(r)), 0, 0],
        _ => gen_unary(r, edge),
    }
}

fn gen_cmp(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    let a = val(r);
    match r.below(5) {
        0 => [a, a, 0],
        1 => [a, a ^ (r.next() & 3) ^ (r.bit() << 63), 0],
        2 => [r.pick(edge), r.pick(edge), 0],
        3 => [r.pick(edge), a, 0],
        _ => [a, val(r), 0],
    }
}

fn gen_clamp(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    loop {
        let (x, y) = if r.below(4) == 0 {
            (r.pick(edge), r.pick(edge))
        } else {
            (val(r), val(r))
        };
        // Rust's clamp asks lo <= hi, neither a NaN.
        if f(x).is_nan() || f(y).is_nan() {
            continue;
        }
        let (lo, hi) = if f(x) <= f(y) { (x, y) } else { (y, x) };
        let v = match r.below(6) {
            0 => r.pick(edge),
            1 => r.pick(&[lo, hi]),
            2 => r.pick(&[lo, hi]).wrapping_add_signed(r.range(-1, 1)),
            _ => val(r),
        };
        return [v, lo, hi];
    }
}

fn gen_hypot(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    if let Some(c) = edge_mix(r, edge) {
        return c;
    }
    let a = val(r);
    let ea = exp(a);
    match r.below(8) {
        0 => [a, val(r), 0],
        // Exponents just within and past the 64 that `hypot` adds directly beyond.
        1 => [a, fin(ea - r.range(60, 68), r), 0],
        // Where it scales down, and where it scales up.
        2 => [
            fin(0x3FF + 510 + r.range(-2, 3), r),
            fin(0x3FF + 510 + r.range(-80, 3), r),
            0,
        ],
        3 => [
            fin(0x3FF - 450 + r.range(-3, 2), r),
            fin(0x3FF - 450 + r.range(-80, 40), r),
            0,
        ],
        4 => [fin(r.range(0, 5), r), fin(r.range(0, 60), r), 0],
        5 => [a, fin(ea + r.range(-30, 30), r), 0],
        6 => [
            fin(0x3FF + r.range(-30, 30), r),
            fin(0x3FF + r.range(-30, 30), r),
            0,
        ],
        _ => [val(r), val(r), 0],
    }
}

fn gen_atan2(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    if let Some(c) = edge_mix(r, edge) {
        return c;
    }
    let a = val(r);
    let ea = exp(a);
    let sign = |r: &mut Rng| if r.bit() == 1 { -1.0 } else { 1.0 };
    match r.below(8) {
        0 => [a, val(r), 0],
        // Ratios at the edges of atan's reduction intervals.
        1 => {
            let x = fin(r.range(1, 0x7FE), r);
            let base = r.pick(&[
                7.0 / 16.0,
                11.0 / 16.0,
                19.0 / 16.0,
                39.0 / 16.0,
                2f64.powi(-27),
                2f64.powi(66),
                1.0,
            ]);
            let t = base * (1.0 + (r.unit() - 0.5) * 2f64.powi(-(r.range(0, 52) as i32)));
            [(f(x) * t * sign(r)).to_bits(), x, 0]
        }
        2 => [fin(ea + r.range(-70, 70), r), a, 0],
        // x = ±1, where atan2 is atan.
        3 => [a, 0x3FF0_0000_0000_0000 | (r.bit() << 63), 0],
        4 => {
            let x = fin(r.range(0x200, 0x600), r);
            let s = sign(r);
            [(f(x) * r.unit() * 3.0 * s).to_bits(), x, 0]
        }
        // Exponents 64 apart, where atan2 answers ±pi/2 or ±0 without atan.
        5 => {
            let d = r.pick(&[-65, -64, -63, 63, 64, 65]) + r.range(-1, 1);
            [fin(ea + d, r), a, 0]
        }
        6 => [
            fin(r.range(0x3FF - 70, 0x3FF + 70), r),
            fin(r.range(0x3FF - 70, 0x3FF + 70), r),
            0,
        ],
        _ => [val(r), val(r), 0],
    }
}

fn gen_int(r: &mut Rng, _: &[u64]) -> [u64; 3] {
    let k = r.range(0, 32);
    let v = if k == 32 {
        r.word()
    } else {
        r.word() & ((1 << k) - 1)
    };
    let v = match r.below(6) {
        0 => r.pick(&[0, 1, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 0x8000_0001]),
        1 => (1u64 << r.range(0, 31)).wrapping_add_signed(r.range(-1, 1)) & 0xFFFF_FFFF,
        2 => v.wrapping_neg() & 0xFFFF_FFFF,
        _ => v,
    };
    [v, 0, 0]
}

fn gen_f32(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    match r.below(7) {
        // About the least normal f32, and the greatest finite one.
        0 => [fin(r.range(1023 - 130, 1023 - 122), r), 0, 0],
        1 => [fin(r.range(1023 + 125, 1023 + 129), r), 0, 0],
        // f32 values, and their binary64 neighbours.
        2 | 3 => {
            let low = r.word()
                & if r.bit() == 1 {
                    0xE000_0000
                } else {
                    0xFFFF_FFFF
                };
            let m = ((r.word() & 0xF_FFFF) << 32) | low;
            let x = mk(r.bit(), r.range(1023 - 126, 1023 + 127), m);
            let x = if r.bit() == 1 {
                x.wrapping_add_signed(r.range(-1, 1))
            } else {
                x
            };
            [x, 0, 0]
        }
        _ => gen_unary(r, edge),
    }
}

/// Doubles about f32 rounding boundaries: exactly halfway between two f32 (normal and subnormal),
/// a binary64 ulp either side, and `gen_f32`'s.
fn gen_f32_ties(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    match r.below(3) {
        0 => {
            let m = ((r.word() & 0xF_FFFF) << 32) | (r.word() & 0xE000_0000) | 0x1000_0000;
            let x = mk(r.bit(), r.range(1023 - 126, 1023 + 127), m);
            [x.wrapping_add_signed(r.range(-1, 1)), 0, 0]
        }
        1 => {
            // Halfway between two subnormal f32: k + 1/2 times 2^-149.
            let k = r.word() & 0x7F_FFFF;
            let x = (k as f64 + 0.5) * pow2(-149);
            let x = x.to_bits() | (r.bit() << 63);
            [x.wrapping_add_signed(r.range(-1, 1)), 0, 0]
        }
        _ => gen_f32(r, edge),
    }
}

/// Doubles at, and a hair from, integers and halves, and `gen_unary`'s.
fn gen_round(r: &mut Rng, edge: &[u64]) -> [u64; 3] {
    match r.below(3) {
        0 => {
            let v = r.range(-70_000, 70_000) as f64 * 0.5;
            [v.to_bits().wrapping_add_signed(r.range(-2, 2)), 0, 0]
        }
        1 => [(r.unit() * 8.0 - 4.0).to_bits(), 0, 0],
        _ => gen_unary(r, edge),
    }
}

/// f32 words: zeros, subnormals, infinities, NaNs and random values.
fn gen_f32_word(r: &mut Rng, _: &[u64]) -> [u64; 3] {
    let w = match r.below(4) {
        0 => r.pick(&[0, 0x8000_0000, 1, 0x7F_FFFF, 0x80_0000, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000]),
        1 => r.word() & 0x807F_FFFF,
        _ => r.word(),
    };
    [w, 0, 0]
}

/// f32 areas about every step of the 8-bit coverage ((k + 1/2) / 255 as an f32 and its
/// neighbours), 0x3b008080 (just below the first step), the ends, and random words.
fn gen_area(r: &mut Rng, _: &[u64]) -> [u64; 3] {
    let w = match r.below(5) {
        0 | 1 => {
            let k = r.range(0, 255) as f32;
            let at = ((k + 0.5) / 255.0).to_bits() as u64;
            at.wrapping_add_signed(r.range(-3, 3)) & 0xFFFF_FFFF
        }
        2 => r.pick(&[0x3b00_8080, 0x3b00_8081, 0x3b00_807f, 0, 0x8000_0000, 0x3f80_0000, 0x3f7f_ffff, 0x7f80_0000, 0x7fc0_0000, 0xbf80_0000, 1]),
        3 => (r.unit() as f32).to_bits() as u64,
        _ => r.word(),
    };
    [w, 0, 0]
}

// ------------------------------------------------------------------------------------------
// The check.

/// Runs `result` (a WGSL expression of `a`, `b`, `c` giving `vec2<u32>`) on the special values
/// (every pair of them for two operands) and then on `generate`'s cases up to [`CASES`], and
/// compares each with `expect`. An `f32` result (its bits in the low word) that is expected to be
/// a NaN is compared as a NaN; everything else bit for bit.
fn check(
    name: &str,
    result: &str,
    arity: usize,
    generate: Gen,
    expect: fn(u64, u64, u64) -> u64,
    f32_result: bool,
) {
    let edge = edges();
    let mut cases: Vec<[u64; 3]> = Vec::with_capacity(CASES);
    match arity {
        1 => cases.extend(edge.iter().map(|&x| [x, 0, 0])),
        2 => {
            for &x in &edge {
                cases.extend(edge.iter().map(|&y| [x, y, 0]));
            }
        }
        _ => {
            for &lo in &edge {
                for &hi in &edge {
                    if f(lo) <= f(hi) {
                        let mut r = Rng(lo ^ hi.rotate_left(7));
                        cases.extend((0..3).map(|_| [r.pick(&edge), lo, hi]));
                    }
                }
            }
        }
    }
    let mut r = Rng(name.bytes().fold(0xF64u64, |h, b| {
        h.wrapping_mul(31).wrapping_add(u64::from(b))
    }));
    while cases.len() < CASES {
        cases.push(generate(&mut r, &edge));
    }
    let start = Instant::now();
    let got = run(name, result, &cases);
    let seconds = start.elapsed().as_secs_f64();
    let mut bad = 0;
    let mut shown = Vec::new();
    for (case, &g) in cases.iter().zip(&got) {
        let e = expect(case[0], case[1], case[2]);
        let ok = if f32_result {
            let (ef, gf) = (f32::from_bits(e as u32), f32::from_bits(g as u32));
            g >> 32 == 0 && if ef.is_nan() { gf.is_nan() } else { e == g }
        } else {
            e == g
        };
        if !ok {
            bad += 1;
            if shown.len() < 12 {
                let args: Vec<String> = case[..arity]
                    .iter()
                    .map(|&v| format!("{v:#018x} ({:e})", f(v)))
                    .collect();
                shown.push(format!(
                    "  {name}({}) = {g:#018x}, expected {e:#018x}",
                    args.join(", ")
                ));
            }
        }
    }
    eprintln!(
        "f64.wgsl {name}: {} cases, {bad} mismatches, {seconds:.1} s on the GPU (with its compile)",
        cases.len()
    );
    assert!(
        bad == 0,
        "{name}: {bad} of {} cases differ:\n{}",
        cases.len(),
        shown.join("\n")
    );
}

macro_rules! functions {
    ($($test:ident: $result:literal, $arity:literal, $generate:expr, $expect:expr, $f32:literal;)*) => {
        $(
            #[test]
            fn $test() {
                check(stringify!($test), $result, $arity, $generate, $expect, $f32);
            }
        )*
    };
}

functions! {
    d_add: "d_add(a, b)", 2, gen_add, |a, b, _| arith(f(a) + f(b), &[a, b]), false;
    d_sub: "d_sub(a, b)", 2, gen_add, |a, b, _| arith(f(a) - f(b), &[a, b ^ SIGN]), false;
    d_mul: "d_mul(a, b)", 2, gen_mul, |a, b, _| arith(f(a) * f(b), &[a, b]), false;
    d_div: "d_div(a, b)", 2, gen_div, |a, b, _| arith(f(a) / f(b), &[a, b]), false;
    d_sqrt: "d_sqrt(a)", 1, gen_sqrt, |a, _, _| arith(f(a).sqrt(), &[a]), false;
    d_neg: "d_neg(a)", 1, gen_unary, |a, _, _| (-f(a)).to_bits(), false;
    d_abs: "d_abs(a)", 1, gen_unary, |a, _, _| f(a).abs().to_bits(), false;
    d_is_nan: "vec2<u32>(select(0u, 1u, d_is_nan(a)), 0u)", 1, gen_unary,
        |a, _, _| flag(f(a).is_nan()), false;
    d_is_finite: "vec2<u32>(select(0u, 1u, d_is_finite(a)), 0u)", 1, gen_unary,
        |a, _, _| flag(f(a).is_finite()), false;
    d_is_inf: "vec2<u32>(select(0u, 1u, d_is_inf(a)), 0u)", 1, gen_unary,
        |a, _, _| flag(f(a).is_infinite()), false;
    d_eq: "vec2<u32>(select(0u, 1u, d_eq(a, b)), 0u)", 2, gen_cmp, |a, b, _| flag(f(a) == f(b)), false;
    d_lt: "vec2<u32>(select(0u, 1u, d_lt(a, b)), 0u)", 2, gen_cmp, |a, b, _| flag(f(a) < f(b)), false;
    d_le: "vec2<u32>(select(0u, 1u, d_le(a, b)), 0u)", 2, gen_cmp, |a, b, _| flag(f(a) <= f(b)), false;
    d_gt: "vec2<u32>(select(0u, 1u, d_gt(a, b)), 0u)", 2, gen_cmp, |a, b, _| flag(f(a) > f(b)), false;
    d_ge: "vec2<u32>(select(0u, 1u, d_ge(a, b)), 0u)", 2, gen_cmp, |a, b, _| flag(f(a) >= f(b)), false;
    d_total_cmp: "vec2<u32>(bitcast<u32>(d_total_cmp(a, b)), 0u)", 2, gen_cmp,
        |a, b, _| u64::from(f(a).total_cmp(&f(b)) as i32 as u32), false;
    d_min: "d_min(a, b)", 2, gen_cmp, |a, b, _| min_max(a, b, false), false;
    d_max: "d_max(a, b)", 2, gen_cmp, |a, b, _| min_max(a, b, true), false;
    d_clamp: "d_clamp(a, b, c)", 3, gen_clamp, |v, lo, hi| f(v).clamp(f(lo), f(hi)).to_bits(), false;
    d_from_u32: "d_from_u32(a.x)", 1, gen_int, |a, _, _| f64::from(a as u32).to_bits(), false;
    d_from_i32: "d_from_i32(bitcast<i32>(a.x))", 1, gen_int,
        |a, _, _| f64::from(a as u32 as i32).to_bits(), false;
    d_hypot: "d_hypot(a, b)", 2, gen_hypot, |a, b, _| libm::hypot(f(a), f(b)).to_bits(), false;
    d_atan2: "d_atan2(a, b)", 2, gen_atan2, |y, x, _| arith(libm::atan2(f(y), f(x)), &[x, y]), false;
    d_to_f32_down: "vec2<u32>(bitcast<u32>(d_to_f32_down(a)), 0u)", 1, gen_f32,
        |a, _, _| f32_word(to_f32_down(f(a))), true;
    d_to_f32_up: "vec2<u32>(bitcast<u32>(d_to_f32_up(a)), 0u)", 1, gen_f32,
        |a, _, _| f32_word(to_f32_up(f(a))), true;
    d_to_f32: "vec2<u32>(bitcast<u32>(d_to_f32(a)), 0u)", 1, gen_f32,
        |a, _, _| f32_word(to_f32_trunc(f(a))), true;
    d_to_f32_rne: "vec2<u32>(d_to_f32_rne(a), 0u)", 1, gen_f32_ties,
        |a, _, _| f32_word(f(a) as f32), true;
    d_floor: "d_floor(a)", 1, gen_round, |a, _, _| f(a).floor().to_bits(), false;
    d_ceil: "d_ceil(a)", 1, gen_round, |a, _, _| f(a).ceil().to_bits(), false;
    d_from_f32: "d_from_f32(bitcast<f32>(a.x))", 1, gen_f32_word,
        |a, _, _| f64::from(f32::from_bits(a as u32)).to_bits(), false;
    coverage_byte: "vec2<u32>(coverage_byte(a.x), 0u)", 1, gen_area,
        |a, _, _| u64::from(arachne_core::composite::area_coverage(f32::from_bits(a as u32))), false;
}

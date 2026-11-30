//! PNG files of one byte, two bytes or three bytes per pixel, written whole: zlib's fixed-Huffman deflate,
//! each run of a repeated byte coded as a match at distance 1 and every other byte as a literal.
//! A frame's mismatch set and classes are mostly one value, so they stay small.

/// A greyscale PNG, one byte per pixel, `data` row by row.
pub fn grey(width: u32, height: u32, data: &[u8]) -> Vec<u8> {
    encode(width, height, 8, 0, 1, data)
}

/// A greyscale PNG, sixteen bits per pixel, `data` row by row (each value big-endian, as PNG
/// stores it).
pub fn grey16(width: u32, height: u32, data: &[u16]) -> Vec<u8> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_be_bytes()).collect();
    encode(width, height, 16, 0, 2, &bytes)
}

/// An RGB PNG, three bytes per pixel, `data` row by row.
pub fn rgb(width: u32, height: u32, data: &[u8]) -> Vec<u8> {
    encode(width, height, 8, 2, 3, data)
}

fn encode(
    width: u32,
    height: u32,
    depth: u8,
    colour_type: u8,
    bytes_per_pixel: usize,
    data: &[u8],
) -> Vec<u8> {
    let row = width as usize * bytes_per_pixel;
    assert_eq!(
        data.len(),
        row * height as usize,
        "a PNG's data is its rows"
    );
    // Each row behind its filter byte, 0 (none).
    let mut raw = Vec::with_capacity(data.len() + height as usize);
    for r in data.chunks(row.max(1)).take(height as usize) {
        raw.push(0);
        raw.extend_from_slice(r);
    }
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([depth, colour_type, 0, 0, 0]);
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
    out.extend((body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    let crc = crc32(&out[start..]);
    out.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *t = c;
    }
    let mut c = 0xffff_ffffu32;
    for b in bytes {
        c = table[((c ^ *b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c ^ 0xffff_ffff
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in bytes.chunks(5552) {
        for x in chunk {
            a += *x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// The bits of a deflate stream, least significant first.
struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn put(&mut self, value: u32, n: u32) {
        self.acc |= (value as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// A Huffman code, written from its most significant bit.
    fn code(&mut self, code: u32, n: u32) {
        self.put(code.reverse_bits() >> (32 - n), n);
    }

    fn literal(&mut self, b: u8) {
        if b < 144 {
            self.code(0x30 + b as u32, 8);
        } else {
            self.code(0x190 + b as u32 - 144, 9);
        }
    }

    /// A match of `len` (3 to 258) bytes at distance 1.
    fn repeat(&mut self, len: usize) {
        const BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        let i = BASE
            .iter()
            .rposition(|b| *b <= len)
            .expect("a match of 3 or more");
        let symbol = 257 + i as u32;
        if symbol < 280 {
            self.code(symbol - 256, 7);
        } else {
            self.code(0xc0 + symbol - 280, 8);
        }
        if EXTRA[i] > 0 {
            self.put((len - BASE[i]) as u32, EXTRA[i]);
        }
        // Distance 1: code 0, no extra bits.
        self.code(0, 5);
    }
}

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut bits = Bits {
        out: vec![0x78, 0x01],
        acc: 0,
        n: 0,
    };
    // One final block of the fixed codes.
    bits.put(1, 1);
    bits.put(1, 2);
    let mut i = 0;
    while i < data.len() {
        let b = data[i];
        bits.literal(b);
        i += 1;
        let run = data[i..].iter().take(258).take_while(|x| **x == b).count();
        if run >= 3 {
            bits.repeat(run);
            i += run;
        }
    }
    bits.code(0, 7);
    if bits.n > 0 {
        bits.out.push(bits.acc as u8);
    }
    let mut out = bits.out;
    out.extend(adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_crc_and_adler_sums_are_the_standard_ones() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    }

    #[test]
    fn a_run_is_coded_as_a_match_and_the_stream_ends_its_block() {
        // Four zeros: a literal 0 and a match of 3 at distance 1.
        let z = zlib(&[0, 0, 0, 0]);
        assert_eq!(&z[..2], &[0x78, 0x01]);
        assert_eq!(&z[z.len() - 4..], &adler32(&[0, 0, 0, 0]).to_be_bytes());
        // BFINAL 1, BTYPE 01, literal 0 (8 bits), length 3 (code 257: 0000001, 7 bits), distance
        // code 0 (5 bits), end of block (0000000, 7 bits): 30 bits.
        assert_eq!(z.len(), 2 + 4 + 4);
    }
}

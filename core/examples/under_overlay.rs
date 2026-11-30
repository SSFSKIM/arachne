//! Writes, for every stream state of the core's tests and the parity kit
//! (`tests/common/streams.rs`), the frame `render_under_overlay` draws and the one `render`
//! draws, with each pixel's resolve, on one thread and on four, as raw bytes into a directory; a
//! refused frame writes its error. `core/ci/prepared_identity.sh` runs it at two revisions of
//! the core and compares the two directories byte for byte.
//!
//! Usage: `cargo run --release --example under_overlay -- <out-dir>`

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: under_overlay <out-dir>"),
    );
    std::fs::create_dir_all(&out).expect("the output directory");
    let write = |name: String, bytes: &[u8]| {
        std::fs::write(out.join(name), bytes).expect("an output file");
    };
    let (mut drawn, mut refused) = (0, 0);
    for (name, w, h, stream) in common::streams::every_state() {
        for threads in [1, 4] {
            for (what, frame) in [
                ("under", stream.render_under_overlay(w, h, threads)),
                ("whole", stream.render(w, h, threads)),
            ] {
                let stem = format!("{name}-{what}-{threads}");
                match frame {
                    Ok(r) => {
                        write(format!("{stem}.rgba"), &r.rgba);
                        write(format!("{stem}.resolves"), &r.resolves);
                        drawn += 1;
                    }
                    Err(e) => {
                        write(format!("{stem}.err"), format!("{e:?}").as_bytes());
                        refused += 1;
                    }
                }
            }
        }
    }
    println!("under_overlay: {drawn} frames drawn, {refused} refused");
}

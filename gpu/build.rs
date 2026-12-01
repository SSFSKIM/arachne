//! Records the wgpu version this build is locked to (Cargo.lock), the pin's `wgpu` field.

use std::{env, fs, path::Path};

fn main() {
    let lock =
        Path::new(&env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")).join("Cargo.lock");
    println!("cargo::rerun-if-changed={}", lock.display());
    let text =
        fs::read_to_string(&lock).expect("the GPU crate builds from its committed Cargo.lock");
    let versions = locked_versions(&text, "wgpu");
    let [version] = versions.as_slice() else {
        panic!("Cargo.lock must hold exactly one wgpu, found {versions:?}");
    };
    println!("cargo::rustc-env=ARACHNE_GPU_WGPU_VERSION={version}");
    println!("cargo::rustc-env=ARACHNE_GPU_BUILT_AT={}", built_at(&lock));
}

/// The engine revision this build is made from: the `.engine-commit` a container's checkout
/// carries (a `git archive` has no history), else the checkout's `HEAD`, else `unknown`.
fn built_at(lock: &Path) -> String {
    let root = lock.parent().and_then(Path::parent).expect("gpu/ sits in the engine's checkout");
    let file = root.join(".engine-commit");
    println!("cargo::rerun-if-changed={}", file.display());
    if let Ok(commit) = fs::read_to_string(&file) {
        return commit.trim().to_string();
    }
    let git = root.join(".git");
    println!("cargo::rerun-if-changed={}", git.join("HEAD").display());
    println!("cargo::rerun-if-changed={}", git.join("refs").display());
    let git_out = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
    };
    let Some(head) = git_out(&["rev-parse", "HEAD"]) else {
        return "unknown".to_string();
    };
    // A CI run tests a nonce commit (`ci-gate <nonce>`) whose parent is the commit asked for; a
    // shallow checkout still holds that parent's name in the nonce commit's own object.
    let object = git_out(&["cat-file", "-p", "HEAD"]).unwrap_or_default();
    let (header, message) = object.split_once("\n\n").unwrap_or((object.as_str(), ""));
    if message.starts_with("ci-gate ")
        && let Some(parent) = header.lines().find_map(|l| l.strip_prefix("parent "))
    {
        return parent.trim().to_string();
    }
    head.trim().to_string()
}

/// The versions of every package named `name` in a Cargo.lock.
fn locked_versions(lock: &str, name: &str) -> Vec<String> {
    let wanted = format!("name = \"{name}\"");
    let mut lines = lock.lines();
    let mut found = Vec::new();
    while let Some(line) = lines.next() {
        if line == wanted
            && let Some(version) = lines
                .next()
                .and_then(|v| v.strip_prefix("version = \""))
                .and_then(|v| v.strip_suffix('"'))
        {
            found.push(version.to_string());
        }
    }
    found
}

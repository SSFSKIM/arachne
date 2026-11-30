//! The revision the judging program is built from, for its `identity` command: the commit the
//! checkout's HEAD names, and whether tracked files differ from it, both read with git when the
//! program is built. Outside a git checkout the revision is `unknown` and the build is not dirty.
//!
//! The script runs again when HEAD moves (its file, the branch it names, the packed refs), when
//! the index changes, and when the contract or any source compiled into the program changes, so
//! the binary never carries a revision older than the tree it was built from.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    // No optional locks: `status` must not rewrite the index this script watches.
    let out = Command::new("git")
        .arg("--no-optional-locks")
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn git_path(path: &str) -> Option<String> {
    git(&["rev-parse", "--path-format=absolute", "--git-path", path])
}

fn main() {
    let mut watched: Vec<String> = ["HEAD", "index", "packed-refs"]
        .iter()
        .filter_map(|p| git_path(p))
        .collect();
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watched.extend(git_path(&branch));
    }
    watched.extend(
        [
            "../oracle/CONTRACT.md",
            "src",
            "../src",
            "../oracle/src",
            "../oracle/tests/common/judge.rs",
        ]
        .map(String::from),
    );
    for path in &watched {
        println!("cargo:rerun-if-changed={path}");
    }
    let revision = git(&["rev-parse", "HEAD"])
        .filter(|r| r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| "unknown".to_owned());
    let dirty = revision != "unknown"
        && git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    println!("cargo:rustc-env=ARACHNE_ORACLE_JUDGE_REVISION={revision}");
    println!("cargo:rustc-env=ARACHNE_ORACLE_JUDGE_DIRTY={dirty}");
}

//! A directory under the system's temporary directory that goes when its guard drops, also when
//! the test holding it fails: the crate's tests leave nothing behind there (`ci/oracle.sh` checks).
#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// A fresh, empty directory named for this process and `name`, removed with everything in it
/// when the guard drops.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Scratch {
        let dir =
            std::env::temp_dir().join(format!("arachne-oracle-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

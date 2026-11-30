//! The one door to a software adapter, for tests only (no draft and no final is ever drawn on
//! one), for a compositor, for a drawer and for a test's own shaders; and a count of a
//! compositor's working textures. Nothing outside test code calls it.

use crate::compositor::{Compositor, OpenError};
use crate::device::Door;
use crate::drawer::Drawer;

/// A compositor on a software (CPU-type) adapter, such as Mesa's lavapipe. Its `software()` is
/// true. Fails with [`OpenError::NoGpu`] when the machine offers no software adapter.
pub fn software_compositor(width: u32, height: u32) -> Result<Compositor, OpenError> {
    Compositor::open(width, height, Door::Software)
}

/// A drawer on a software (CPU-type) adapter, such as Mesa's lavapipe: the drawer's tests draw on
/// it and on nothing else.
pub fn software_drawer(width: u32, height: u32) -> Result<Drawer, OpenError> {
    Drawer::open_on(Door::Software, width, height)
}

/// The software adapter's device and its queue, the drawer's own on that door, for a test that
/// runs a shader of its own on it.
#[doc(hidden)]
pub fn software_device() -> Result<(wgpu::Device, wgpu::Queue), OpenError> {
    let opened = crate::device::open(Door::Software)?;
    Ok((opened.device, opened.queue))
}

/// The working textures a compositor holds: accumulators and effect scratch, of every level and
/// size of window it keeps them for (an uploaded picture is not one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkingTextures {
    /// Held now.
    pub live: usize,
    /// The most held at once since the compositor opened.
    pub peak: usize,
}

/// How many working textures `compositor` holds now, and has held at most.
pub fn working_textures(compositor: &Compositor) -> WorkingTextures {
    let (live, peak) = compositor.working_textures();
    WorkingTextures { live, peak }
}

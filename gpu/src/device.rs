//! Finding and opening a device: Vulkan only, no window, no surface.
//!
//! A process has one Vulkan instance, and opens one device for each door, which every compositor
//! opened through that door shares; a compositor holds its own textures, pipelines and read-back
//! buffer on it. A Vulkan driver's cost per instance and per device is not ours to bound: on one
//! card's driver, a process that made an instance and a device for each compositor saw the card
//! no more after a few dozen, dropped or kept.
//!
//! That instance and those devices belong to the process that made them. A child forked after it
//! inherits their memory but not the threads that hold the driver's locks, so in a forked process
//! opening a compositor (either door) and listing adapters refuse with [`ForkedProcess`] before
//! they touch either. That guard covers opening and enumeration only: a compositor the child
//! inherited is not safe to draw with or to drop.

use std::fmt;

use crate::compositor::OpenError;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// What an adapter reports about itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    /// `DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `Cpu` (a software adapter) or `Other`.
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub vendor: u32,
    pub device: u32,
}

impl AdapterSummary {
    pub(crate) fn of(info: &wgpu::AdapterInfo) -> Self {
        AdapterSummary {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            vendor: info.vendor,
            device: info.device,
        }
    }
}

impl fmt::Display for AdapterSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "name=\"{}\" backend={} device_type={} vendor=0x{:04x} device=0x{:04x} driver=\"{}\" driver_info=\"{}\"",
            self.name,
            self.backend,
            self.device_type,
            self.vendor,
            self.device,
            self.driver,
            self.driver_info
        )
    }
}

/// The device a compositor draws on, as every GPU result records it: the adapter's name, the
/// backend, the driver version string the adapter reports, and the locked wgpu version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pin {
    pub adapter: String,
    pub backend: String,
    pub driver: String,
    pub wgpu: String,
}

/// No adapter this build may draw on. Lists every adapter it saw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoGpu {
    /// What was wanted: "a GPU" for the ordinary door, "a software adapter" for the testing door.
    pub wanted: &'static str,
    pub seen: Vec<AdapterSummary>,
    /// Why the chosen adapter could not be opened, when one was chosen.
    pub failure: Option<String>,
}

impl fmt::Display for NoGpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.failure {
            Some(failure) => write!(f, "{} could not be opened: {failure}", self.wanted)?,
            None => write!(f, "no {} on Vulkan", self.wanted)?,
        }
        if self.seen.is_empty() {
            write!(f, "; no Vulkan adapter was found")
        } else {
            write!(f, "; adapters seen:")?;
            for adapter in &self.seen {
                write!(f, " [{adapter}]")?;
            }
            Ok(())
        }
    }
}

impl std::error::Error for NoGpu {}

/// A process forked from one that had already used this build's Vulkan: what it inherited is its
/// parent's, and nothing here may use it, or release it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForkedProcess {
    /// The process that first used Vulkan through this build.
    pub owner: u32,
    /// This process.
    pub this: u32,
}

impl fmt::Display for ForkedProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "process {} was forked from process {} after that one first used the GPU build, so its \
             Vulkan state is the parent's and cannot be used here; start GPU work in a process made \
             by spawn or exec, not by fork",
            self.this, self.owner
        )
    }
}

impl std::error::Error for ForkedProcess {}

/// The process that first used Vulkan through this build; 0 before any use.
static OWNER: AtomicU32 = AtomicU32::new(0);

/// Claims `owner` for `this` process if no process has, and refuses a process that is not the one
/// that did.
fn claim(owner: &AtomicU32, this: u32) -> Result<(), ForkedProcess> {
    match owner.compare_exchange(0, this, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => Ok(()),
        Err(first) if first == this => Ok(()),
        Err(first) => Err(ForkedProcess { owner: first, this }),
    }
}

/// Called before anything reaches the instance or a door's device.
fn this_process_owns_vulkan() -> Result<(), ForkedProcess> {
    claim(&OWNER, std::process::id())
}

/// Which adapters a constructor accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Door {
    /// Discrete, integrated or virtual GPUs, in that order of preference.
    Ordinary,
    /// A software (CPU-type) adapter only: the testing door.
    Software,
}

impl Door {
    fn rank(self, device_type: wgpu::DeviceType) -> Option<u8> {
        use wgpu::DeviceType::*;
        match (self, device_type) {
            (Door::Ordinary, DiscreteGpu) => Some(0),
            (Door::Ordinary, IntegratedGpu) => Some(1),
            (Door::Ordinary, VirtualGpu) => Some(2),
            (Door::Software, Cpu) => Some(0),
            _ => None,
        }
    }

    fn wanted(self) -> &'static str {
        match self {
            Door::Ordinary => "GPU (a discrete, integrated or virtual adapter)",
            Door::Software => "software adapter",
        }
    }
}

/// The process's one instance: the Vulkan backend alone, with no display handle. Nothing in the
/// environment chooses another backend or the fallback adapter.
fn instance() -> &'static wgpu::Instance {
    static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        wgpu::Instance::new(descriptor)
    })
}

fn enumerate() -> Vec<wgpu::Adapter> {
    pollster::block_on(instance().enumerate_adapters(wgpu::Backends::VULKAN))
}

/// Every adapter this machine offers on Vulkan, of any device type.
pub fn adapters() -> Result<Vec<AdapterSummary>, ForkedProcess> {
    this_process_owns_vulkan()?;
    Ok(enumerate()
        .iter()
        .map(|adapter| AdapterSummary::of(&adapter.get_info()))
        .collect())
}

/// An opened device and the adapter it is on, shared by every compositor and drawer of one door.
#[derive(Clone)]
pub(crate) struct Opened {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    /// The limits the device was opened with.
    pub limits: wgpu::Limits,
    /// What the adapter itself offers: its features, its limits, and its downlevel capabilities
    /// (what a backend below WebGPU's baseline can do: fragment-stage stores among them).
    pub adapter_features: wgpu::Features,
    pub adapter_limits: wgpu::Limits,
    pub downlevel: wgpu::DownlevelCapabilities,
    /// The drawer's pipelines on this device, made once by the first drawer and shared by the
    /// rest; a lost device takes them with it.
    pub drawer: Arc<OnceLock<Arc<crate::drawer::Pipelines>>>,
    /// Set when the device is lost: the next open opens another.
    lost: Arc<AtomicBool>,
}

impl Door {
    /// The device this door has opened in this process, if any.
    fn opened(self) -> &'static Mutex<Option<Opened>> {
        static ORDINARY: Mutex<Option<Opened>> = Mutex::new(None);
        static SOFTWARE: Mutex<Option<Opened>> = Mutex::new(None);
        match self {
            Door::Ordinary => &ORDINARY,
            Door::Software => &SOFTWARE,
        }
    }
}

/// The device of the most preferred adapter the door accepts: the one this door opened earlier in
/// the process, unless it was lost, and otherwise a new one, kept for the next open.
pub(crate) fn open(door: Door) -> Result<Opened, OpenError> {
    this_process_owns_vulkan()?;
    Ok(open_in(door.opened(), door)?)
}

/// [`open`] with the device kept in `slot`.
fn open_in(slot: &Mutex<Option<Opened>>, door: Door) -> Result<Opened, NoGpu> {
    let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(held) = slot.as_ref()
        && !held.lost.load(Ordering::Acquire)
    {
        return Ok(held.clone());
    }
    let fresh = request(door)?;
    *slot = Some(fresh.clone());
    Ok(fresh)
}

/// Opens a new device on the most preferred adapter the door accepts.
fn request(door: Door) -> Result<Opened, NoGpu> {
    request_with(door, wgpu::Features::empty())
}

/// A device of its own on the adapter the ordinary door's choice would be, opened as [`open`]
/// opens one (the same limits) but with the timestamp queries the adapter offers, for a
/// measurement that times a drawer's passes on the GPU, and the vertex stage's storage writes it
/// offers, for a probe that counts what a vertex stage made (`bench` only, never a drawer's
/// ordinary device; neither is in WebGPU's core): kept for the process, as [`open`] keeps its
/// device.
#[cfg(feature = "bench")]
pub(crate) fn open_timed(door: Door) -> Result<Opened, OpenError> {
    static ORDINARY: Mutex<Option<Opened>> = Mutex::new(None);
    static SOFTWARE: Mutex<Option<Opened>> = Mutex::new(None);
    this_process_owns_vulkan()?;
    let slot = match door {
        Door::Ordinary => &ORDINARY,
        Door::Software => &SOFTWARE,
    };
    let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(held) = slot.as_ref()
        && !held.lost.load(Ordering::Acquire)
    {
        return Ok(held.clone());
    }
    let fresh = request_with(
        door,
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::VERTEX_WRITABLE_STORAGE,
    )?;
    *slot = Some(fresh.clone());
    Ok(fresh)
}

/// [`request`], asking for those of `wanted` the adapter offers.
fn request_with(door: Door, wanted: wgpu::Features) -> Result<Opened, NoGpu> {
    let all = enumerate();
    let seen: Vec<AdapterSummary> = all
        .iter()
        .map(|adapter| AdapterSummary::of(&adapter.get_info()))
        .collect();
    let chosen = all
        .into_iter()
        .filter_map(|adapter| {
            door.rank(adapter.get_info().device_type)
                .map(|rank| (rank, adapter))
        })
        .min_by_key(|(rank, _)| *rank);
    let Some((_, adapter)) = chosen else {
        return Err(NoGpu {
            wanted: door.wanted(),
            seen,
            failure: None,
        });
    };
    // WebGPU's own default limits, which every WebGPU device guarantees (the drawer's fragment
    // stage reads seven storage buffers, above the downlevel request's four), where the adapter
    // offers them, else the downlevel request the compositor has always made (a drawer then
    // refuses the device by name). Either way with one exception: the texture sides the adapter
    // itself allows, which the compositor's frames have always been allowed (`using_resolution`);
    // the drawer draws no frame past WebGPU's 8192.
    let webgpu = wgpu::Limits::defaults().using_resolution(adapter.limits());
    let limits = if webgpu.check_limits(&adapter.limits()) {
        webgpu
    } else {
        wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits())
    };
    let requested = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("arachne-gpu"),
        required_features: wanted & adapter.features(),
        required_limits: limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }));
    match requested {
        Ok((device, queue)) => {
            let lost = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&lost);
            device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::Release));
            Ok(Opened {
                device,
                queue,
                info: adapter.get_info(),
                limits,
                adapter_features: adapter.features(),
                adapter_limits: adapter.limits(),
                downlevel: adapter.get_downlevel_capabilities(),
                drawer: Arc::new(OnceLock::new()),
                lost,
            })
        }
        Err(err) => Err(NoGpu {
            wanted: door.wanted(),
            seen,
            failure: Some(err.to_string()),
        }),
    }
}

/// A device of its own on the adapter `door` opens, for a measurement that needs a feature outside
/// WebGPU's core (`bench` only, never a drawer's or a compositor's device): the adapter's own
/// limits, and of `wanted` what the adapter offers. Returns the device, its queue, the adapter's
/// summary and the features granted.
#[cfg(any(test, feature = "bench"))]
pub(crate) fn bench_device(
    door: Door,
    wanted: wgpu::Features,
) -> Result<(wgpu::Device, wgpu::Queue, AdapterSummary, wgpu::Features), String> {
    this_process_owns_vulkan().map_err(|e| e.to_string())?;
    let adapter = enumerate()
        .into_iter()
        .filter_map(|adapter| {
            door.rank(adapter.get_info().device_type)
                .map(|rank| (rank, adapter))
        })
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, adapter)| adapter)
        .ok_or_else(|| format!("no {} for the bench device", door.wanted()))?;
    let granted = wanted & adapter.features();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("arachne-gpu bench"),
        required_features: granted,
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| e.to_string())?;
    Ok((
        device,
        queue,
        AdapterSummary::of(&adapter.get_info()),
        granted,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_process_to_use_vulkan_owns_it_and_a_fork_of_it_is_refused() {
        let owner = AtomicU32::new(0);
        assert_eq!(claim(&owner, 41), Ok(()));
        assert_eq!(claim(&owner, 41), Ok(()));
        let refused = claim(&owner, 42).unwrap_err();
        assert_eq!(
            refused,
            ForkedProcess {
                owner: 41,
                this: 42
            }
        );
        let message = refused.to_string();
        assert!(
            message.contains("spawn") && message.contains("exec"),
            "{message}"
        );
        // A refusal changes nothing: the owner stays the first process.
        assert_eq!(owner.load(Ordering::Acquire), 41);
    }

    /// The cache's transition on a loss, checked on the software door (lavapipe, which every
    /// machine the probes run on carries) in a slot of this test's own, apart from the process's,
    /// so destroying its device disturbs no other test. The loss arrives the way a driver's would:
    /// through the device-lost callback, which wgpu delivers at the first poll after `destroy`.
    /// No frame is drawn here: drawing tests go through the launch mode's fixture.
    #[test]
    fn a_lost_device_is_replaced_at_the_next_open_and_the_replacement_is_kept() {
        static SLOT: Mutex<Option<Opened>> = Mutex::new(None);
        let first = open_in(&SLOT, Door::Software).expect("a software adapter");
        let again = open_in(&SLOT, Door::Software).unwrap();
        assert!(
            Arc::ptr_eq(&first.lost, &again.lost),
            "an open while it lives reuses it"
        );
        first.device.destroy();
        // The poll's own answer on a destroyed device is not what is tested; the callback is.
        let _ = first.device.poll(wgpu::PollType::Poll);
        assert!(
            first.lost.load(Ordering::Acquire),
            "destroy delivers the loss"
        );
        let second = open_in(&SLOT, Door::Software).unwrap();
        assert!(
            !Arc::ptr_eq(&first.lost, &second.lost),
            "a lost device is replaced"
        );
        assert!(
            !second.lost.load(Ordering::Acquire),
            "the replacement is a live device"
        );
        let third = open_in(&SLOT, Door::Software).unwrap();
        assert!(
            Arc::ptr_eq(&second.lost, &third.lost),
            "the replacement is kept"
        );
    }
}

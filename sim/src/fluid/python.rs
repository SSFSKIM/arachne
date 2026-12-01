//! The fluid's binding, `arachne_sim._sim.Fluid`, which the `arachne_sim` package extends.
//!
//! As a world's, every number arrives in the stored type (a `numpy.float32` or a float32 array).
//! A bake's rows leave as two `bytes` objects made at their final size and filled in place, with
//! the interpreter's lock released while the fluid computes.

use std::sync::{Mutex, MutexGuard, TryLockError};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::{Fluid, Region, Settings, Side, Spec, UNITS};
use crate::python::{float, floats, value_error};
use crate::spec::{Error, ShapeKind};

const SIDES: [&str; 4] = ["left", "right", "bottom", "top"];

fn earlier() -> PyErr {
    PyRuntimeError::new_err("the fluid failed in an earlier call")
}

fn wrong(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// One side: `("wall",)` or `("wall", speed)`, `("slip",)`, `("inflow", speed)` or
/// `("inflow", speed, bands)` (`bands` flat or one `[low, high, value]` a row), `("outflow",)`.
fn side(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Side> {
    let refused = || {
        wrong(format!(
            "The {name} side is (\"wall\",), (\"wall\", speed), (\"slip\",), (\"inflow\", speed), \
             (\"inflow\", speed, bands) or (\"outflow\",), not {value}."
        ))
    };
    let len = value.len().map_err(|_| refused())?;
    let kind: String = value.get_item(0)?.extract().map_err(|_| refused())?;
    let item = |n: usize| value.get_item(n);
    Ok(match (kind.as_str(), len) {
        ("wall", 1) => Side::Wall { speed: 0.0 },
        ("wall", 2) => Side::Wall {
            speed: float(&item(1)?, "A wall's speed")?,
        },
        ("slip", 1) => Side::Slip,
        ("inflow", 2 | 3) => {
            let speed = float(&item(1)?, "An inflow's speed")?;
            let bands = if len == 3 {
                floats(&item(2)?, "An inflow's dye bands")?
            } else {
                Vec::new()
            };
            if !bands.len().is_multiple_of(3) {
                return Err(wrong(format!(
                    "An inflow's dye bands are [low, high, value] each, not {} numbers.",
                    bands.len()
                )));
            }
            Side::Inflow {
                speed,
                dye: bands
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|b| [b[0], b[1], b[2]])
                    .collect(),
            }
        }
        ("outflow", 1) => Side::Outflow,
        _ => return Err(refused()),
    })
}

/// A shape where it is: `(kind, size, position, angle)`, `kind` and `size` as a world's shape
/// takes them (``"ball"``: its radius; ``"cuboid"``: its half extents; ``"capsule"``: its half
/// height along local y, then its radius; ``"convex_hull"``: its points, flat or one per row),
/// `position` its centre in the region's coordinates and `angle` its turn in radians.
fn region(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Region> {
    let kind: String = value.get_item(0)?.extract()?;
    let size = floats(&value.get_item(1)?, &format!("{what}'s size"))?;
    let kind = match (kind.as_str(), size.len()) {
        ("ball", 1) => ShapeKind::Ball { radius: size[0] },
        ("cuboid", _) => ShapeKind::Cuboid { half_extents: size },
        ("capsule", 2) => ShapeKind::Capsule {
            half_height: size[0],
            radius: size[1],
        },
        ("convex_hull", _) => ShapeKind::ConvexHull { points: size },
        _ => {
            return Err(wrong(format!(
                "{what} is a \"ball\" (its radius), a \"cuboid\" (its half extents), a \
                 \"capsule\" (its half height, then its radius) or a \"convex_hull\" (its \
                 points), not {kind:?} of {} numbers.",
                size.len()
            )));
        }
    };
    let position = floats(&value.get_item(2)?, &format!("{what}'s position"))?;
    let position: [f32; 2] = position.try_into().map_err(|p: Vec<f32>| {
        wrong(format!(
            "{what}'s position takes 2 numbers, not {}.",
            p.len()
        ))
    })?;
    let angle = float(&value.get_item(3)?, &format!("{what}'s angle"))?;
    Ok(Region {
        kind,
        position,
        angle,
    })
}

#[pyclass(name = "Fluid", module = "arachne_sim", subclass)]
pub(crate) struct PyFluid {
    inner: Mutex<Fluid>,
    cells: (usize, usize),
}

impl PyFluid {
    /// The fluid, locked. While a bake holds it, the wait is spent with the interpreter's lock
    /// released, so that other threads run meanwhile and the bake can take that lock back.
    fn fluid(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, Fluid>> {
        loop {
            match self.inner.try_lock() {
                Ok(fluid) => return Ok(fluid),
                Err(TryLockError::Poisoned(_)) => return Err(earlier()),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.inner.lock())),
            }
        }
    }

    /// Runs `f` on the fluid with the interpreter's lock released.
    fn detached<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Fluid) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        py.detach(|| match self.inner.lock() {
            Ok(mut fluid) => f(&mut fluid).map_err(Some),
            Err(_) => Err(None),
        })
        .map_err(|err| err.map_or_else(earlier, value_error))
    }
}

#[pymethods]
impl PyFluid {
    /// A fluid of ``cells`` (``nx, ny``) square cells of side ``cell``, its lower left corner
    /// at ``origin``. ``viscosity`` is the kinematic viscosity; ``speed`` and ``length`` are
    /// the reference speed and length its Reynolds number is read from; a flow faster than
    /// ``speed_limit`` is found. ``sides`` are the left, right, bottom and top, each
    /// ``("wall",)``, ``("wall", speed)``, ``("slip",)``, ``("inflow", speed[, bands])`` or
    /// ``("outflow",)``. ``obstacles`` are shapes ``(kind, size, position, angle)``; ``dye`` is
    /// shapes with a value, ``(kind, size, position, angle, value)``, painted in order.
    /// ``velocity`` is a start in motion on the faces, ``(us, vs)``; ``lead`` is the ticks run
    /// before row 0.
    #[new]
    #[pyo3(signature = (
        *, cells, cell, origin, viscosity, speed, length, speed_limit, sides, obstacles=None,
        dye=None, velocity=None, lead=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        cells: (u32, u32),
        cell: &Bound<'_, PyAny>,
        origin: &Bound<'_, PyAny>,
        viscosity: &Bound<'_, PyAny>,
        speed: &Bound<'_, PyAny>,
        length: &Bound<'_, PyAny>,
        speed_limit: &Bound<'_, PyAny>,
        sides: &Bound<'_, PyAny>,
        obstacles: Option<&Bound<'_, PyAny>>,
        dye: Option<&Bound<'_, PyAny>>,
        velocity: Option<&Bound<'_, PyAny>>,
        lead: u32,
    ) -> PyResult<Self> {
        let origin: [f32; 2] =
            floats(origin, "A fluid's origin")?
                .try_into()
                .map_err(|o: Vec<f32>| {
                    wrong(format!(
                        "A fluid's origin takes 2 numbers, not {}.",
                        o.len()
                    ))
                })?;
        let given = sides.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        if given.len() != SIDES.len() {
            return Err(wrong(format!(
                "A fluid has four sides (left, right, bottom, top), not {}.",
                given.len()
            )));
        }
        let mut parsed = Vec::with_capacity(SIDES.len());
        for (item, name) in given.iter().zip(SIDES) {
            parsed.push(side(item, name)?);
        }
        let sides: [Side; 4] = parsed.try_into().expect("four sides");
        let mut shapes = Vec::new();
        if let Some(obstacles) = obstacles {
            for (n, item) in obstacles.try_iter()?.enumerate() {
                shapes.push(region(&item?, &format!("Obstacle {n}"))?);
            }
        }
        let mut painted = Vec::new();
        if let Some(dye) = dye {
            for (n, item) in dye.try_iter()?.enumerate() {
                let item = item?;
                let what = format!("Dye region {n}");
                painted.push((
                    region(&item, &what)?,
                    float(&item.get_item(4)?, &format!("{what}'s value"))?,
                ));
            }
        }
        let velocity = match velocity {
            Some(pair) => Some((
                floats(&pair.get_item(0)?, "A start in motion's x velocities")?,
                floats(&pair.get_item(1)?, "A start in motion's y velocities")?,
            )),
            None => None,
        };
        let spec = Spec {
            cells: [cells.0, cells.1],
            cell: float(cell, "A fluid's cell")?,
            origin,
            viscosity: float(viscosity, "A fluid's viscosity")?,
            speed: float(speed, "A fluid's speed")?,
            length: float(length, "A fluid's length")?,
            speed_limit: float(speed_limit, "A fluid's speed limit")?,
            sides,
            obstacles: shapes,
            dye: painted,
            velocity,
            lead,
            settings: Settings::default(),
        };
        let fluid = Fluid::new(spec).map_err(value_error)?;
        let [nx, ny] = fluid.cells();
        Ok(PyFluid {
            inner: Mutex::new(fluid),
            cells: (nx, ny),
        })
    }

    /// The cell counts, ``(nx, ny)``.
    #[getter]
    fn cells(&self) -> (usize, usize) {
        self.cells
    }

    /// The steps a tick takes, from the declaration alone.
    #[getter]
    fn substeps(&self, py: Python<'_>) -> PyResult<u32> {
        Ok(self.fluid(py)?.substeps())
    }

    /// The ticks run before row 0.
    #[getter]
    fn lead(&self, py: Python<'_>) -> PyResult<u32> {
        Ok(self.fluid(py)?.lead())
    }

    /// The ticks run since the declaration.
    #[getter]
    fn ticks(&self, py: Python<'_>) -> PyResult<u64> {
        Ok(self.fluid(py)?.ticks())
    }

    /// Runs the lead, then ``rows`` rows; returns the ``velocity`` rows (``[rows, nx, ny, 2]``)
    /// and the ``dye`` rows (``[rows, nx, ny]``) as little-endian float32 bytes, each made at its
    /// final size and filled in place, the interpreter's lock released meanwhile. A fluid bakes
    /// once.
    fn bake<'py>(
        &self,
        py: Python<'py>,
        rows: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        self.fluid(py)?.can_bake(rows).map_err(value_error)?;
        let n = self.cells.0 * self.cells.1;
        let size = |width: usize| {
            rows.checked_mul(n * width * 4)
                .ok_or_else(|| wrong(format!("{rows} rows are more than memory can hold.")))
        };
        let (velocity_len, dye_len) = (size(2)?, size(1)?);
        let mut dye = None;
        let velocity = PyBytes::new_with(py, velocity_len, |v| {
            let made = PyBytes::new_with(py, dye_len, |d| {
                self.detached(py, |fluid| fluid.bake_bytes(rows, v, d))
            })?;
            dye = Some(made);
            Ok(())
        })?;
        let dye = dye.expect("the dye's bytes are made inside the velocity's");
        Ok((velocity, dye))
    }

    /// Bakes ``rows`` rows and returns the canonical bytes of the bake content they make, this
    /// build's (channels ``dye`` and ``velocity``).
    fn content_bytes<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<Bound<'py, PyBytes>> {
        let data = self.detached(py, |fluid| fluid.content_bytes(rows))?;
        Ok(PyBytes::new(py, &data))
    }

    /// Bakes ``rows`` rows and returns its flow bytes, which hold no identity: for ``dye`` then
    /// ``velocity``, its name, its row's shape and its values.
    fn flow_bytes<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<Bound<'py, PyBytes>> {
        let data = self.detached(py, |fluid| fluid.flow_bytes(rows))?;
        Ok(PyBytes::new(py, &data))
    }

    /// What was found, as little-endian uint32 bytes (``row, kind, lead, 0``), and its count.
    fn _findings<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let fluid = self.fluid(py)?;
        let found = fluid.findings();
        let data: Vec<u8> = found
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        Ok((PyBytes::new(py, &data), found.len()))
    }

    /// The value of each finding, as little-endian float32 bytes.
    fn _finding_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data: Vec<u8> = self
            .fluid(py)?
            .finding_values()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        Ok(PyBytes::new(py, &data))
    }

    /// The units of the ``velocity`` and ``dye`` channels.
    fn units(&self) -> (&'static str, &'static str) {
        UNITS
    }

    /// The declaration bytes: everything the fluid was given, in a fixed order.
    fn declaration_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.fluid(py)?.declaration_bytes()))
    }

    /// What computes its rows: producer, producer version, solver, solver version, integrator,
    /// build, and the features that change numbers.
    #[allow(clippy::type_complexity)]
    fn identity(
        &self,
        py: Python<'_>,
    ) -> PyResult<(String, String, String, String, String, String, Vec<String>)> {
        let id = self.fluid(py)?.identity();
        Ok((
            id.producer,
            id.producer_version,
            id.solver,
            id.solver_version,
            id.integrator,
            id.build,
            id.features,
        ))
    }
}

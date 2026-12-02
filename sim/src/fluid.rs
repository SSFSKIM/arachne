//! A small incompressible flow in the plane, stepped on the crate's clock of 60 ticks a second.
//!
//! The region is a rectangle of `nx` by `ny` square cells. The state is staggered: the x velocity
//! on the cells' vertical faces, the y velocity on their horizontal faces, the pressure and the
//! dye at their centres, all in the stored type (`f32`). Sums the checks read are taken in `f64`.
//!
//! A tick is a number of equal steps fixed by the declaration alone ([`substeps`]). Each step
//! advects the momentum in flux form, with a third-order upwind-biased face value and no
//! limiter, and diffuses it by the centred second difference; advances it by the two-step
//! Adams-Bashforth form; sets the sides' values; removes the divergence by a fixed number of
//! multigrid cycles; and moves the dye as limited fluxes through the faces with the projected
//! velocities, so that what leaves one cell enters its neighbour; each face's flux is limited
//! along its axis and then by the cell it leaves, which keeps every cell within the values it
//! can be brought.
//!
//! No convergence test runs in the stepping path: a tick's work depends on the declaration
//! alone, and what it leaves is measured ([`Fluid::divergence`]) and reported.
//!
//! A fluid keeps no rows. [`Fluid::bake`] runs its lead and writes its rows into buffers it is
//! handed: row `r` is the state `lead + r` ticks after the declaration, each cell's velocity
//! (the mean of its faces) and dye at its centre, `i` along x. What it found as it ran is beside
//! the rows ([`Fluid::findings`]), never in them. Everything it was given is its declaration
//! bytes; what two builds or two systems compare is its flow bytes, which hold no identity.

#![allow(clippy::needless_range_loop)]

#[cfg(feature = "python")]
pub(crate) mod python;

// The dye's limit in the plane, on a stencil whose faces' limits alone leave the bounds.
#[cfg(test)]
mod dye_limit;

use crate::encode::{CONTENT_LAYOUT, Identity, Writer};
use crate::spec::{Error, ShapeKind, error};

/// The most cells a fluid may have (provisional until it is read on the production CPU class).
pub const CELL_LIMIT: usize = 65_536;
/// The most steps a tick may take.
pub const MAX_SUBSTEPS: u32 = 32;
/// The version of a fluid's declaration bytes, its own, apart from a world's.
pub const DECLARATION_LAYOUT: u32 = 2;
/// The fraction of a cell the speed limit may cross in a step (the substep rule's first term),
/// under the 0.41 the scheme holds for a flow at 45 degrees ([`substeps`]).
pub const CFL: f32 = 0.4;
/// The largest `viscosity * step / cell^2` (its second term), under the time scheme's 1/8.
pub const DIFF: f32 = 0.1;
/// Multigrid cycles of the projection a step.
pub const CYCLES: u32 = 2;
/// The largest divergence a tick may leave, as `max |div| * cell / speed`, before it is found.
pub const DIV_TOL: f32 = 2e-4;
/// The ticks a start from rest takes to bring its sides' motions up to their declared speeds
/// (a half-cosine over the lead's first ticks, never past it).
pub const START_RAMP: u32 = 15;
/// The units of the rows: the velocity's and the dye's.
pub const UNITS: (&str, &str) = ("u/s", "1");
/// The toolchain, target and target features this crate was compiled with (build.rs).
const BUILD: &str = env!("ARACHNE_SIM_BUILD");
/// The one quiet NaN every number of a row is stored as once the state is not finite.
const NAN: f32 = f32::from_bits(0x7fc0_0000);
/// Multigrid cycles of the projection a start in motion is given before its first row.
const INITIAL_CYCLES: u32 = 10;
/// Gauss-Seidel sweeps before and after each coarse correction.
const PRE: usize = 2;
const POST: usize = 2;
/// Ghost layers around the state arrays: the face value's stencil reaches two cells.
const G: usize = 2;
const NONE: u32 = u32::MAX;
const LEFT: usize = 0;
const RIGHT: usize = 1;
const BOTTOM: usize = 2;
const TOP: usize = 3;
const SIDE_NAMES: [&str; 4] = ["left", "right", "bottom", "top"];

/// What a fluid's tick can find, as the kinds of its findings ([`Fluid::findings`]); apart
/// from a world's kinds.
pub mod finding {
    /// A number of the state is not finite.
    pub const FLOW_NON_FINITE: u32 = 16;
    /// The speed at a tick is above what the scheme holds: a cell's centre faster than the
    /// declared speed limit ([`Fluid::max_speed`]), or a cell whose outflows together cross
    /// more than the whole cell in a step (the value then their speeds' sum).
    pub const FLOW_SPEED: u32 = 17;
    /// The divergence left at a tick is above the tolerance.
    pub const FLOW_DIVERGENCE: u32 = 18;
}

/// One side of the region.
#[derive(Clone, Debug, PartialEq)]
pub enum Side {
    /// No flow through, no slip along; `speed` moves the wall along itself (along +y on the left
    /// and right sides, along +x on the bottom and top).
    Wall { speed: f32 },
    /// No flow through, free along.
    Slip,
    /// Fluid enters at `speed` across the whole side, carrying dye: each band `[low, high,
    /// value]` gives the dye entering where the face's centre is in `[low, high)` (along the
    /// side, in the region's coordinates), a concentration from 0 up; a later band wins;
    /// elsewhere 0.
    Inflow { speed: f32, dye: Vec<[f32; 3]> },
    /// Fluid leaves: each face carries out what reaches it, then one velocity, the same on every
    /// outflow face of a connected set of cells, is added so that the set's outflow equals its
    /// inflow. A face that draws fluid back in brings dye 0.
    Outflow,
}

/// A shape at a position in the region's coordinates, turned by `angle` (radians).
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub kind: ShapeKind,
    pub position: [f32; 2],
    pub angle: f32,
}

/// The scheme's settings: the two constants of the substep rule, the pressure's work and the
/// tolerance. They are in the declaration bytes; a scene's fluid takes the defaults, and a test
/// may pull a lever.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The fraction of a cell the speed limit may cross in a step, were there no viscosity.
    pub cfl: f32,
    /// The largest `viscosity * step / cell^2`, were there no flow.
    pub diff: f32,
    /// Multigrid cycles a step.
    pub cycles: u32,
    /// The largest divergence a tick may leave, as `max |div| * cell / speed`.
    pub tolerance: f32,
    /// The ticks of a start from rest's ramp; 0 for none.
    pub ramp: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            cfl: CFL,
            diff: DIFF,
            cycles: CYCLES,
            tolerance: DIV_TOL,
            ramp: START_RAMP,
        }
    }
}

/// What a fluid is given, each number in the stored type.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    /// Cells along x and along y.
    pub cells: [u32; 2],
    /// A cell's side.
    pub cell: f32,
    /// The region's lower left corner.
    pub origin: [f32; 2],
    /// The kinematic viscosity.
    pub viscosity: f32,
    /// The reference speed and length the Reynolds number is read from.
    pub speed: f32,
    pub length: f32,
    /// The speed the substep count is chosen for; a flow faster than it is found.
    pub speed_limit: f32,
    /// Left, right, bottom, top.
    pub sides: [Side; 4],
    pub obstacles: Vec<Region>,
    /// Dye at the start: each region's cells take its value, a concentration from 0 up; a later
    /// region wins.
    pub dye: Vec<(Region, f32)>,
    /// A start in motion, on the faces: the x velocities `(nx + 1) * ny`, at `i * ny + j`, and
    /// the y velocities `nx * (ny + 1)`, at `i * (ny + 1) + j`.
    pub velocity: Option<(Vec<f32>, Vec<f32>)>,
    /// Ticks run before row 0.
    pub lead: u32,
    pub settings: Settings,
}

/// The steps a tick takes: `max(1, ceil((speed_limit / (cfl cell) + viscosity / (diff cell^2))
/// / 60))`.
///
/// The two-step Adams-Bashforth form with the third-order upwind face value is stable only
/// inside a bound on the speed's Courant number (`speed * step / cell`) that depends on the
/// flow's direction: 0.58 along an axis, and for a flow at 45 degrees 0.41 (0.29 per axis), past
/// which a mode about four cells long along each axis grows. The two terms are added, not
/// compared: the fastest decaying mode, at two cells' wavelength, is where the upwind bias (4/3
/// of a step's cell crossing per axis) and the diffusion (8 `viscosity * step / cell^2` in the
/// plane) add on the negative real axis, where the form holds only to -1. With `cfl` 0.4 and
/// `diff` at most 1/8 every direction and every share of the two terms stays inside, for any
/// flow up to the speed limit (`tests/fluid.rs` evaluates the scheme's amplification at the
/// rule's edge).
pub fn substeps(spec: &Spec) -> Result<u32, Error> {
    let h = spec.cell as f64;
    let cfl = spec.settings.cfl as f64;
    let diff = spec.settings.diff as f64;
    let advect = spec.speed_limit as f64 / (cfl * h);
    let diffuse = spec.viscosity as f64 / (diff * h * h);
    let n = ((advect + diffuse) / 60.0).ceil().max(1.0);
    if n > MAX_SUBSTEPS as f64 {
        let (cell, nu, limit) = (spec.cell, spec.viscosity, spec.speed_limit);
        return error(format!(
            "a fluid of cell {cell}, viscosity {nu} and speed limit {limit} needs {n} steps a \
             tick, more than {MAX_SUBSTEPS}: declare a larger cell, a lower speed limit or a \
             lower viscosity"
        ));
    }
    Ok(n as u32)
}

/// A connected set of fluid cells, and what crosses its sides.
struct Set {
    cells: usize,
    /// The sum of its inflow faces' speeds.
    inflow: f64,
    outflow: Vec<Face>,
}

/// A face on a side of the region.
#[derive(Clone, Copy)]
struct Face {
    /// The x velocities (left, right) or the y velocities (bottom, top).
    vertical: bool,
    index: usize,
    /// +1 where a positive velocity leaves the region, -1 where it enters.
    outward: f32,
}

/// One level of the pressure's multigrid, with one ghost layer.
struct Level {
    nx: usize,
    ny: usize,
    w: usize,
    /// Each x face's weight, at the cell to its right: 0 closed, 1 open (the finest level).
    wx: Vec<f32>,
    /// Each y face's weight, at the cell above it.
    wy: Vec<f32>,
    diag: Vec<f32>,
    inv: Vec<f32>,
    x: Vec<f32>,
    rhs: Vec<f32>,
    res: Vec<f32>,
}

impl Level {
    fn empty(nx: usize, ny: usize) -> Level {
        let w = nx + 2;
        let len = w * (ny + 2);
        Level {
            nx,
            ny,
            w,
            wx: vec![0.0; len],
            wy: vec![0.0; len],
            diag: vec![0.0; len],
            inv: vec![0.0; len],
            x: vec![0.0; len],
            rhs: vec![0.0; len],
            res: vec![0.0; len],
        }
    }

    fn at(&self, i: usize, j: usize) -> usize {
        (j + 1) * self.w + i + 1
    }

    fn finish(&mut self) {
        let w = self.w;
        for j in 0..self.ny {
            for i in 0..self.nx {
                let k = self.at(i, j);
                let d = self.wx[k] + self.wx[k + 1] + self.wy[k] + self.wy[k + w];
                self.diag[k] = d;
                self.inv[k] = if d > 0.0 { 1.0 / d } else { 0.0 };
            }
        }
    }

    /// The next coarser level: a cell for each two by two, a face's weight the mean of the two
    /// it covers.
    fn coarsen(&self) -> Level {
        let mut c = Level::empty(self.nx.div_ceil(2), self.ny.div_ceil(2));
        for j in 0..c.ny {
            for i in 0..=c.nx {
                let fi = 2 * i;
                let mut s = 0.0;
                if fi <= self.nx {
                    for fj in [2 * j, 2 * j + 1] {
                        if fj < self.ny {
                            s += self.wx[self.at(fi, fj)];
                        }
                    }
                }
                let k = c.at(i, j);
                c.wx[k] = 0.5 * s;
            }
        }
        for j in 0..=c.ny {
            for i in 0..c.nx {
                let fj = 2 * j;
                let mut s = 0.0;
                if fj <= self.ny {
                    for fi in [2 * i, 2 * i + 1] {
                        if fi < self.nx {
                            s += self.wy[self.at(fi, fj)];
                        }
                    }
                }
                let k = c.at(i, j);
                c.wy[k] = 0.5 * s;
            }
        }
        c.finish();
        c
    }

    /// Red-black Gauss-Seidel sweeps of `sum w (x_nb - x) = rhs`.
    fn smooth(&mut self, sweeps: usize) {
        let w = self.w;
        for _ in 0..sweeps {
            for color in 0..2 {
                for j in 0..self.ny {
                    let mut i = (j + color) % 2;
                    while i < self.nx {
                        let k = (j + 1) * w + i + 1;
                        let s = self.wx[k] * self.x[k - 1]
                            + self.wx[k + 1] * self.x[k + 1]
                            + self.wy[k] * self.x[k - w]
                            + self.wy[k + w] * self.x[k + w];
                        self.x[k] = (s - self.rhs[k]) * self.inv[k];
                        i += 2;
                    }
                }
            }
        }
    }

    fn residual(&mut self) {
        let w = self.w;
        for j in 0..self.ny {
            for i in 0..self.nx {
                let k = (j + 1) * w + i + 1;
                let s = self.wx[k] * (self.x[k - 1] - self.x[k])
                    + self.wx[k + 1] * (self.x[k + 1] - self.x[k])
                    + self.wy[k] * (self.x[k - w] - self.x[k])
                    + self.wy[k + w] * (self.x[k + w] - self.x[k]);
                self.res[k] = self.rhs[k] - s;
            }
        }
    }

    /// The largest residual, after [`Level::residual`].
    fn largest_residual(&self) -> f32 {
        let mut top = 0.0f32;
        for j in 0..self.ny {
            for i in 0..self.nx {
                top = top.max(self.res[self.at(i, j)].abs());
            }
        }
        top
    }
}

/// The residual of `fine` summed into each coarse cell's right-hand side; the coarse guess 0.
fn restrict(fine: &Level, coarse: &mut Level) {
    for cj in 0..coarse.ny {
        for ci in 0..coarse.nx {
            let mut s = 0.0;
            for fj in [2 * cj, 2 * cj + 1] {
                for fi in [2 * ci, 2 * ci + 1] {
                    if fi < fine.nx && fj < fine.ny {
                        s += fine.res[fine.at(fi, fj)];
                    }
                }
            }
            let k = coarse.at(ci, cj);
            coarse.rhs[k] = s;
            coarse.x[k] = 0.0;
        }
    }
}

/// The coarse correction added to `fine`, bilinear from the four nearest coarse cells that
/// are joined to the nearest by an open face.
fn prolong(coarse: &Level, fine: &mut Level) {
    let cw = coarse.w;
    for j in 0..fine.ny {
        for i in 0..fine.nx {
            let k = fine.at(i, j);
            if fine.diag[k] <= 0.0 {
                continue;
            }
            let kc = coarse.at(i / 2, j / 2);
            let left = i.is_multiple_of(2);
            let below = j.is_multiple_of(2);
            // The x neighbour and the face to it; the y neighbour and the face to it.
            let (kx, fx) = if left { (kc - 1, kc) } else { (kc + 1, kc + 1) };
            let (ky, fy) = if below {
                (kc - cw, kc)
            } else {
                (kc + cw, kc + cw)
            };
            let kd = if below { kx - cw } else { kx + cw };
            let x_open = coarse.wx[fx] > 0.0;
            let y_open = coarse.wy[fy] > 0.0;
            let mut sum = 9.0 * coarse.x[kc];
            let mut weight = 9.0;
            if x_open {
                sum += 3.0 * coarse.x[kx];
                weight += 3.0;
            }
            if y_open {
                sum += 3.0 * coarse.x[ky];
                weight += 3.0;
            }
            let via_x = x_open && coarse.wy[if below { kx } else { kx + cw }] > 0.0;
            let via_y = y_open && coarse.wx[if left { ky } else { ky + 1 }] > 0.0;
            if via_x || via_y {
                sum += coarse.x[kd];
                weight += 1.0;
            }
            fine.x[k] += sum / weight;
        }
    }
}

fn vcycle(levels: &mut [Level]) {
    let n = levels.len();
    for l in 0..n - 1 {
        levels[l].smooth(PRE);
        levels[l].residual();
        let (fine, coarse) = levels.split_at_mut(l + 1);
        restrict(&fine[l], &mut coarse[0]);
    }
    let last = &mut levels[n - 1];
    let sweeps = 4 * (last.nx + last.ny);
    last.smooth(sweeps);
    for l in (0..n - 1).rev() {
        let (fine, coarse) = levels.split_at_mut(l + 1);
        prolong(&coarse[0], &mut fine[l]);
        fine[l].smooth(POST);
    }
}

/// The third-order upwind-biased value at the face between `b` and `c` (`a` before `b`, `d`
/// after `c`) for a flow `t` across it.
#[inline]
fn up3(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    if t >= 0.0 {
        (2.0 * c + 5.0 * b - a) / 6.0
    } else {
        (2.0 * b + 5.0 * c - d) / 6.0
    }
}

/// A region made ready to be asked whether a point is inside it: its turn's cosine and sine,
/// and a hull's corners, worked out once for the declaration.
struct Placed<'a> {
    region: &'a Region,
    cos: f64,
    sin: f64,
    /// A convex hull's corners, counter-clockwise; empty for another shape or a hull of fewer
    /// than three distinct points (which holds no point).
    hull: Vec<(f64, f64)>,
}

impl<'a> Placed<'a> {
    fn new(region: &'a Region) -> Self {
        let a = region.angle as f64;
        let hull = match &region.kind {
            ShapeKind::ConvexHull { points } => hull(points),
            _ => Vec::new(),
        };
        Placed {
            region,
            cos: libm::cos(a),
            sin: libm::sin(a),
            hull,
        }
    }

    /// Whether a point, in the region's coordinates, is inside the region.
    fn contains(&self, x: f64, y: f64) -> bool {
        let dx = x - self.region.position[0] as f64;
        let dy = y - self.region.position[1] as f64;
        let (c, s) = (self.cos, self.sin);
        let lx = c * dx + s * dy;
        let ly = c * dy - s * dx;
        match &self.region.kind {
            ShapeKind::Ball { radius } => {
                let r = *radius as f64;
                lx * lx + ly * ly <= r * r
            }
            ShapeKind::Cuboid { half_extents } => {
                lx.abs() <= half_extents[0] as f64 && ly.abs() <= half_extents[1] as f64
            }
            ShapeKind::Capsule {
                half_height,
                radius,
            } => {
                let hh = *half_height as f64;
                let r = *radius as f64;
                let e = ly - ly.clamp(-hh, hh);
                lx * lx + e * e <= r * r
            }
            ShapeKind::ConvexHull { .. } => {
                let n = self.hull.len();
                n >= 3
                    && (0..n).all(|e| cross(self.hull[e], self.hull[(e + 1) % n], (lx, ly)) >= 0.0)
            }
        }
    }
}

impl Placed<'_> {
    /// A point of the region's own frame, from the shape's.
    fn place(&self, (lx, ly): (f64, f64)) -> (f64, f64) {
        let (c, s) = (self.cos, self.sin);
        (
            self.region.position[0] as f64 + c * lx - s * ly,
            self.region.position[1] as f64 + s * lx + c * ly,
        )
    }

    /// Whether the shape reaches the segment from `a` to `b` (touching it counts): the shape is
    /// the set of points within a radius of a convex polygon (a ball: a point; a capsule: its
    /// axis; a box or a hull: its corners, radius 0).
    fn reaches(&self, a: (f64, f64), b: (f64, f64)) -> bool {
        let (corners, radius): (Vec<(f64, f64)>, f64) = match &self.region.kind {
            ShapeKind::Ball { radius } => (vec![(0.0, 0.0)], *radius as f64),
            ShapeKind::Capsule {
                half_height,
                radius,
            } => {
                let hh = *half_height as f64;
                (vec![(0.0, -hh), (0.0, hh)], *radius as f64)
            }
            ShapeKind::Cuboid { half_extents } => {
                let (hx, hy) = (half_extents[0] as f64, half_extents[1] as f64);
                (vec![(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], 0.0)
            }
            ShapeKind::ConvexHull { .. } => (self.hull.clone(), 0.0),
        };
        let corners: Vec<(f64, f64)> = corners.into_iter().map(|p| self.place(p)).collect();
        polygon_to_segment(&corners, a, b) <= radius
    }
}

/// The distance from a convex polygon (counter-clockwise corners; one corner a point, two a
/// segment) to the segment from `a` to `b`: zero where they meet.
fn polygon_to_segment(corners: &[(f64, f64)], a: (f64, f64), b: (f64, f64)) -> f64 {
    let n = corners.len();
    let edges: Vec<((f64, f64), (f64, f64))> = match n {
        1 => Vec::new(),
        2 => vec![(corners[0], corners[1])],
        _ => (0..n).map(|e| (corners[e], corners[(e + 1) % n])).collect(),
    };
    if edges.iter().any(|&(p, q)| crosses(p, q, a, b)) {
        return 0.0;
    }
    if n >= 3
        && [a, b]
            .iter()
            .all(|&e| (0..n).all(|k| cross(corners[k], corners[(k + 1) % n], e) >= 0.0))
    {
        return 0.0;
    }
    let mut d = corners
        .iter()
        .map(|&p| point_to_segment(p, a, b))
        .fold(f64::INFINITY, f64::min);
    for &(p, q) in &edges {
        d = d
            .min(point_to_segment(a, p, q))
            .min(point_to_segment(b, p, q));
    }
    d
}

fn point_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = dx * dx + dy * dy;
    let t = if length > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (ex, ey) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    (ex * ex + ey * ey).sqrt()
}

/// Whether the segments `p`-`q` and `a`-`b` meet.
fn crosses(p: (f64, f64), q: (f64, f64), a: (f64, f64), b: (f64, f64)) -> bool {
    let (d1, d2) = (cross(p, q, a), cross(p, q, b));
    let (d3, d4) = (cross(a, b, p), cross(a, b, q));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    // Touching or collinear: an end on the other segment.
    let on = |o: (f64, f64), e: (f64, f64), x: (f64, f64)| point_to_segment(x, o, e) == 0.0;
    on(p, q, a) || on(p, q, b) || on(a, b, p) || on(a, b, q)
}

fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// The corners of the convex hull of `points` (flat, `x0, y0, x1, y1, ...`), counter-clockwise,
/// by Andrew's monotone chain; empty for fewer than three distinct points.
fn hull(points: &[f32]) -> Vec<(f64, f64)> {
    let mut p: Vec<(f64, f64)> = points
        .as_chunks::<2>()
        .0
        .iter()
        .map(|q| (q[0] as f64, q[1] as f64))
        .collect();
    p.sort_by(|a, b| a.partial_cmp(b).expect("finite points"));
    p.dedup();
    if p.len() < 3 {
        return Vec::new();
    }
    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = hull.len();
        let order: Vec<(f64, f64)> = if pass == 0 {
            p.clone()
        } else {
            p.iter().rev().copied().collect()
        };
        for q in order {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0
            {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    hull
}

fn check_shape(what: &str, region: &Region) -> Result<(), Error> {
    let finite = |x: f32| x.is_finite();
    let positive = |x: f32| x.is_finite() && x > 0.0;
    let ok = finite(region.position[0])
        && finite(region.position[1])
        && finite(region.angle)
        && match &region.kind {
            ShapeKind::Ball { radius } => positive(*radius),
            ShapeKind::Cuboid { half_extents } => {
                half_extents.len() == 2 && half_extents.iter().all(|&e| positive(e))
            }
            ShapeKind::Capsule {
                half_height,
                radius,
            } => finite(*half_height) && *half_height >= 0.0 && positive(*radius),
            ShapeKind::ConvexHull { points } => {
                points.len() >= 6
                    && points.len().is_multiple_of(2)
                    && points.iter().all(|&p| finite(p))
                    // Three corners at least: points on one line enclose no cell.
                    && hull(points).len() >= 3
            }
        };
    if ok {
        Ok(())
    } else {
        let kind = &region.kind;
        error(format!(
            "{what} is not a shape of the plane with finite numbers and positive sizes (a box \
             of two half extents, a hull of three corners or more): {kind:?}"
        ))
    }
}

/// Room for `len` more items in `v`, or the refusal: an allocation that cannot be had is an
/// error, not an abort.
fn reserve<T>(v: &mut Vec<T>, len: usize, rows: usize) -> Result<(), Error> {
    v.try_reserve_exact(len)
        .or_else(|_| error(format!("{rows} rows are more than memory can hold")))
}

/// `len` zeros, allocated as [`reserve`] does.
fn zeros(len: usize, rows: usize) -> Result<Vec<f32>, Error> {
    let mut v = Vec::new();
    reserve(&mut v, len, rows)?;
    v.resize(len, 0.0);
    Ok(v)
}

/// The declaration bytes (layout [`DECLARATION_LAYOUT`]); every number as its bits,
/// little-endian, a list as its length then its items.
fn declare(spec: &Spec, substeps: u32) -> Vec<u8> {
    let mut w = Writer::default();
    w.u32(DECLARATION_LAYOUT);
    w.u32(spec.cells[0]);
    w.u32(spec.cells[1]);
    w.f32(spec.cell);
    w.f32s(&spec.origin);
    w.f32(spec.viscosity);
    w.f32(spec.speed);
    w.f32(spec.length);
    w.f32(spec.speed_limit);
    let s = &spec.settings;
    w.u32(substeps);
    w.f32(s.cfl);
    w.f32(s.diff);
    w.u32(s.cycles);
    w.f32(s.tolerance);
    w.u32(s.ramp);
    for side in &spec.sides {
        match side {
            Side::Wall { speed } => {
                w.u8(1);
                w.f32(*speed);
            }
            Side::Slip => w.u8(2),
            Side::Inflow { speed, dye } => {
                w.u8(3);
                w.f32(*speed);
                w.u32(dye.len() as u32);
                for band in dye {
                    w.f32s(band);
                }
            }
            Side::Outflow => w.u8(4),
        }
    }
    w.u32(spec.obstacles.len() as u32);
    for o in &spec.obstacles {
        region(&mut w, o);
    }
    w.u32(spec.dye.len() as u32);
    for (r, value) in &spec.dye {
        region(&mut w, r);
        w.f32(*value);
    }
    match &spec.velocity {
        Some((us, vs)) => {
            w.bool(true);
            w.list(us);
            w.list(vs);
        }
        None => w.bool(false),
    }
    w.u32(spec.lead);
    w.0
}

/// A region: its shape's code (a world's: 1 ball, 2 box, 3 capsule, 4 hull) and sizes, its
/// position and its angle.
fn region(w: &mut Writer, r: &Region) {
    match &r.kind {
        ShapeKind::Ball { radius } => {
            w.u8(1);
            w.f32(*radius);
        }
        ShapeKind::Cuboid { half_extents } => {
            w.u8(2);
            w.f32s(half_extents);
        }
        ShapeKind::Capsule {
            half_height,
            radius,
        } => {
            w.u8(3);
            w.f32(*half_height);
            w.f32(*radius);
        }
        ShapeKind::ConvexHull { points } => {
            w.u8(4);
            w.list(points);
        }
    }
    w.f32s(&r.position);
    w.f32(r.angle);
}

/// A fluid: its declaration and its current state. It keeps no rows.
pub struct Fluid {
    nx: usize,
    ny: usize,
    /// The state arrays' row length, ghosts included.
    w: usize,
    h: f32,
    origin: [f32; 2],
    dt: f32,
    substeps: u32,
    nu: f32,
    speed: f32,
    length: f32,
    speed_limit: f32,
    settings: Settings,
    sides: [Side; 4],
    lead: u32,
    /// The ticks the sides' motions take to reach their declared speeds: the settings' ramp
    /// cut to the lead for a start from rest, 0 for a start in motion or with no lead.
    ramp: u32,
    /// The fraction of the declared side speeds at the end of the last step, which the next
    /// step's momentum starts from.
    scale: f32,

    u: Vec<f32>,
    v: Vec<f32>,
    dye: Vec<f32>,
    /// This step's momentum tendencies, and the last step's.
    tu: Vec<f32>,
    tv: Vec<f32>,
    pu: Vec<f32>,
    pv: Vec<f32>,
    started: bool,
    fa: Vec<f32>,
    fb: Vec<f32>,
    /// Each cell's factor on the corrections its outgoing dye fluxes add to the upwind ones.
    limit: Vec<f32>,

    /// Fluid cells, false outside the region.
    cell: Vec<bool>,
    open_u: Vec<bool>,
    open_v: Vec<bool>,
    /// Open faces with solid neighbours along the wall, and how many: their diffusion mirrors
    /// their own value there, so that the wall's velocity is zero halfway.
    mirror_u: Vec<(usize, f32)>,
    mirror_v: Vec<(usize, f32)>,
    /// The dye an inflow brings at each face of each side.
    inflow_dye: [Vec<f32>; 4],

    levels: Vec<Level>,
    /// Each cell's set (`i + j * nx`), NONE for a solid cell.
    label: Vec<u32>,
    sets: Vec<Set>,

    /// Everything the fluid was given, in a fixed order.
    declaration: Vec<u8>,
    /// Ticks run since the declaration; row `r` is tick `lead + r`.
    tick: u64,
    /// Once the state is not finite, the fluid stops computing and every row is NaN.
    broken: bool,
    /// Whether the speed and the divergence were above their limits at the last tick.
    above: [bool; 2],
    /// What the lead found, the worst of each kind (by [`finding`]'s order): ticks before row 0
    /// and the value; reported at row 0.
    in_lead: [Option<(u32, f32)>; 3],
    dye_total: f64,
    dye_crossed: f64,
    dye_left: f64,
    dye_drift: f64,
    dye_residual: f64,
    balance: f64,
    divergence: f32,
    max_speed: f32,
    reduction: f32,
    findings: Vec<[u32; 4]>,
    finding_values: Vec<f32>,
}

impl Fluid {
    pub fn new(spec: Spec) -> Result<Self, Error> {
        let [cx, cy] = spec.cells;
        let (nx, ny) = (cx as usize, cy as usize);
        let cells = cx as u64 * cy as u64;
        if cells > CELL_LIMIT as u64 {
            return error(format!(
                "a fluid of {cx} by {cy} cells has {cells}, more than the limit of {CELL_LIMIT}: \
                 declare larger cells or a smaller region"
            ));
        }
        let mut wrong = Vec::new();
        for (axis, n) in [("x", cx), ("y", cy)] {
            if n < 16 || !n.is_multiple_of(8) {
                let down = (n - n % 8).max(16);
                let up = (n.div_ceil(8) * 8).max(16);
                wrong.push(if down == up {
                    format!("{up} along {axis}")
                } else {
                    format!("{down} or {up} along {axis}")
                });
            }
        }
        if !wrong.is_empty() {
            let nearest = wrong.join(", ");
            return error(format!(
                "a fluid's cell counts are multiples of 8 and at least 16, not {cx} by {cy}; the \
                 nearest: {nearest}"
            ));
        }
        let positive = |x: f32| x.is_finite() && x > 0.0;
        for (name, x) in [
            ("cell", spec.cell),
            ("viscosity", spec.viscosity),
            ("speed", spec.speed),
            ("length", spec.length),
            ("speed limit", spec.speed_limit),
            ("cfl", spec.settings.cfl),
            ("diff", spec.settings.diff),
            ("tolerance", spec.settings.tolerance),
        ] {
            if !positive(x) {
                return error(format!("a fluid's {name} is positive and finite, not {x}"));
            }
        }
        if spec.origin.iter().any(|x| !x.is_finite()) {
            let o = spec.origin;
            return error(format!("a fluid's origin is finite, not {o:?}"));
        }
        if spec.settings.cycles == 0 {
            return error("a fluid's pressure takes at least one cycle a step");
        }
        for side in &spec.sides {
            match side {
                Side::Wall { speed } if !speed.is_finite() => {
                    return error(format!("a wall's speed is finite, not {speed}"));
                }
                Side::Inflow { speed, dye } => {
                    if !positive(*speed) {
                        return error(format!(
                            "an inflow's speed is positive and finite, not {speed}"
                        ));
                    }
                    if dye.iter().flatten().any(|x| !x.is_finite()) {
                        return error("an inflow's dye bands are finite numbers");
                    }
                    if let Some(band) = dye.iter().find(|band| band[2] < 0.0) {
                        let value = band[2];
                        return error(format!(
                            "an inflow's dye is a concentration, 0 or more, not {value}"
                        ));
                    }
                }
                _ => {}
            }
        }
        let inflows = spec
            .sides
            .iter()
            .filter(|s| matches!(s, Side::Inflow { .. }))
            .count();
        let outflows = spec
            .sides
            .iter()
            .filter(|s| matches!(s, Side::Outflow))
            .count();
        if (inflows > 0) != (outflows > 0) {
            return error(format!(
                "a fluid with {inflows} inflow sides and {outflows} outflow sides: fluid that \
                 enters must leave, so a region has both or neither"
            ));
        }
        for (n, o) in spec.obstacles.iter().enumerate() {
            check_shape(&format!("obstacle {n}"), o)?;
        }
        for (n, (r, value)) in spec.dye.iter().enumerate() {
            check_shape(&format!("dye region {n}"), r)?;
            if !value.is_finite() {
                return error(format!("dye region {n}'s value is finite, not {value}"));
            }
            if *value < 0.0 {
                return error(format!(
                    "dye region {n}'s value is a concentration, 0 or more, not {value}"
                ));
            }
        }
        let substeps = substeps(&spec)?;
        let declaration = declare(&spec, substeps);
        let obstacles: Vec<Placed> = spec.obstacles.iter().map(Placed::new).collect();
        let painted: Vec<(Placed, f32)> = spec
            .dye
            .iter()
            .map(|(r, value)| (Placed::new(r), *value))
            .collect();

        let w = nx + 1 + 2 * G;
        let len = w * (ny + 1 + 2 * G);
        let at = |i: usize, j: usize| (j + G) * w + i + G;
        let h = spec.cell;
        let centre = |i: usize, j: usize| {
            (
                spec.origin[0] as f64 + (i as f64 + 0.5) * h as f64,
                spec.origin[1] as f64 + (j as f64 + 0.5) * h as f64,
            )
        };

        // An obstacle may not reach a side fluid enters or leaves by, whether or not it covers
        // a cell's centre there.
        let (x0, y0) = (spec.origin[0] as f64, spec.origin[1] as f64);
        let (x1, y1) = (x0 + nx as f64 * h as f64, y0 + ny as f64 * h as f64);
        let segments = [
            ((x0, y0), (x0, y1)),
            ((x1, y0), (x1, y1)),
            ((x0, y0), (x1, y0)),
            ((x0, y1), (x1, y1)),
        ];
        for (s, side) in spec.sides.iter().enumerate() {
            if !matches!(side, Side::Inflow { .. } | Side::Outflow) {
                continue;
            }
            let (a, b) = segments[s];
            if let Some(n) = obstacles.iter().position(|o| o.reaches(a, b)) {
                let name = SIDE_NAMES[s];
                return error(format!(
                    "obstacle {n} reaches the {name} side, which fluid enters or leaves by: move \
                     it into the region"
                ));
            }
        }

        // Solid cells: a cell whose centre is inside an obstacle.
        let mut cell = vec![false; len];
        let mut covered = vec![0usize; obstacles.len()];
        let mut fluid_cells = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                let (x, y) = centre(i, j);
                let mut solid = false;
                for (n, o) in obstacles.iter().enumerate() {
                    if o.contains(x, y) {
                        covered[n] += 1;
                        solid = true;
                    }
                }
                cell[at(i, j)] = !solid;
                fluid_cells += usize::from(!solid);
            }
        }
        if let Some(n) = covered.iter().position(|&k| k == 0) {
            return error(format!(
                "obstacle {n} covers no cell's centre, so the flow would not see it: it is \
                 smaller than a cell of {h} or outside the region; declare it larger or leave it \
                 out"
            ));
        }
        if fluid_cells == 0 {
            return error(format!(
                "the obstacles cover every one of the fluid's {cx} by {cy} cells"
            ));
        }
        for (s, side) in spec.sides.iter().enumerate() {
            if !matches!(side, Side::Inflow { .. } | Side::Outflow) {
                continue;
            }
            let along = if s < BOTTOM { ny } else { nx };
            for n in 0..along {
                let k = match s {
                    LEFT => at(0, n),
                    RIGHT => at(nx - 1, n),
                    BOTTOM => at(n, 0),
                    _ => at(n, ny - 1),
                };
                if !cell[k] {
                    let name = SIDE_NAMES[s];
                    let (x, y) = centre(k % w - G, k / w - G);
                    return error(format!(
                        "an obstacle covers the cell at ({x}, {y}) on the {name} side, which \
                         fluid enters or leaves by: move it into the region"
                    ));
                }
            }
        }

        let mut open_u = vec![false; len];
        let mut open_v = vec![false; len];
        for j in 0..ny {
            for i in 1..nx {
                open_u[at(i, j)] = cell[at(i - 1, j)] && cell[at(i, j)];
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                open_v[at(i, j)] = cell[at(i, j - 1)] && cell[at(i, j)];
            }
        }
        // A face is solid when a cell beside it is; an open face's neighbour along the wall
        // that is solid makes the wall half a cell away.
        let mut mirror_u = Vec::new();
        for j in 0..ny {
            for i in 1..nx {
                let k = at(i, j);
                if !open_u[k] {
                    continue;
                }
                let n = usize::from(j > 0 && !open_u[k - w])
                    + usize::from(j + 1 < ny && !open_u[k + w]);
                if n > 0 {
                    mirror_u.push((k, n as f32));
                }
            }
        }
        let mut mirror_v = Vec::new();
        for j in 1..ny {
            for i in 0..nx {
                let k = at(i, j);
                if !open_v[k] {
                    continue;
                }
                let n = usize::from(i > 0 && !open_v[k - 1])
                    + usize::from(i + 1 < nx && !open_v[k + 1]);
                if n > 0 {
                    mirror_v.push((k, n as f32));
                }
            }
        }

        // Connected sets of fluid cells.
        let mut label = vec![NONE; nx * ny];
        let mut sets: Vec<Set> = Vec::new();
        let mut stack = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                if !cell[at(i, j)] || label[i + j * nx] != NONE {
                    continue;
                }
                let id = sets.len() as u32;
                label[i + j * nx] = id;
                stack.push((i, j));
                let mut count = 0;
                while let Some((a, b)) = stack.pop() {
                    count += 1;
                    let mut join = |p: usize, q: usize| {
                        if cell[at(p, q)] && label[p + q * nx] == NONE {
                            label[p + q * nx] = id;
                            stack.push((p, q));
                        }
                    };
                    if a > 0 {
                        join(a - 1, b);
                    }
                    if a + 1 < nx {
                        join(a + 1, b);
                    }
                    if b > 0 {
                        join(a, b - 1);
                    }
                    if b + 1 < ny {
                        join(a, b + 1);
                    }
                }
                sets.push(Set {
                    cells: count,
                    inflow: 0.0,
                    outflow: Vec::new(),
                });
            }
        }
        let mut inflow_faces = vec![0usize; sets.len()];
        let mut inflow_dye: [Vec<f32>; 4] = Default::default();
        for (s, side) in spec.sides.iter().enumerate() {
            let along = if s < BOTTOM { ny } else { nx };
            inflow_dye[s] = vec![0.0; along];
            for n in 0..along {
                let (ci, cj) = match s {
                    LEFT => (0, n),
                    RIGHT => (nx - 1, n),
                    BOTTOM => (n, 0),
                    _ => (n, ny - 1),
                };
                let id = label[ci + cj * nx];
                if id == NONE {
                    continue;
                }
                let set = &mut sets[id as usize];
                match side {
                    Side::Inflow { speed, dye } => {
                        set.inflow += *speed as f64;
                        inflow_faces[id as usize] += 1;
                        let (x, y) = centre(ci, cj);
                        let coordinate = if s < BOTTOM { y } else { x };
                        for band in dye {
                            if (band[0] as f64..band[1] as f64).contains(&coordinate) {
                                inflow_dye[s][n] = band[2];
                            }
                        }
                    }
                    Side::Outflow => {
                        let face = match s {
                            LEFT => Face {
                                vertical: true,
                                index: at(0, n),
                                outward: -1.0,
                            },
                            RIGHT => Face {
                                vertical: true,
                                index: at(nx, n),
                                outward: 1.0,
                            },
                            BOTTOM => Face {
                                vertical: false,
                                index: at(n, 0),
                                outward: -1.0,
                            },
                            _ => Face {
                                vertical: false,
                                index: at(n, ny),
                                outward: 1.0,
                            },
                        };
                        set.outflow.push(face);
                    }
                    _ => {}
                }
            }
        }
        for (id, set) in sets.iter().enumerate() {
            let ins = inflow_faces[id];
            let outs = set.outflow.len();
            if (ins > 0) != (outs > 0) {
                let cells = set.cells;
                return error(format!(
                    "a connected set of {cells} fluid cells has {ins} inflow faces and {outs} \
                     outflow faces: no flow satisfies it (an obstacle across the region?)"
                ));
            }
        }

        // The pressure's levels.
        let mut fine = Level::empty(nx, ny);
        for j in 0..ny {
            for i in 0..=nx {
                let k = fine.at(i, j);
                fine.wx[k] = if (1..nx).contains(&i) && open_u[at(i, j)] {
                    1.0
                } else {
                    0.0
                };
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let k = fine.at(i, j);
                fine.wy[k] = if (1..ny).contains(&j) && open_v[at(i, j)] {
                    1.0
                } else {
                    0.0
                };
            }
        }
        fine.finish();
        let mut levels = vec![fine];
        loop {
            let last = levels.last().expect("a level");
            if last.nx <= 2 || last.ny <= 2 {
                break;
            }
            let next = last.coarsen();
            levels.push(next);
        }

        let mut u = vec![0.0f32; len];
        let mut v = vec![0.0f32; len];
        if let Some((us, vs)) = &spec.velocity {
            if us.len() != (nx + 1) * ny || vs.len() != nx * (ny + 1) {
                let (a, b) = (us.len(), vs.len());
                let (ea, eb) = ((nx + 1) * ny, nx * (ny + 1));
                return error(format!(
                    "a start in motion has {a} x velocities and {b} y velocities; a fluid of \
                     {cx} by {cy} cells takes {ea} and {eb}"
                ));
            }
            if us.iter().chain(vs.iter()).any(|x| !x.is_finite()) {
                return error("a start in motion's velocities are finite");
            }
            for i in 0..=nx {
                for j in 0..ny {
                    if (1..nx).contains(&i) && open_u[at(i, j)] {
                        u[at(i, j)] = us[i * ny + j];
                    }
                }
            }
            for i in 0..nx {
                for j in 0..=ny {
                    if (1..ny).contains(&j) && open_v[at(i, j)] {
                        v[at(i, j)] = vs[i * (ny + 1) + j];
                    }
                }
            }
        }

        let mut dye = vec![0.0f32; len];
        for j in 0..ny {
            for i in 0..nx {
                if !cell[at(i, j)] {
                    continue;
                }
                let (x, y) = centre(i, j);
                for (r, value) in &painted {
                    if r.contains(x, y) {
                        dye[at(i, j)] = *value;
                    }
                }
            }
        }

        let dt = (1.0 / 60.0 / substeps as f64) as f32;
        let ramp = if spec.velocity.is_none() {
            spec.settings.ramp.min(spec.lead)
        } else {
            0
        };
        let mut f = Fluid {
            nx,
            ny,
            w,
            h,
            origin: spec.origin,
            dt,
            substeps,
            nu: spec.viscosity,
            speed: spec.speed,
            length: spec.length,
            speed_limit: spec.speed_limit,
            settings: spec.settings,
            sides: spec.sides,
            lead: spec.lead,
            ramp,
            // The projected start of a ramped flow sees its sides at rest.
            scale: if ramp > 0 { 0.0 } else { 1.0 },
            u,
            v,
            dye,
            tu: vec![0.0; len],
            tv: vec![0.0; len],
            pu: vec![0.0; len],
            pv: vec![0.0; len],
            started: false,
            fa: vec![0.0; len],
            fb: vec![0.0; len],
            limit: vec![1.0; len],
            cell,
            open_u,
            open_v,
            mirror_u,
            mirror_v,
            inflow_dye,
            levels,
            label,
            sets,
            declaration,
            tick: 0,
            broken: false,
            above: [false; 2],
            in_lead: [None; 3],
            dye_total: 0.0,
            dye_crossed: 0.0,
            dye_left: 0.0,
            dye_drift: 0.0,
            dye_residual: 0.0,
            balance: 0.0,
            divergence: 0.0,
            max_speed: 0.0,
            reduction: 0.0,
            findings: Vec::new(),
            finding_values: Vec::new(),
        };
        f.dye_total = f.dye_sum();
        f.set_sides();
        f.project(INITIAL_CYCLES);
        f.record();
        Ok(f)
    }

    fn at(&self, i: usize, j: usize) -> usize {
        (j + G) * self.w + i + G
    }

    /// The steps a tick takes.
    pub fn substeps(&self) -> u32 {
        self.substeps
    }

    /// A step's length in seconds.
    pub fn step_length(&self) -> f32 {
        self.dt
    }

    pub fn cells(&self) -> [usize; 2] {
        [self.nx, self.ny]
    }

    /// The Reynolds number the fluid declares: `speed * length / viscosity`.
    pub fn reynolds(&self) -> f64 {
        self.speed as f64 * self.length as f64 / self.nu as f64
    }

    /// Ticks the fluid has run.
    pub fn ticks(&self) -> u64 {
        self.tick
    }

    /// The ticks a bake runs before its first row.
    pub fn lead(&self) -> u32 {
        self.lead
    }

    pub fn is_fluid(&self, i: usize, j: usize) -> bool {
        self.cell[self.at(i, j)]
    }

    /// The x velocity on the face at `x = i * cell` beside cell row `j`.
    pub fn face_u(&self, i: usize, j: usize) -> f32 {
        self.u[self.at(i, j)]
    }

    /// The y velocity on the face at `y = j * cell` beside cell column `i`.
    pub fn face_v(&self, i: usize, j: usize) -> f32 {
        self.v[self.at(i, j)]
    }

    /// A cell's velocity, the mean of its faces; zero in a solid cell.
    pub fn cell_velocity(&self, i: usize, j: usize) -> [f32; 2] {
        let k = self.at(i, j);
        if !self.cell[k] {
            return [0.0, 0.0];
        }
        [
            0.5 * (self.u[k] + self.u[k + 1]),
            0.5 * (self.v[k] + self.v[k + self.w]),
        ]
    }

    /// The vorticity `dv/dx - du/dy` at the corner `(i * cell, j * cell)`, `0 < i < nx`,
    /// `0 < j < ny`.
    pub fn corner_vorticity(&self, i: usize, j: usize) -> f32 {
        let k = self.at(i, j);
        ((self.v[k] - self.v[k - 1]) - (self.u[k] - self.u[k - self.w])) / self.h
    }

    /// A cell's dye.
    pub fn dye_at(&self, i: usize, j: usize) -> f32 {
        self.dye[self.at(i, j)]
    }

    /// The smallest and the largest dye of the fluid cells.
    pub fn dye_extremes(&self) -> (f32, f32) {
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for j in 0..self.ny {
            for i in 0..self.nx {
                let k = self.at(i, j);
                if self.cell[k] {
                    low = low.min(self.dye[k]);
                    high = high.max(self.dye[k]);
                }
            }
        }
        (low, high)
    }

    /// The kinetic energy, `sum of v^2 / 2` over the faces times a cell's area.
    pub fn kinetic_energy(&self) -> f64 {
        let mut e = 0.0f64;
        for j in 0..self.ny {
            for i in 0..=self.nx {
                let x = self.u[self.at(i, j)] as f64;
                e += x * x;
            }
        }
        for j in 0..=self.ny {
            for i in 0..self.nx {
                let x = self.v[self.at(i, j)] as f64;
                e += x * x;
            }
        }
        let h = self.h as f64;
        0.5 * e * h * h
    }

    /// The total dye, in dye times area.
    pub fn dye_total(&self) -> f64 {
        self.dye_total
    }

    /// The net dye that has entered through the sides since row 0 (after the lead), in dye
    /// times area.
    pub fn dye_crossed(&self) -> f64 {
        self.dye_crossed
    }

    /// The dye that has left through the sides since row 0.
    pub fn dye_left(&self) -> f64 {
        self.dye_left
    }

    /// The sum of the steps' residuals since row 0: the change of the total less what crossed
    /// the sides.
    pub fn dye_drift(&self) -> f64 {
        self.dye_drift
    }

    /// The largest residual of a step relative to the larger of the total before it and the
    /// dye that entered in it.
    pub fn dye_residual(&self) -> f64 {
        self.dye_residual
    }

    /// The largest relative difference between a connected set's outflow and its inflow after
    /// the sides were set, over every step.
    pub fn side_balance(&self) -> f64 {
        self.balance
    }

    /// The divergence the last tick left: `max |div| * cell / speed` over the fluid cells, the
    /// measure held to the tolerance; NaN once the state is not finite.
    pub fn divergence(&self) -> f32 {
        self.divergence
    }

    /// The fraction of the declared side speeds the last step ended at: 0 at a ramped start, 1
    /// once its ramp is over and throughout a flow that is not ramped.
    pub fn ramp_fraction(&self) -> f32 {
        self.scale
    }

    /// The largest speed of a cell at the last tick, at its centre (the mean of its faces); NaN
    /// once the state is not finite. The speed the substep rule bounds and the speed limit is
    /// held to; what else the speed check reads is in [`finding::FLOW_SPEED`].
    pub fn max_speed(&self) -> f32 {
        self.max_speed
    }

    /// The largest residual the last projection left, relative to its largest right-hand side.
    pub fn pressure_reduction(&self) -> f32 {
        self.reduction
    }

    /// What the ticks found, sorted: `[row, kind, lead, 0]`, kinds of [`finding`], each with a
    /// value ([`Fluid::finding_values`]). A state that is not finite is found once, at the tick
    /// it is seen; a speed above the speed limit, or a divergence above the tolerance, at each
    /// tick it rises above it. One found in the lead, which has no row, is at row 0 with `lead`
    /// the ticks before row 0 it happened, once per kind, the worst the lead saw (the first, for
    /// a state that is not finite); `lead` is 0 in the stay. The lead's are reported when row 0
    /// is reached.
    pub fn findings(&self) -> &[[u32; 4]] {
        &self.findings
    }

    /// The value of each of [`Fluid::findings`], in order: the speed (units per second) for
    /// `FLOW_SPEED`, the divergence's measure ([`Fluid::divergence`]) for `FLOW_DIVERGENCE`, NaN
    /// for `FLOW_NON_FINITE`.
    pub fn finding_values(&self) -> &[f32] {
        &self.finding_values
    }

    /// The fraction of the declared side speeds at the end of step `m` of the tick from
    /// `self.tick`: `(1 - cos(pi t / ramp)) / 2` at `t` ticks into the lead, 1 from `ramp` on.
    /// Evaluated per step, so that no step's sides jump by more than a step's share of the
    /// ramp; `libm`'s `cos`, the crate's own pure-Rust one, gives every system the same bits.
    fn ramp_at(&self, m: u32) -> f32 {
        let steps = self.ramp as u64 * self.substeps as u64;
        let at = self.tick * self.substeps as u64 + m as u64 + 1;
        if at >= steps {
            return 1.0;
        }
        let x = std::f64::consts::PI * at as f64 / steps as f64;
        ((1.0 - libm::cos(x)) / 2.0) as f32
    }

    /// One tick: `substeps` steps, then the checks. A fluid whose state is not finite computes
    /// nothing more.
    pub fn step(&mut self) {
        if !self.broken {
            for m in 0..self.substeps {
                // The momentum at the step's start, its sides at the start's speeds; the new
                // faces set and projected at its end's.
                self.fill_ghosts();
                self.tendencies();
                self.predict();
                self.scale = self.ramp_at(m);
                self.set_sides();
                self.project(self.settings.cycles);
                self.carry_dye();
            }
        }
        self.tick += 1;
        self.record();
    }

    /// The current row: each cell's velocity (`[i][j][2]`, `2 * nx * ny` numbers) and dye
    /// (`[i][j]`, `nx * ny`), zero in a solid cell; every number the one quiet NaN once the
    /// state is not finite.
    pub fn write_row(&self, velocity: &mut [f32], dye: &mut [f32]) {
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        if self.broken {
            velocity[..2 * n].fill(NAN);
            dye[..n].fill(NAN);
            return;
        }
        for i in 0..nx {
            for j in 0..ny {
                let n = i * ny + j;
                let [a, b] = self.cell_velocity(i, j);
                velocity[2 * n] = a;
                velocity[2 * n + 1] = b;
                let k = self.at(i, j);
                dye[n] = if self.cell[k] { self.dye[k] } else { 0.0 };
            }
        }
    }

    /// Runs the lead, then writes `rows` rows: `velocity` is `rows * nx * ny * 2` numbers and
    /// `dye` `rows * nx * ny`, row after row as [`Fluid::write_row`] writes one. A fluid bakes
    /// once, from its declaration; a buffer of the wrong length is refused before any work.
    pub fn bake(
        &mut self,
        rows: usize,
        velocity: &mut [f32],
        dye: &mut [f32],
    ) -> Result<(), Error> {
        let n = self.nx * self.ny;
        self.check_buffers(rows, velocity.len(), dye.len(), 1)?;
        self.bake_with(rows, |f, r| {
            f.write_row(
                &mut velocity[2 * n * r..2 * n * (r + 1)],
                &mut dye[n * r..n * (r + 1)],
            );
        });
        Ok(())
    }

    /// As [`Fluid::bake`], into little-endian bytes, four a number, through a buffer of one row:
    /// what the binding fills in place.
    pub fn bake_bytes(
        &mut self,
        rows: usize,
        velocity: &mut [u8],
        dye: &mut [u8],
    ) -> Result<(), Error> {
        let n = self.nx * self.ny;
        self.check_buffers(rows, velocity.len(), dye.len(), 4)?;
        let (mut v, mut d) = (vec![0.0f32; 2 * n], vec![0.0f32; n]);
        let velocity = velocity.as_chunks_mut::<4>().0;
        let dye = dye.as_chunks_mut::<4>().0;
        self.bake_with(rows, |f, r| {
            f.write_row(&mut v, &mut d);
            for (out, x) in velocity[2 * n * r..2 * n * (r + 1)].iter_mut().zip(&v) {
                *out = x.to_le_bytes();
            }
            for (out, x) in dye[n * r..n * (r + 1)].iter_mut().zip(&d) {
                *out = x.to_le_bytes();
            }
        });
        Ok(())
    }

    /// Whether `rows` rows fit buffers of these lengths (in units of `size` bytes a number),
    /// and the fluid can still bake.
    fn check_buffers(
        &self,
        rows: usize,
        velocity: usize,
        dye: usize,
        size: usize,
    ) -> Result<(), Error> {
        self.can_bake(rows)?;
        let n = self.nx * self.ny;
        let want = |width: usize| rows.checked_mul(n * width * size);
        if want(2) != Some(velocity) || want(1) != Some(dye) {
            let (nx, ny) = (self.nx, self.ny);
            let show = |x: Option<usize>| {
                x.map_or_else(|| "more than memory holds".into(), |x| x.to_string())
            };
            let (v, d) = (show(want(2)), show(want(1)));
            return error(format!(
                "{rows} rows of a fluid of {nx} by {ny} cells take {v} and {d} for the velocity \
                 and the dye, not {velocity} and {dye}"
            ));
        }
        Ok(())
    }

    /// Whether the fluid can bake `rows` rows: one or more, and only from its declaration.
    pub(crate) fn can_bake(&self, rows: usize) -> Result<(), Error> {
        let ticks = self.tick;
        if ticks != 0 {
            return error(format!(
                "a fluid bakes once, from its declaration; this one has run {ticks} ticks"
            ));
        }
        if rows == 0 {
            return error("a bake holds one row or more");
        }
        Ok(())
    }

    /// The lead, then `rows` rows, each handed to `write` as it is reached.
    fn bake_with(&mut self, rows: usize, mut write: impl FnMut(&Fluid, usize)) {
        for _ in 0..self.lead {
            self.step();
        }
        for r in 0..rows {
            if r > 0 {
                self.step();
            }
            write(self, r);
        }
    }

    /// The declaration bytes: everything the fluid was given, in a fixed order (layout
    /// [`DECLARATION_LAYOUT`]): the layout; the cell counts, the cell, the origin; the viscosity,
    /// the reference speed and length, the speed limit; the settings (the substeps, `cfl`,
    /// `diff`, the cycles, the tolerance, the start ramp); the four sides; each obstacle; each dye
    /// region and its value; the start in motion, if any; the lead.
    pub fn declaration_bytes(&self) -> &[u8] {
        &self.declaration
    }

    /// What computes its rows: the crate, a scheme of its own named with its work per tick, the
    /// build, and the stored type.
    pub fn identity(&self) -> Identity {
        let version = env!("CARGO_PKG_VERSION");
        let (substeps, cycles, ramp) = (self.substeps, self.settings.cycles, self.settings.ramp);
        Identity {
            producer: "arachne-sim".into(),
            producer_version: version.into(),
            solver: "arachne-sim".into(),
            solver_version: version.into(),
            integrator: format!(
                "fluid: upwind3, tvd dye, ab2, {substeps} substeps, multigrid {cycles} cycles, \
                 start ramp {ramp} ticks"
            ),
            build: BUILD.into(),
            features: vec!["f32".into()],
        }
    }

    /// Bakes `rows` rows and returns the canonical bytes of the bake content they make, as the
    /// record computes them (channels `dye`, rows `[nx, ny]`, and `velocity`, rows `[nx, ny,
    /// 2]`; no event table). They hold the build, so they belong to it; for tests.
    pub fn content_bytes(&mut self, rows: usize) -> Result<Vec<u8>, Error> {
        let (mut w, velocity, dye) = self.baked(rows)?;
        let id = self.identity();
        let (nx, ny) = (self.nx as u32, self.ny as u32);
        w.0.extend_from_slice(b"ARBK");
        w.u32(CONTENT_LAYOUT);
        for text in [
            &id.producer,
            &id.producer_version,
            &id.solver,
            &id.solver_version,
            &id.integrator,
            &id.build,
        ] {
            w.text(text);
        }
        w.text(&id.features.join(","));
        w.u32(rows as u32);
        w.u32(2);
        for (name, shape, unit, values) in [
            ("dye", &[nx, ny][..], UNITS.1, &dye),
            ("velocity", &[nx, ny, 2][..], UNITS.0, &velocity),
        ] {
            w.text(name);
            w.u8(1);
            w.u8(shape.len() as u8);
            for &d in shape {
                w.u32(d);
            }
            w.text(unit);
            for &x in values.iter() {
                w.stored(x);
            }
        }
        w.u32(0);
        Ok(w.0)
    }

    /// Bakes `rows` rows and returns its flow bytes, which hold no identity and so are the same
    /// on every build that computes the same numbers: for `dye` then `velocity`, its name, the
    /// shape of its row (`u32` each) and its values, little-endian.
    pub fn flow_bytes(&mut self, rows: usize) -> Result<Vec<u8>, Error> {
        let (mut w, velocity, dye) = self.baked(rows)?;
        let (nx, ny) = (self.nx as u32, self.ny as u32);
        for (name, shape, values) in [
            ("dye", &[nx, ny][..], &dye),
            ("velocity", &[nx, ny, 2][..], &velocity),
        ] {
            w.0.extend_from_slice(name.as_bytes());
            for &d in shape {
                w.u32(d);
            }
            for &x in values.iter() {
                w.stored(x);
            }
        }
        Ok(w.0)
    }

    /// The numbers `rows` rows hold, the velocity's and the dye's, and the bytes they and a
    /// head of names, shapes and the identity take; once the fluid is known to be able to bake
    /// them, and checked, so that no count wraps.
    fn counts(&self, rows: usize) -> Result<(usize, usize, usize), Error> {
        self.can_bake(rows)?;
        let n = self.nx * self.ny;
        let (v, d) = (rows.checked_mul(2 * n), rows.checked_mul(n));
        let bytes = v
            .zip(d)
            .and_then(|(v, d)| v.checked_add(d))
            .and_then(|count| count.checked_mul(4))
            .and_then(|b| b.checked_add(1024));
        match (v, d, bytes) {
            (Some(v), Some(d), Some(bytes)) => Ok((v, d, bytes)),
            _ => error(format!("{rows} rows are more than memory can hold")),
        }
    }

    /// The buffer for content or flow bytes of `rows` rows, reserved before any work, and the
    /// rows baked.
    fn baked(&mut self, rows: usize) -> Result<(Writer, Vec<f32>, Vec<f32>), Error> {
        let (v, d, bytes) = self.counts(rows)?;
        let mut w = Writer::default();
        reserve(&mut w.0, bytes, rows)?;
        let mut velocity = zeros(v, rows)?;
        let mut dye = zeros(d, rows)?;
        self.bake(rows, &mut velocity, &mut dye)?;
        Ok((w, velocity, dye))
    }

    /// The ghost values outside each side, from the side's kind.
    fn fill_ghosts(&mut self) {
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        let scale = self.scale;
        let u = &mut self.u;
        let v = &mut self.v;
        // Left and right: the x velocity is normal, the y velocity tangential.
        for (s, side) in self.sides.iter().enumerate().take(BOTTOM) {
            let (normal, tangent) = rules(side, scale);
            for j in 0..ny {
                let b = (j + G) * w + G + if s == LEFT { 0 } else { nx };
                if s == LEFT {
                    normal_ghosts(u, normal, b, [b - 1, b - 2], [b + 1, b + 2]);
                } else {
                    normal_ghosts(u, normal, b, [b + 1, b + 2], [b - 1, b - 2]);
                }
            }
            for j in 0..=ny {
                let row = (j + G) * w + G;
                if s == LEFT {
                    tangent_ghosts(v, tangent, [row - 1, row - 2], [row, row + 1]);
                } else {
                    let c = row + nx - 1;
                    tangent_ghosts(v, tangent, [c + 1, c + 2], [c, c - 1]);
                }
            }
        }
        // Bottom and top, across every column ghosts included: the y velocity is normal.
        for (s, side) in self.sides.iter().enumerate().skip(BOTTOM) {
            let (normal, tangent) = rules(side, scale);
            for c in 0..w {
                if s == BOTTOM {
                    let b = G * w + c;
                    normal_ghosts(v, normal, b, [b - w, b - 2 * w], [b + w, b + 2 * w]);
                    tangent_ghosts(u, tangent, [b - w, b - 2 * w], [b, b + w]);
                } else {
                    let b = (ny + G) * w + c;
                    normal_ghosts(v, normal, b, [b + w, b + 2 * w], [b - w, b - 2 * w]);
                    let t = b - w;
                    tangent_ghosts(u, tangent, [t + w, t + 2 * w], [t, t - w]);
                }
            }
        }
    }

    /// The momentum's tendencies (advection and diffusion) at every open face.
    fn tendencies(&mut self) {
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        let inv_h = 1.0 / self.h;
        let k_nu = self.nu / (self.h * self.h);
        let u = &self.u;
        let v = &self.v;
        let fa = &mut self.fa;
        let fb = &mut self.fb;

        // The x velocity. Through the sides of its control volume normal to x, at the cells'
        // centres:
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                let t = 0.5 * (u[k] + u[k + 1]);
                fa[k] = t * up3(u[k - 1], u[k], u[k + 1], u[k + 2], t);
            }
        }
        // through those normal to y, at (i * cell, j * cell):
        for j in 0..=ny {
            let row = (j + G) * w + G;
            for k in row + 1..row + nx {
                let t = 0.5 * (v[k - 1] + v[k]);
                fb[k] = t * up3(u[k - 2 * w], u[k - w], u[k], u[k + w], t);
            }
        }
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row + 1..row + nx {
                if !self.open_u[k] {
                    continue;
                }
                let adv = (fa[k] - fa[k - 1] + fb[k + w] - fb[k]) * inv_h;
                let lap = (u[k - 1] + u[k + 1] + u[k - w] + u[k + w] - 4.0 * u[k]) * k_nu;
                self.tu[k] = lap - adv;
            }
        }
        for &(k, n) in &self.mirror_u {
            self.tu[k] -= k_nu * n * u[k];
        }

        // The y velocity. Through the sides normal to y, at the cells' centres:
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                let t = 0.5 * (v[k] + v[k + w]);
                fa[k] = t * up3(v[k - w], v[k], v[k + w], v[k + 2 * w], t);
            }
        }
        // through those normal to x, at (i * cell, j * cell):
        for j in 1..ny {
            let row = (j + G) * w + G;
            for k in row..=row + nx {
                let t = 0.5 * (u[k - w] + u[k]);
                fb[k] = t * up3(v[k - 2], v[k - 1], v[k], v[k + 1], t);
            }
        }
        for j in 1..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                if !self.open_v[k] {
                    continue;
                }
                let adv = (fb[k + 1] - fb[k] + fa[k] - fa[k - w]) * inv_h;
                let lap = (v[k - 1] + v[k + 1] + v[k - w] + v[k + w] - 4.0 * v[k]) * k_nu;
                self.tv[k] = lap - adv;
            }
        }
        for &(k, n) in &self.mirror_v {
            self.tv[k] -= k_nu * n * v[k];
        }
    }

    /// The open faces advanced by the two-step Adams-Bashforth form (the first step by Euler's).
    fn predict(&mut self) {
        let dt = self.dt;
        let (a, b) = if self.started {
            (1.5f32, 0.5f32)
        } else {
            (1.0, 0.0)
        };
        for k in 0..self.u.len() {
            if self.open_u[k] {
                self.u[k] += dt * (a * self.tu[k] - b * self.pu[k]);
            }
            if self.open_v[k] {
                self.v[k] += dt * (a * self.tv[k] - b * self.pv[k]);
            }
        }
        std::mem::swap(&mut self.tu, &mut self.pu);
        std::mem::swap(&mut self.tv, &mut self.pv);
        self.started = true;
    }

    /// The velocity normal to each side: zero through a wall, the inflow's speed (at the start
    /// ramp's fraction), and on an outflow the face inside it, then one velocity added per set
    /// to balance its inflow.
    fn set_sides(&mut self) {
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        let scale = self.scale;
        for (s, side) in self.sides.iter().enumerate() {
            let along = if s < BOTTOM { ny } else { nx };
            for n in 0..along {
                let (index, inner, inward) = match s {
                    LEFT => ((n + G) * w + G, (n + G) * w + G + 1, 1.0f32),
                    RIGHT => ((n + G) * w + G + nx, (n + G) * w + G + nx - 1, -1.0),
                    BOTTOM => (G * w + G + n, (G + 1) * w + G + n, 1.0),
                    _ => ((ny + G) * w + G + n, (ny + G - 1) * w + G + n, -1.0),
                };
                let a = if s < BOTTOM { &mut self.u } else { &mut self.v };
                a[index] = match side {
                    Side::Wall { .. } | Side::Slip => 0.0,
                    Side::Inflow { speed, .. } => inward * speed * scale,
                    Side::Outflow => a[inner],
                };
            }
        }
        for set in &self.sets {
            if set.outflow.is_empty() {
                continue;
            }
            let mut out = 0.0f64;
            for f in &set.outflow {
                let a = if f.vertical { &self.u } else { &self.v };
                out += (f.outward * a[f.index]) as f64;
            }
            let inflow = set.inflow * scale as f64;
            let add = ((inflow - out) / set.outflow.len() as f64) as f32;
            let mut after = 0.0f64;
            for f in &set.outflow {
                let a = if f.vertical { &mut self.u } else { &mut self.v };
                a[f.index] += f.outward * add;
                after += (f.outward * a[f.index]) as f64;
            }
            if inflow > 0.0 {
                self.balance = self.balance.max((after - inflow).abs() / inflow);
            }
        }
    }

    /// The divergence removed: `sum w (psi_nb - psi) = net outflow` per cell, solved by the
    /// given number of multigrid cycles from the last step's `psi`, then each face corrected
    /// by the difference of `psi` across it.
    fn project(&mut self, cycles: u32) {
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        {
            let fine = &mut self.levels[0];
            for j in 0..ny {
                for i in 0..nx {
                    let k = (j + G) * w + i + G;
                    let b = if self.cell[k] {
                        self.u[k + 1] - self.u[k] + self.v[k + w] - self.v[k]
                    } else {
                        0.0
                    };
                    let kf = (j + 1) * fine.w + i + 1;
                    fine.rhs[kf] = b;
                }
            }
        }
        remove_means(&mut self.levels[0], &self.label, &self.sets, true);
        let mut scale = 0.0f32;
        {
            let fine = &self.levels[0];
            for j in 0..ny {
                for i in 0..nx {
                    scale = scale.max(fine.rhs[fine.at(i, j)].abs());
                }
            }
        }
        for _ in 0..cycles {
            vcycle(&mut self.levels);
        }
        remove_means(&mut self.levels[0], &self.label, &self.sets, false);
        let fine = &mut self.levels[0];
        fine.residual();
        self.reduction = if scale > 0.0 {
            fine.largest_residual() / scale
        } else {
            0.0
        };
        let fw = fine.w;
        for j in 0..ny {
            for i in 1..nx {
                let k = (j + G) * w + i + G;
                if self.open_u[k] {
                    let kf = (j + 1) * fw + i + 1;
                    self.u[k] -= fine.x[kf] - fine.x[kf - 1];
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let k = (j + G) * w + i + G;
                if self.open_v[k] {
                    let kf = (j + 1) * fw + i + 1;
                    self.v[k] -= fine.x[kf] - fine.x[kf - fw];
                }
            }
        }
    }

    /// The dye moved by limited fluxes through the faces, with the projected velocities, and
    /// the step's balance taken. The update is unsplit, one flux-form step over a cell's four
    /// faces (so the speed check sums a cell's outflows). A face's value is van Leer's along its
    /// axis; the corrections a cell's outgoing faces add to the upwind fluxes are then scaled by
    /// one factor of that cell's, so that it stays between its own value and the values
    /// entering it can bring.
    fn carry_dye(&mut self) {
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        let c = self.dt / self.h;
        let d = &self.dye;
        let cell = &self.cell;
        let u = &self.u;
        let v = &self.v;
        let fa = &mut self.fa;
        let fb = &mut self.fb;
        // The face value between the upwind cell `up` and the downwind `dn`, with `up2` the
        // cell beyond `up` (its own value if it is not a fluid cell).
        let face = |vel: f32, up: usize, up2: usize, dn: usize| {
            let pu = d[up];
            let p2 = if cell[up2] { d[up2] } else { pu };
            let d1 = pu - p2;
            let d2 = d[dn] - pu;
            let slope = if d1 * d2 > 0.0 {
                2.0 * d1 * d2 / (d1 + d2)
            } else {
                0.0
            };
            vel * (pu + 0.5 * (1.0 - (vel * c).abs()) * slope)
        };
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row + 1..row + nx {
                fa[k] = if !self.open_u[k] {
                    0.0
                } else if u[k] >= 0.0 {
                    face(u[k], k - 1, k - 2, k)
                } else {
                    face(u[k], k, k + 1, k - 1)
                };
            }
        }
        for j in 1..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                fb[k] = if !self.open_v[k] {
                    0.0
                } else if v[k] >= 0.0 {
                    face(v[k], k - w, k - 2 * w, k)
                } else {
                    face(v[k], k, k + w, k - w)
                };
            }
        }
        // The sides: an inflow brings its dye, an outflow carries out its cell's, and brings
        // none back.
        let mut inward = 0.0f64;
        let mut entered = 0.0f64;
        for (s, side) in self.sides.iter().enumerate() {
            let along = if s < BOTTOM { ny } else { nx };
            for n in 0..along {
                let (index, inner, sign) = match s {
                    LEFT => ((n + G) * w + G, (n + G) * w + G, 1.0f32),
                    RIGHT => ((n + G) * w + G + nx, (n + G) * w + G + nx - 1, -1.0),
                    BOTTOM => (G * w + G + n, G * w + G + n, 1.0),
                    _ => ((ny + G) * w + G + n, (ny + G - 1) * w + G + n, -1.0),
                };
                let vel = if s < BOTTOM { u[index] } else { v[index] };
                let flux = match side {
                    Side::Inflow { .. } => vel * self.inflow_dye[s][n],
                    Side::Outflow if sign * vel < 0.0 => vel * d[inner],
                    _ => 0.0,
                };
                if s < BOTTOM {
                    fa[index] = flux;
                } else {
                    fb[index] = flux;
                }
                let into = (sign * flux) as f64;
                inward += into;
                if into > 0.0 {
                    entered += into;
                } else {
                    self.dye_left -= into * (self.h as f64) * (self.h as f64) * c as f64;
                }
            }
        }
        // Each face's limit is one-dimensional, so a cell's faces together could give more
        // than it holds, or leave it past what it can be brought. So each cell scales the
        // corrections its outgoing faces add to the upwind flux (its own value carried) by one
        // factor, the largest at which its new value stays between the smallest and the
        // largest of its own and those entering it can bring, whatever its neighbours give.
        // A face's flux stays one number, set by the cell it leaves, and no factor depends on
        // the order the cells are visited in. A side's flux has no correction, so the sides'
        // sums above stand.
        let c64 = c as f64;
        let edge = |s: usize, n: usize| match self.sides[s] {
            Side::Inflow { .. } => self.inflow_dye[s][n],
            _ => 0.0,
        };
        let (open_u, open_v) = (&self.open_u, &self.open_v);
        let xv = |k: usize, i: usize| {
            if i == 0 || i == nx || open_u[k] {
                u[k]
            } else {
                0.0
            }
        };
        let yv = |k: usize, j: usize| {
            if j == 0 || j == ny || open_v[k] {
                v[k]
            } else {
                0.0
            }
        };
        let limit = &mut self.limit;
        for j in 0..ny {
            let row = (j + G) * w + G;
            for i in 0..nx {
                let k = row + i;
                if !cell[k] {
                    continue;
                }
                let own = d[k] as f64;
                // Each face: the velocity out of the cell, the flux out of it, and the value
                // beyond it. What enters by a face is carried at a value between the one beyond
                // and the cell's own, whatever the factor of the cell it leaves.
                let left = if i > 0 { d[k - 1] } else { edge(LEFT, j) };
                let right = if i + 1 < nx { d[k + 1] } else { edge(RIGHT, j) };
                let below = if j > 0 { d[k - w] } else { edge(BOTTOM, i) };
                let above = if j + 1 < ny { d[k + w] } else { edge(TOP, i) };
                let faces = [
                    (-xv(k, i), -fa[k], left),
                    (xv(k + 1, i + 1), fa[k + 1], right),
                    (-yv(k, j), -fb[k], below),
                    (yv(k + w, j + 1), fb[k + w], above),
                ];
                let (mut low, mut high, mut entering) = (own, own, 0.0f64);
                let (mut upwind, mut given) = (0.0f64, 0.0f64);
                for (out, flux, beyond) in faces {
                    if out > 0.0 {
                        upwind += out as f64 * own;
                        given += flux as f64;
                    } else if out < 0.0 {
                        entering -= out as f64;
                        low = low.min(beyond as f64);
                        high = high.max(beyond as f64);
                    }
                }
                let (upwind, given) = (c64 * upwind, c64 * given);
                // Its new value is `own + brought - given`, `brought` between `low` and `high`
                // times the share of the cell that enters: at or above `low` while it gives at
                // most `most`, at or below `high` while it gives at least `least`. The upwind
                // fluxes alone meet both where as much enters as leaves and no more than the
                // whole cell leaves in a step; where they do not, the factor is 0 and the bounds
                // hold up to the divergence the projection left.
                let keep = 1.0 - c64 * entering;
                let (most, least) = (own - low * keep, own - high * keep);
                let factor = if given > most && given > upwind {
                    (most - upwind) / (given - upwind)
                } else if given < least && given < upwind {
                    (least - upwind) / (given - upwind)
                } else {
                    1.0
                };
                limit[k] = factor.clamp(0.0, 1.0) as f32;
            }
        }
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row + 1..row + nx {
                if self.open_u[k] {
                    let from = if u[k] >= 0.0 { k - 1 } else { k };
                    if limit[from] < 1.0 {
                        let upwind = u[k] * d[from];
                        fa[k] = upwind + limit[from] * (fa[k] - upwind);
                    }
                }
            }
        }
        for j in 1..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                if self.open_v[k] {
                    let from = if v[k] >= 0.0 { k - w } else { k };
                    if limit[from] < 1.0 {
                        let upwind = v[k] * d[from];
                        fb[k] = upwind + limit[from] * (fb[k] - upwind);
                    }
                }
            }
        }
        let dye = &mut self.dye;
        for j in 0..ny {
            let row = (j + G) * w + G;
            for k in row..row + nx {
                if cell[k] {
                    dye[k] += c * (fa[k] - fa[k + 1] + fb[k] - fb[k + w]);
                }
            }
        }
        let area = (self.h as f64) * (self.h as f64);
        let scale = area * c as f64;
        let before = self.dye_total;
        let after = self.dye_sum();
        let crossed = scale * inward;
        let residual = after - before - crossed;
        let base = before.abs().max(scale * entered);
        let relative = if residual == 0.0 {
            0.0
        } else if base > 0.0 {
            residual.abs() / base
        } else {
            f64::INFINITY
        };
        self.dye_residual = self.dye_residual.max(relative);
        self.dye_drift += residual;
        self.dye_crossed += crossed;
        self.dye_total = after;
    }

    fn dye_sum(&self) -> f64 {
        let mut s = 0.0f64;
        for j in 0..self.ny {
            for i in 0..self.nx {
                let k = self.at(i, j);
                if self.cell[k] {
                    s += self.dye[k] as f64;
                }
            }
        }
        s * (self.h as f64) * (self.h as f64)
    }

    /// The checks of the tick just reached, and what they found put at its row, or kept for
    /// row 0 while the fluid is in its lead.
    fn record(&mut self) {
        let found = self.check();
        let lead = self.lead as u64;
        if self.tick < lead {
            let before = (lead - self.tick) as u32;
            for (kind, value) in found {
                let slot = &mut self.in_lead[(kind - finding::FLOW_NON_FINITE) as usize];
                // The worst: the largest value; a state that is not finite is found once.
                if slot.is_none_or(|(_, worst)| value > worst) {
                    *slot = Some((before, value));
                }
            }
            return;
        }
        let row = (self.tick - lead) as u32;
        if row == 0 {
            // What crosses the sides, and the drift, count from row 0: the lead's are not in them.
            self.dye_crossed = 0.0;
            self.dye_left = 0.0;
            self.dye_drift = 0.0;
        }
        let mut rows: Vec<([u32; 4], f32)> = found
            .into_iter()
            .map(|(kind, value)| ([row, kind, 0, 0], value))
            .collect();
        if row == 0 {
            for (n, slot) in self.in_lead.iter_mut().enumerate() {
                if let Some((before, value)) = slot.take() {
                    rows.push(([0, finding::FLOW_NON_FINITE + n as u32, before, 0], value));
                }
            }
        }
        rows.sort_by_key(|r| r.0);
        for (key, value) in rows {
            self.findings.push(key);
            self.finding_values.push(value);
        }
    }

    /// A tick's checks, of a state that is not finite, a speed over the limit and a divergence
    /// over the tolerance: what they found, as kinds and values. In the lead every tick above a
    /// limit is returned, so that the worst is kept; in the stay only one that rises above it.
    ///
    /// The speed is one signal read two ways.
    ///
    /// The substep rule bounds the speed's magnitude, which the momentum's stability rests on
    /// (the Adams-Bashforth analysis of [`substeps`]); it is read at the cells' centres
    /// ([`Fluid::max_speed`]) against the speed limit. A centre is the mean of its faces, so
    /// two opposite faces fast in opposite directions cancel there.
    ///
    /// The dye's update is unsplit, one flux-form step over a cell's four faces, so its upwind
    /// part keeps a cell's dye from going below 0 only while the cell's outflows together
    /// cross at most the whole cell in a step: two faces each crossing 0.6 of it would give
    /// 1.2 times what it holds. So a cell whose outflow speeds sum to more than `cell / step`
    /// is found too, the sum its value, which is then at least 2.5 times the speed limit. Both
    /// above, the larger is the value.
    ///
    /// No separate test reads the momentum at the faces. Its face value is third-order and
    /// unlimited, and in a flow whose faces outrun its centres (a checkerboard) it can grow
    /// before the centres show it; the growth raises the centres' speed until the centres'
    /// reading, or a state that is not finite, finds it.
    fn check(&mut self) -> Vec<(u32, f32)> {
        if self.broken {
            return Vec::new();
        }
        let (nx, ny, w) = (self.nx, self.ny, self.w);
        // The square of the fastest speed at a centre, and the largest sum of a cell's
        // outflow speeds.
        let mut top = 0.0f32;
        let mut outflow = 0.0f32;
        let mut div = 0.0f32;
        let mut finite = true;
        for j in 0..ny {
            for i in 0..nx {
                let k = (j + G) * w + i + G;
                if !self.cell[k] {
                    continue;
                }
                let a = 0.5 * (self.u[k] + self.u[k + 1]);
                let b = 0.5 * (self.v[k] + self.v[k + w]);
                let dv = self.u[k + 1] - self.u[k] + self.v[k + w] - self.v[k];
                finite &= a.is_finite() && b.is_finite() && self.dye[k].is_finite();
                top = top.max(a * a + b * b);
                let out = (-self.u[k]).max(0.0)
                    + self.u[k + 1].max(0.0)
                    + (-self.v[k]).max(0.0)
                    + self.v[k + w].max(0.0);
                outflow = outflow.max(out);
                div = div.max(dv.abs());
            }
        }
        if !finite {
            self.broken = true;
            self.max_speed = f32::NAN;
            self.divergence = f32::NAN;
            return vec![(finding::FLOW_NON_FINITE, f32::NAN)];
        }
        self.max_speed = top.sqrt();
        self.divergence = div / self.speed;
        // `cell / step`: an outflow that crosses the whole cell in a step.
        let crossing = self.h * 60.0 * self.substeps as f32;
        let speed = if outflow > crossing {
            (true, self.max_speed.max(outflow))
        } else {
            (self.max_speed > self.speed_limit, self.max_speed)
        };
        let in_lead = self.tick < self.lead as u64;
        let mut found = Vec::new();
        for (n, (kind, (above, value))) in [
            (finding::FLOW_SPEED, speed),
            (
                finding::FLOW_DIVERGENCE,
                (self.divergence > self.settings.tolerance, self.divergence),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if above && (in_lead || !self.above[n]) {
                found.push((kind, value));
            }
            self.above[n] = above;
        }
        found
    }

    /// Where the region is: its lower left corner.
    pub fn origin(&self) -> [f32; 2] {
        self.origin
    }
}

/// How a side's kind sets the ghosts of the velocity normal to it and along it.
#[derive(Clone, Copy)]
enum Normal {
    /// No flow through: the ghosts mirror the inside with the sign changed.
    Odd,
    /// The ghosts repeat the side's own face.
    Flat,
}

#[derive(Clone, Copy)]
enum Tangent {
    /// No slip against a wall moving at a speed.
    Moving(f32),
    Even,
    Odd,
    Flat,
}

/// A side's ghost rules, its wall's speed at `scale` of the declared one.
fn rules(side: &Side, scale: f32) -> (Normal, Tangent) {
    match side {
        Side::Wall { speed } => (Normal::Odd, Tangent::Moving(*speed * scale)),
        Side::Slip => (Normal::Odd, Tangent::Even),
        Side::Inflow { .. } => (Normal::Flat, Tangent::Odd),
        Side::Outflow => (Normal::Flat, Tangent::Flat),
    }
}

fn normal_ghosts(a: &mut [f32], rule: Normal, side: usize, ghosts: [usize; 2], inside: [usize; 2]) {
    match rule {
        Normal::Odd => {
            a[ghosts[0]] = -a[inside[0]];
            a[ghosts[1]] = -a[inside[1]];
        }
        Normal::Flat => {
            a[ghosts[0]] = a[side];
            a[ghosts[1]] = a[side];
        }
    }
}

fn tangent_ghosts(a: &mut [f32], rule: Tangent, ghosts: [usize; 2], inside: [usize; 2]) {
    match rule {
        Tangent::Moving(s) => {
            a[ghosts[0]] = 2.0 * s - a[inside[0]];
            a[ghosts[1]] = 2.0 * s - a[inside[1]];
        }
        Tangent::Even => {
            a[ghosts[0]] = a[inside[0]];
            a[ghosts[1]] = a[inside[1]];
        }
        Tangent::Odd => {
            a[ghosts[0]] = -a[inside[0]];
            a[ghosts[1]] = -a[inside[1]];
        }
        Tangent::Flat => {
            a[ghosts[0]] = a[inside[0]];
            a[ghosts[1]] = a[inside[0]];
        }
    }
}

/// Each connected set's mean taken out of the finest level's right-hand side (`rhs`) or its
/// solution.
fn remove_means(fine: &mut Level, label: &[u32], sets: &[Set], rhs: bool) {
    let (nx, ny) = (fine.nx, fine.ny);
    let mut sums = vec![0.0f64; sets.len()];
    for j in 0..ny {
        for i in 0..nx {
            let id = label[i + j * nx];
            if id != NONE {
                let k = fine.at(i, j);
                sums[id as usize] += if rhs { fine.rhs[k] } else { fine.x[k] } as f64;
            }
        }
    }
    let means: Vec<f32> = sums
        .iter()
        .zip(sets)
        .map(|(s, set)| (s / set.cells as f64) as f32)
        .collect();
    for j in 0..ny {
        for i in 0..nx {
            let id = label[i + j * nx];
            if id != NONE {
                let k = fine.at(i, j);
                let a = if rhs { &mut fine.rhs } else { &mut fine.x };
                a[k] -= means[id as usize];
            }
        }
    }
}

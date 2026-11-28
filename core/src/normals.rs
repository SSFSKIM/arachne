//! Smooth normals across a surface's uv grid: the soft light's normals at the corners of a face
//! group's faces ([`corner_normals`]), decided from the face group's own points.
//!
//! A face of CE's surface is four straight cubics through its corners (`Surface`'s
//! `set_points_as_corners`), corner `k` at point `4k`, its (u, v) indices `(i, j)` naming grid
//! vertices `(i, j)`, `(i + 1, j)`, `(i + 1, j + 1)` and `(i, j + 1)` in corner order. The indices
//! say which corners could be one vertex; whether the grid's edges meet (a closed seam, a pole)
//! they do not say, since an open sheet and a sphere share one index grid. So the points decide:
//!
//! - the grid's first and last columns are one where every pair of their corners lies within
//!   [`WELD`] of the face group's extent (a closed seam, its corners differing in their last bits),
//!   and likewise its first and last rows; an open sheet's edges, far apart, stay apart;
//! - a grid line (a row or a column) whose corners all lie within that of one another is a pole
//!   (a sphere's, a cone's apex): one vertex;
//! - a corner joins its grid vertex only where it lies within that of the vertex's first corner,
//!   so a face moved apart from its neighbours keeps its own normal.
//!
//! A vertex's normal is the sum of the area vectors of the faces meeting there, each once,
//! normalized: smooth across the grid, and at a pole the direction the faces around it face
//! together. A face outside the grid's layout (another number of points, indices outside the grid)
//! takes its own normal at all four corners: flat.

use std::collections::{BTreeMap, HashMap};

use crate::xf::FaceGroup;

type V3 = [f64; 3];

/// How close, as a share of the face group's extent, corners lie to be one vertex where the
/// grid's edges may meet.
pub const WELD: f64 = 1e-9;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `v` made unit, or the zero vector where it has no direction.
fn unit(v: V3) -> V3 {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm > 0.0 && norm.is_finite() {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    } else {
        [0.0; 3]
    }
}

/// Whether `a` and `b` lie within `tol` of each other in every coordinate.
fn near(a: V3, b: V3, tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

/// The corners of a face in CE's layout for a uv face: four cubics, corner `k` at point `4k`.
pub fn face_corners(points: &[V3]) -> Option<[V3; 4]> {
    (points.len() == 16).then(|| [points[0], points[4], points[8], points[12]])
}

/// A face's area vector: for four corners, half the cross product of its diagonals; for any other
/// outline, Newell's normal over its points.
fn area_vector(points: &[V3]) -> V3 {
    match face_corners(points) {
        Some(c) => cross(sub(c[2], c[0]), sub(c[3], c[1])).map(|v| v / 2.0),
        None => match points.first() {
            Some(first) => crate::depth::newell(points, *first),
            None => [0.0; 3],
        },
    }
}

/// The widest of the points' extents along the three axes.
fn extent(points: &[V3]) -> f64 {
    (0..3)
        .map(|k| {
            let (lo, hi) = points
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(p[k]), hi.max(p[k]))
                });
            hi - lo
        })
        .fold(0.0, f64::max)
}

/// Disjoint sets of grid vertices.
struct Sets(Vec<usize>);

impl Sets {
    fn root(&mut self, mut v: usize) -> usize {
        while self.0[v] != v {
            self.0[v] = self.0[self.0[v]];
            v = self.0[v];
        }
        v
    }

    /// Joins the sets of `a` and `b`, the lower root ruling, so the result does not depend on the
    /// order of joins.
    fn join(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.root(a), self.root(b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            self.0[hi] = lo;
        }
    }
}

/// A face's corners where it lies in its group's grid: CE's layout for a uv face (16 points,
/// [`face_corners`]) at indices inside the grid. The one rule for which faces are smooth: such a
/// face is lit by its four corner normals across it; any other is flat, one share by its own
/// normal.
pub fn grid_corners(points: &[V3], uv: [u32; 2], grid: [u32; 2]) -> Option<[V3; 4]> {
    if uv[0] < grid[0] && uv[1] < grid[1] {
        face_corners(points)
    } else {
        None
    }
}

/// The normals the soft light lights each face of a face group by at its four corners, in face
/// order, four per face (corner `k` at the face's point `4k`), from `world`, the face group's
/// points placed in the world: smooth across the grid, welded at a closed seam and joined at a
/// pole (the module's rules). The zero vector where the faces meeting at a corner cancel and the
/// face has no direction of its own. Only the grid vertices the faces name are held, so the cost
/// follows the faces, however large the grid it states.
pub fn corner_normals(world: &[V3], faces: &FaceGroup) -> Vec<V3> {
    let n = faces.uv.len();
    if n == 0 {
        return Vec::new();
    }
    let runs: Vec<&[V3]> = (0..n).map(|i| &world[faces.run(world.len(), i)]).collect();
    let areas: Vec<V3> = runs.iter().map(|p| area_vector(p)).collect();
    let [nu, nv] = faces.grid;
    // The grid vertices the faces name, each once, in the order the faces first name them, and
    // each one's position: its first face's corner there.
    let mut index: HashMap<(u32, u32), usize> = HashMap::new();
    let mut names: Vec<(u32, u32)> = Vec::new();
    let mut at: Vec<V3> = Vec::new();
    // Each face in the grid: its corners and the grid vertices they name.
    let gridded: Vec<Option<([V3; 4], [usize; 4])>> = (0..n)
        .map(|f| {
            let corners = grid_corners(runs[f], faces.uv[f], faces.grid)?;
            let [i, j] = faces.uv[f];
            let named = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let ids = std::array::from_fn(|k| {
                *index.entry(named[k]).or_insert_with(|| {
                    names.push(named[k]);
                    at.push(corners[k]);
                    names.len() - 1
                })
            });
            Some((corners, ids))
        })
        .collect();
    let tol = WELD * extent(world);
    let mut sets = Sets((0..at.len()).collect());
    // The first and last columns (rows) weld where every pair of their corners present lies within
    // the tolerance, and at least one pair is present.
    let weld = |sets: &mut Sets, pairs: Vec<(usize, usize)>| {
        if !pairs.is_empty() && pairs.iter().all(|&(a, b)| near(at[a], at[b], tol)) {
            for (a, b) in pairs {
                sets.join(a, b);
            }
        }
    };
    // Each vertex of the first column (row) and its partner in the last, where both are named.
    let (mut columns_pairs, mut rows_pairs) = (Vec::new(), Vec::new());
    for (a, &(i, j)) in names.iter().enumerate() {
        if i == 0
            && let Some(&b) = index.get(&(nu, j))
        {
            columns_pairs.push((a, b));
        }
        if j == 0
            && let Some(&b) = index.get(&(i, nv))
        {
            rows_pairs.push((a, b));
        }
    }
    if nu > 0 {
        weld(&mut sets, columns_pairs);
    }
    if nv > 0 {
        weld(&mut sets, rows_pairs);
    }
    // A grid line whose corners present all lie within the tolerance of one another is a pole.
    let mut rows: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    let mut columns: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    for (v, &(i, j)) in names.iter().enumerate() {
        rows.entry(j).or_default().push((i, v));
        columns.entry(i).or_default().push((j, v));
    }
    for mut line in rows.into_values().chain(columns.into_values()) {
        if line.len() < 2 {
            continue;
        }
        line.sort_unstable();
        let spread_ok = (0..3).all(|k| {
            let (lo, hi) = line
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(_, v)| {
                    (lo.min(at[v][k]), hi.max(at[v][k]))
                });
            hi - lo <= tol
        });
        if spread_ok {
            for w in line.windows(2) {
                sets.join(w[0].1, w[1].1);
            }
        }
    }
    // Which set each face corner joins, where it lies on its vertex.
    let joined: Vec<[Option<usize>; 4]> = gridded
        .iter()
        .map(|g| match g {
            Some((corners, ids)) => std::array::from_fn(|k| {
                near(corners[k], at[ids[k]], tol).then(|| sets.root(ids[k]))
            }),
            None => [None; 4],
        })
        .collect();
    // Each set's sum of the area vectors of the faces meeting there, each face once, in face
    // order.
    let mut sums: Vec<V3> = vec![[0.0; 3]; at.len()];
    for (f, roots) in joined.iter().enumerate() {
        for k in 0..4 {
            if let Some(r) = roots[k]
                && !roots[..k].contains(&Some(r))
            {
                sums[r] = add(sums[r], areas[f]);
            }
        }
    }
    let mut out = Vec::with_capacity(4 * n);
    for f in 0..n {
        let own = unit(areas[f]);
        for root in joined[f] {
            let smooth = root.map(|r| unit(sums[r])).unwrap_or([0.0; 3]);
            out.push(if smooth == [0.0; 3] { own } else { smooth });
        }
    }
    out
}

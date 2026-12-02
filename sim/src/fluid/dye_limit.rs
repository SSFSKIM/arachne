//! A cell in a flow along the diagonal, crossing a third of a cell along each axis in a step, its
//! two upwind neighbours and theirs empty and its two downwind neighbours full. Each outgoing
//! face, limited along its own axis, carries 0.16 of the cell's 0.1 at a third of a cell, and
//! nothing comes in: the two faces together would give more than the cell holds, and leave it at
//! -0.0067. The same stencil with the dye turned over (`1 - d`) would leave it at 1.0067. One
//! step of the dye's update keeps both within [0, 1] and the total where it was.

use super::*;

const AT: (usize, usize) = (8, 8);

/// A closed square of slip walls, 16 by 16 cells, its open faces all carrying one flow along the
/// diagonal that crosses a third of a cell along each axis in a step (divergence-free away from
/// the walls), its dye the value given at each cell given and 0 elsewhere.
fn diagonal(cells: &[((usize, usize), f32)]) -> Fluid {
    let spec = Spec {
        cells: [16, 16],
        cell: 1.0 / 16.0,
        origin: [0.0, 0.0],
        viscosity: 1e-4,
        speed: 1.0,
        length: 1.0,
        speed_limit: 2.0,
        sides: [Side::Slip, Side::Slip, Side::Slip, Side::Slip],
        obstacles: Vec::new(),
        dye: Vec::new(),
        velocity: None,
        lead: 0,
        settings: Settings::default(),
    };
    let mut f = Fluid::new(spec).expect("a fluid");
    let speed = (1.0 / 3.0) / (f.dt / f.h);
    for k in 0..f.u.len() {
        if f.open_u[k] {
            f.u[k] = speed;
        }
        if f.open_v[k] {
            f.v[k] = speed;
        }
    }
    for &((i, j), value) in cells {
        let k = f.at(i, j);
        f.dye[k] = value;
    }
    f.dye_total = f.dye_sum();
    f
}

/// One step of the dye's update: the centre cell's value, the smallest and largest of all, the
/// total before and after, and the step's residual relative to the total.
fn one_step(cells: &[((usize, usize), f32)]) -> (f32, f32, f32, f64, f64, f64) {
    let mut f = diagonal(cells);
    let before = f.dye_total();
    f.carry_dye();
    let (low, high) = f.dye_extremes();
    let centre = f.dye_at(AT.0, AT.1);
    (centre, low, high, before, f.dye_total(), f.dye_residual())
}

fn check(what: &str, cells: &[((usize, usize), f32)]) {
    let (centre, low, high, before, after, residual) = one_step(cells);
    println!(
        "{what}: the centre {centre}; the dye in [{low}, {high}] (bound [0, 1] within 1e-6, \
         f32's rounding); total {before} then {after}, residual {residual:.2e} (bound 1e-6)"
    );
    assert!(
        low >= -1e-6 && high <= 1.0 + 1e-6,
        "{what}: the dye left [0, 1]: [{low}, {high}]"
    );
    assert!(residual <= 1e-6, "{what}: the dye's residual {residual}");
}

#[test]
fn a_cell_whose_two_outgoing_faces_would_give_more_than_it_holds_stays_at_or_above_0() {
    let (i, j) = AT;
    check(
        "0.1 between empty and full",
        &[((i, j), 0.1), ((i + 1, j), 1.0), ((i, j + 1), 1.0)],
    );
}

#[test]
fn the_same_cell_turned_over_stays_at_or_below_1() {
    let (i, j) = AT;
    check(
        "0.9 between full and empty",
        &[
            ((i, j), 0.9),
            ((i - 1, j), 1.0),
            ((i - 2, j), 1.0),
            ((i, j - 1), 1.0),
            ((i, j - 2), 1.0),
        ],
    );
}

//! The fluid: its scheme conserves dye, decays at the viscous rate and sheds eddies past a round
//! obstacle at the frequency the physics gives; its bytes are the same however it is stepped;
//! what it finds is put at the row it happened; and what it cannot compute it refuses by name.
//!
//! Each measured case prints its criterion and what it measured.

#![allow(clippy::needless_range_loop)]

mod common;
#[path = "../examples/probe/fluid.rs"]
mod probe;

use std::f64::consts::PI;

use arachne_sim::ShapeKind;
use arachne_sim::fluid::{
    CELL_LIMIT, CFL, DECLARATION_LAYOUT, DIFF, DIV_TOL, Fluid, MAX_SUBSTEPS, Region, START_RAMP,
    Settings, Side, Spec, finding,
};
use common::{TICK, f, report};

const NAN_BITS: u32 = 0x7fc0_0000;

fn region(kind: ShapeKind, x: f64, y: f64) -> Region {
    Region {
        kind,
        position: [f(x), f(y)],
        angle: 0.0,
    }
}

fn ball(radius: f64) -> ShapeKind {
    ShapeKind::Ball { radius: f(radius) }
}

fn cuboid(hx: f64, hy: f64) -> ShapeKind {
    ShapeKind::Cuboid {
        half_extents: vec![f(hx), f(hy)],
    }
}

fn slip() -> [Side; 4] {
    [Side::Slip, Side::Slip, Side::Slip, Side::Slip]
}

fn base(
    cells: [u32; 2],
    cell: f64,
    viscosity: f64,
    speed: f64,
    limit: f64,
    sides: [Side; 4],
) -> Spec {
    Spec {
        cells,
        cell: f(cell),
        origin: [0.0, 0.0],
        viscosity: f(viscosity),
        speed: f(speed),
        length: 1.0,
        speed_limit: f(limit),
        sides,
        obstacles: Vec::new(),
        dye: Vec::new(),
        velocity: None,
        lead: 0,
        settings: Settings::default(),
    }
}

fn fluid(spec: Spec) -> Fluid {
    Fluid::new(spec).expect("a fluid")
}

fn refusal(spec: Spec) -> String {
    match Fluid::new(spec) {
        Err(e) => e.0,
        Ok(_) => panic!("the declaration was accepted"),
    }
}

/// `u = U sin(kx) cos(ky)`, `v = -U cos(kx) sin(ky)`, `k = pi / side`, on the faces of an `n` by
/// `n` square of side `side`: divergence-free, and tangent to slip walls on its sides.
fn cellular(n: usize, side: f64, speed: f64) -> (Vec<f32>, Vec<f32>) {
    let h = side / n as f64;
    let k = PI / side;
    let mut us = vec![0.0f32; (n + 1) * n];
    let mut vs = vec![0.0f32; n * (n + 1)];
    for i in 0..=n {
        for j in 0..n {
            let (x, y) = (i as f64 * h, (j as f64 + 0.5) * h);
            us[i * n + j] = f(speed * libm::sin(k * x) * libm::cos(k * y));
        }
    }
    for i in 0..n {
        for j in 0..=n {
            let (x, y) = ((i as f64 + 0.5) * h, j as f64 * h);
            vs[i * (n + 1) + j] = f(-speed * libm::cos(k * x) * libm::sin(k * y));
        }
    }
    (us, vs)
}

/// What a run of ticks saw: the dye's smallest and largest values and the largest divergence
/// measure, over every tick from the declaration on.
struct Seen {
    low: f32,
    high: f32,
    divergence: f32,
}

fn run(fl: &mut Fluid, ticks: usize) -> Seen {
    let (mut low, mut high) = fl.dye_extremes();
    let mut divergence = fl.divergence();
    for _ in 0..ticks {
        fl.step();
        let (a, b) = fl.dye_extremes();
        low = low.min(a);
        high = high.max(b);
        divergence = divergence.max(fl.divergence());
    }
    Seen {
        low,
        high,
        divergence,
    }
}

/// A closed square of slip walls stirred by one cell of rotation, its dye a disc a quarter of
/// the region wide, or one cell.
fn dye_closed(one_cell: bool) {
    let n = 64;
    let h = 1.0 / n as f64;
    let dye = if one_cell {
        vec![(region(cuboid(h / 4.0, h / 4.0), 40.5 * h, 46.5 * h), 1.0)]
    } else {
        vec![(region(ball(0.125), 0.5, 0.72), 1.0)]
    };
    let mut fl = fluid(Spec {
        dye,
        velocity: Some(cellular(n, 1.0, 0.5)),
        ..base([64, 64], h, 0.001, 0.5, 1.0, slip())
    });
    let total = fl.dye_total();
    let seen = run(&mut fl, 600);
    let residual = fl.dye_residual();
    let drift = fl.dye_drift() / total;
    let what = if one_cell { "one cell" } else { "a blob" };
    let (low, high) = (seen.low, seen.high);
    println!(
        "dye closed, {what}: residual {residual:.2e} a step (bound 1e-6); drift {drift:.2e} of \
         the total; range [{low}, {high}] (declared [0, 1], margin 0.01); divergence {:.2e} \
         (tolerance {DIV_TOL})",
        seen.divergence
    );
    assert!(residual <= 1e-6, "the dye's residual {residual}");
    assert!(
        low >= -0.01 && high <= 1.01,
        "the dye left [0, 1]: {low}, {high}"
    );
    assert!(seen.divergence <= DIV_TOL);
    assert!(fl.findings().is_empty(), "found {:?}", fl.findings());
}

#[test]
fn dye_is_conserved_in_a_closed_region() {
    dye_closed(false);
}

#[test]
fn one_cell_of_dye_is_conserved_in_a_closed_region() {
    dye_closed(true);
}

/// A channel with a banded inflow on the left, an outflow on the right and slip walls, started
/// at rest, past `obstacle`.
fn channel(obstacle: Region) -> Spec {
    let sides = [
        Side::Inflow {
            speed: 1.0,
            dye: vec![[0.375, 0.625, 1.0]],
        },
        Side::Outflow,
        Side::Slip,
        Side::Slip,
    ];
    Spec {
        obstacles: vec![obstacle],
        ..base([128, 32], 1.0 / 32.0, 0.005, 1.0, 2.0, sides)
    }
}

#[test]
fn dye_is_conserved_with_the_sides_counted_and_the_sides_balance_from_rest() {
    let mut fl = fluid(channel(region(cuboid(0.125, 0.125), 1.0, 0.5)));
    let seen = run(&mut fl, 600);
    let residual = fl.dye_residual();
    let balance = fl.side_balance();
    let left = fl.dye_left();
    let entered = fl.dye_crossed() + left;
    let (low, high) = (seen.low, seen.high);
    println!(
        "dye channel: residual {residual:.2e} a step (bound 1e-6); entered {entered:.4}, left \
         {left:.4}; range [{low}, {high}] (margin 0.01); outflow against inflow, largest \
         relative difference {balance:.2e} over every step (bound 1e-6); divergence {:.2e}",
        seen.divergence
    );
    assert!(residual <= 1e-6, "the dye's residual {residual}");
    assert!(
        low >= -0.01 && high <= 1.01,
        "the dye left [0, 1]: {low}, {high}"
    );
    assert!(
        balance <= 1e-6,
        "the outflow is off the inflow by {balance}"
    );
    assert!(left > 0.0, "no dye reached the outflow");
    assert!(seen.divergence <= DIV_TOL);
    assert!(fl.findings().is_empty(), "found {:?}", fl.findings());
}

#[test]
fn an_obstacle_across_the_channel_is_refused() {
    let message = refusal(channel(region(cuboid(0.125, 0.6), 2.0, 0.5)));
    println!("an obstacle across the channel: {message}");
    assert!(
        message.contains("inflow faces and 0 outflow faces"),
        "{message}"
    );
}

/// The divergence-free mode of two cells' wavelength, from a checkerboard stream function, in a
/// closed square whose viscosity sets the step count; the energy after each of 20 ticks.
fn grid_scale(diff: f64) -> (Fluid, Vec<f64>) {
    let n = 32usize;
    let h = 1.0 / n as f64;
    let a = 0.01 * h;
    let psi = |i: usize, j: usize| {
        if i == 0 || j == 0 || i == n || j == n {
            0.0
        } else if (i + j).is_multiple_of(2) {
            a
        } else {
            -a
        }
    };
    let mut us = vec![0.0f32; (n + 1) * n];
    let mut vs = vec![0.0f32; n * (n + 1)];
    for i in 0..=n {
        for j in 0..n {
            us[i * n + j] = f((psi(i, j + 1) - psi(i, j)) / h);
        }
    }
    for i in 0..n {
        for j in 0..=n {
            vs[i * (n + 1) + j] = f(-(psi(i + 1, j) - psi(i, j)) / h);
        }
    }
    let mut fl = fluid(Spec {
        velocity: Some((us, vs)),
        settings: Settings {
            diff: f(diff),
            ..Settings::default()
        },
        ..base([32, 32], h, 0.01, 0.02, 0.08, slip())
    });
    let mut energies = vec![fl.kinetic_energy()];
    for _ in 0..20 {
        fl.step();
        energies.push(fl.kinetic_energy());
    }
    (fl, energies)
}

fn rises(energies: &[f64]) -> usize {
    energies.windows(2).filter(|e| e[1] >= e[0]).count()
}

#[test]
fn the_grid_scale_mode_decays_at_every_tick() {
    let (fl, energies) = grid_scale(DIFF as f64);
    let rose = rises(&energies);
    let steps = fl.substeps();
    println!(
        "grid scale, diff {DIFF}: {steps} steps a tick; ticks whose energy did not fall {rose} \
         of 20; energy after 20 ticks {:.2e} of its start",
        energies[20] / energies[0]
    );
    // The diffusion term sets the count: 0.01 / (diff h^2) against 0.08 / (cfl h), a tick each.
    assert_eq!(steps, 2);
    assert!(
        energies.iter().all(|e| e.is_finite()),
        "an energy is not finite: {energies:?}"
    );
    assert!(
        energies.windows(2).all(|e| e[1] < e[0]),
        "the energy did not fall at every tick: {energies:?}"
    );
    assert_eq!(rose, 0);
}

#[test]
fn a_diffusion_constant_past_the_time_scheme_s_limit_lets_the_same_mode_grow() {
    // The control: the case above is one a looser rule fails.
    let (fl, energies) = grid_scale(0.2);
    let rose = rises(&energies);
    println!(
        "grid scale, diff 0.2: {} step a tick; ticks whose energy grew {rose} of 20",
        fl.substeps()
    );
    assert!(rose >= 15, "the control did not grow: {energies:?}");
}

/// The momentum scheme's symbols at a wavenumber `t` per cell along one axis: the third-order
/// upwind face value's (`up3`, `(2 c + 5 b - a) / 6` at a face for a flow to +x, so a cell's
/// difference of its two faces is `(2 e^{it} + 3 - 6 e^{-it} + e^{-2it}) / 6` of its value), as
/// its real and imaginary parts; and the centred second difference's, `4 sin^2(t / 2)`.
fn symbols(t: f64) -> (f64, f64, f64) {
    let (c, s) = (libm::cos(t), libm::sin(t));
    let (c2, s2) = (libm::cos(2.0 * t), libm::sin(2.0 * t));
    let half = libm::sin(t / 2.0);
    (
        (3.0 - 4.0 * c + c2) / 6.0,
        (8.0 * s - s2) / 6.0,
        4.0 * half * half,
    )
}

/// The largest modulus of the roots of the two-step Adams-Bashforth form, `r^2 - (1 + 1.5 z) r
/// + 0.5 z = 0`, for the linearised momentum scheme at a mode whose symbols along x and y are
/// `x` and `y`: `z = -(cx S(tx) + cy S(ty)) - nu (L(tx) + L(ty))`, `cx` and `cy` the cell
/// crossings of a step along each axis, `nu` the step's `viscosity * step / cell^2`.
fn amplification(cx: f64, cy: f64, nu: f64, x: (f64, f64, f64), y: (f64, f64, f64)) -> f64 {
    let (zr, zi) = (
        -(cx * x.0 + cy * y.0) - nu * (x.2 + y.2),
        -(cx * x.1 + cy * y.1),
    );
    let (br, bi) = (1.0 + 1.5 * zr, 1.5 * zi);
    let (dr, di) = (br * br - bi * bi - 2.0 * zr, 2.0 * br * bi - 2.0 * zi);
    let m = (dr * dr + di * di).sqrt();
    let (qr, qi) = (
        ((m + dr) / 2.0).max(0.0).sqrt(),
        ((m - dr) / 2.0).max(0.0).sqrt(),
    );
    let qi = if di < 0.0 { -qi } else { qi };
    let modulus = |a: f64, b: f64| (a * a + b * b).sqrt();
    modulus((br + qr) / 2.0, (bi + qi) / 2.0).max(modulus((br - qr) / 2.0, (bi - qi) / 2.0))
}

#[test]
fn the_substep_rule_keeps_the_momentum_scheme_stable_in_every_direction() {
    // At the rule's edge a step crosses `cfl f` of a cell at the speed limit and takes `diff (1
    // - f)` of the viscous bound, for `f` from 0 to 1; a slower flow crosses less. Every mode
    // of 64 by 64 wavenumbers, every direction from +x to +y by 5 degrees (the others are the
    // same modes turned), and speeds from 0 to the limit by fifths.
    let n = 64;
    let modes: Vec<_> = (0..n)
        .map(|p| symbols(2.0 * PI * p as f64 / n as f64))
        .collect();
    let worst = |cfl: f64| {
        let mut worst = (0.0f64, 0.0, 0.0);
        for tenth in 0..=10 {
            let part = tenth as f64 / 10.0;
            let nu = DIFF as f64 * (1.0 - part);
            for fifth in 0..=5 {
                let speed = cfl * part * fifth as f64 / 5.0;
                for step in 0..=18 {
                    let angle = PI / 2.0 * step as f64 / 18.0;
                    let (cx, cy) = (speed * libm::cos(angle), speed * libm::sin(angle));
                    for x in &modes {
                        for y in &modes {
                            let r = amplification(cx, cy, nu, *x, *y);
                            if r > worst.0 {
                                worst = (r, part, angle.to_degrees());
                            }
                        }
                    }
                }
            }
        }
        worst
    };
    let (held, at_half) = (worst(CFL as f64), worst(0.5));
    // A mode four cells long along each axis, in a flow at 45 degrees at a step's crossing of
    // half a cell.
    let quarter = symbols(PI / 2.0);
    let diagonal = 0.5 * std::f64::consts::FRAC_1_SQRT_2;
    let grows = amplification(diagonal, diagonal, 0.0, quarter, quarter);
    println!(
        "the momentum scheme's largest root: {:.12} at cfl {CFL} (bound 1 + 1e-9); {:.4} at \
         cfl 0.5, at {:.0} degrees with f {}; the four-cell mode at 45 degrees at 0.5 grows by \
         {grows:.4} a step",
        held.0, at_half.0, at_half.2, at_half.1
    );
    assert!(held.0 <= 1.0 + 1e-9, "unstable at cfl {CFL}: {held:?}");
    assert!(at_half.0 > 1.0, "stable at cfl 0.5: {at_half:?}");
    assert!(grows > 1.0, "the four-cell diagonal mode at 0.5: {grows}");
}

#[test]
fn a_taylor_green_vortex_decays_at_the_viscous_rate() {
    // A square of side 2 with slip walls, U = 1, nu = 0.01: its kinetic energy falls as
    // exp(-4 nu k^2 t), k = pi / 2, fitted over 1,200 ticks.
    let (n, side, nu) = (64, 2.0, 0.01);
    let mut fl = fluid(Spec {
        velocity: Some(cellular(n, side, 1.0)),
        ..base([n as u32, n as u32], side / n as f64, nu, 1.0, 2.0, slip())
    });
    let mut energies = vec![fl.kinetic_energy()];
    for _ in 0..1200 {
        fl.step();
        energies.push(fl.kinetic_energy());
    }
    let m = energies.len() as f64;
    let (mut st, mut sl, mut stt, mut stl) = (0.0, 0.0, 0.0, 0.0);
    for (i, e) in energies.iter().enumerate() {
        let t = i as f64 * TICK;
        let l = libm::log(*e);
        st += t;
        sl += l;
        stt += t * t;
        stl += t * l;
    }
    let slope = (m * stl - st * sl) / (m * stt - st * st);
    let k = PI / side;
    let expected = 4.0 * nu * k * k;
    let ratio = -slope / expected;
    let ok = (ratio - 1.0).abs() <= 0.02;
    report(
        "taylor-green 64",
        &format!("4 nu k^2 = {expected:.5}/s"),
        "measured rate over closed form",
        ratio,
        "0.98 to 1.02",
        ok,
    );
    assert!(ok, "the decay rate is {ratio} of the closed form's");
    assert!(fl.findings().is_empty(), "found {:?}", fl.findings());
}

/// The rule, from the same stored numbers: `max(1, ceil((limit / (cfl cell) + nu / (diff
/// cell^2)) / 60))`.
fn rule(spec: &Spec) -> u32 {
    let h = spec.cell as f64;
    let s = &spec.settings;
    let terms = spec.speed_limit as f64 / (s.cfl as f64 * h)
        + spec.viscosity as f64 / (s.diff as f64 * h * h);
    (terms / 60.0).ceil().max(1.0) as u32
}

#[test]
fn the_substep_count_follows_the_rule_from_the_declaration() {
    let closed = |cell: f64, nu: f64, limit: f64| base([32, 32], cell, nu, 1.0, limit, slip());
    for (what, spec, expected) in [
        ("slow and thin", closed(0.1, 1e-4, 0.1), 1),
        // The advection term the larger: 200 against 43 (the round obstacle's flow at 150).
        ("set by its speed", closed(0.025, 0.4 / 150.0, 2.0), 5),
        // The diffusion term the larger: 102.4 against 6.4.
        ("set by its viscosity", closed(1.0 / 32.0, 0.01, 0.08), 2),
    ] {
        let steps = fluid(spec.clone()).substeps();
        println!("substeps, {what}: {steps}, the rule's {}", rule(&spec));
        assert_eq!(steps, rule(&spec), "{what}");
        assert_eq!(steps, expected, "{what}");
    }
    let message = refusal(closed(0.001, 1e-4, 10.0));
    println!("substeps over {MAX_SUBSTEPS}: {message}");
    assert!(
        message.contains(&format!("more than {MAX_SUBSTEPS}")),
        "{message}"
    );
    assert!(message.contains("speed limit 10"), "{message}");
    assert_eq!((CFL, DIFF), (0.4, 0.1));
}

#[test]
fn what_a_fluid_cannot_compute_is_refused_with_its_numbers() {
    let closed = || base([32, 32], 1.0 / 32.0, 0.01, 1.0, 2.0, slip());
    let cases: Vec<(&str, Spec, &str)> = vec![
        (
            "cell counts",
            Spec {
                cells: [100, 30],
                ..closed()
            },
            "not 100 by 30; the nearest: 96 or 104 along x, 24 or 32 along y",
        ),
        (
            "a cell",
            Spec {
                cell: 0.0,
                ..closed()
            },
            "cell is positive and finite, not 0",
        ),
        (
            "a viscosity",
            Spec {
                viscosity: -1.0,
                ..closed()
            },
            "viscosity is positive and finite, not -1",
        ),
        (
            "a speed",
            Spec {
                speed: f32::NAN,
                ..closed()
            },
            "speed is positive and finite, not NaN",
        ),
        (
            "an inflow without an outflow",
            Spec {
                sides: [
                    Side::Inflow {
                        speed: 1.0,
                        dye: Vec::new(),
                    },
                    Side::Slip,
                    Side::Slip,
                    Side::Slip,
                ],
                ..closed()
            },
            "1 inflow sides and 0 outflow sides",
        ),
        (
            "an inflow's dye below 0",
            Spec {
                sides: [
                    Side::Inflow {
                        speed: 1.0,
                        dye: vec![[0.0, 0.5, 1.0], [0.5, 1.0, -0.25]],
                    },
                    Side::Outflow,
                    Side::Slip,
                    Side::Slip,
                ],
                ..closed()
            },
            "an inflow's dye is a concentration, 0 or more, not -0.25",
        ),
        (
            "a dye region's value below 0",
            Spec {
                dye: vec![
                    (region(ball(0.1), 0.5, 0.5), 1.0),
                    (region(ball(0.1), 0.25, 0.5), -0.5),
                ],
                ..closed()
            },
            "dye region 1's value is a concentration, 0 or more, not -0.5",
        ),
        (
            "an obstacle on an open side",
            Spec {
                obstacles: vec![region(ball(0.1), 4.0, 0.5)],
                ..channel(region(ball(0.1), 2.0, 0.5))
            },
            "obstacle 0 reaches the right side",
        ),
        (
            "a ball a quarter of a cell across, centred on the outflow's edge between two cells' \
             centres",
            Spec {
                obstacles: vec![region(ball(0.25 / 32.0), 4.0, 0.5)],
                ..channel(region(ball(0.1), 2.0, 0.5))
            },
            "obstacle 0 reaches the right side",
        ),
        (
            "a ball smaller than a cell between cells' centres",
            Spec {
                obstacles: vec![
                    region(ball(0.1), 0.25, 0.25),
                    region(ball(0.25 / 32.0), 0.5, 0.5),
                ],
                ..closed()
            },
            "obstacle 1 covers no cell's centre",
        ),
        (
            "an obstacle outside the region",
            Spec {
                obstacles: vec![region(ball(0.1), 3.0, 0.5)],
                ..closed()
            },
            "obstacle 0 covers no cell's centre",
        ),
        (
            "no fluid cell",
            Spec {
                obstacles: vec![region(cuboid(2.0, 2.0), 0.5, 0.5)],
                ..closed()
            },
            "cover every one of the fluid's 32 by 32 cells",
        ),
        (
            "a start in motion of the wrong size",
            Spec {
                velocity: Some((vec![0.0; 10], vec![0.0; 10])),
                ..closed()
            },
            "has 10 x velocities and 10 y velocities; a fluid of 32 by 32 cells takes 1056 and \
             1056",
        ),
        (
            "a hull on one line",
            Spec {
                obstacles: vec![Region {
                    kind: ShapeKind::ConvexHull {
                        points: vec![0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
                    },
                    position: [0.5, 0.5],
                    angle: 0.0,
                }],
                ..closed()
            },
            "a hull of three corners or more",
        ),
    ];
    for (what, spec, words) in cases {
        let message = refusal(spec);
        println!("refused, {what}: {message}");
        assert!(message.contains(words), "{what}: {message}");
    }
}

#[test]
fn a_grid_at_the_cell_limit_is_accepted_and_one_more_cell_is_refused() {
    let nx = (CELL_LIMIT / 128) as u32;
    let spec = |cells: [u32; 2]| base(cells, 0.025, 0.01, 1.0, 2.0, slip());
    let fl = fluid(spec([nx, 128]));
    assert_eq!(fl.cells()[0] * fl.cells()[1], CELL_LIMIT);
    for cells in [[CELL_LIMIT as u32 + 1, 1], [nx + 8, 128]] {
        let message = refusal(spec(cells));
        println!("over the limit: {message}");
        assert!(
            message.contains(&format!("more than the limit of {CELL_LIMIT}")),
            "{message}"
        );
    }
}

/// A declaration that uses every part (the probe's): each kind of side, obstacles of each
/// shape, turned, dye, a start in motion and a lead.
fn everything() -> Spec {
    probe::spec()
}

#[test]
fn the_declaration_bytes_hold_every_number_given() {
    let a = fluid(everything());
    let b = fluid(everything());
    assert_eq!(a.declaration_bytes(), b.declaration_bytes());
    assert_eq!(
        a.declaration_bytes()[..4],
        DECLARATION_LAYOUT.to_le_bytes(),
        "the layout leads"
    );
    type Change = fn(&mut Spec);
    let changes: [(&str, Change); 21] = [
        ("cells", |s| {
            s.cells = [40, 16];
            s.velocity = Some((vec![1.0; 41 * 16], vec![0.0; 40 * 17]));
        }),
        ("cell", |s| s.cell = 0.06),
        ("origin", |s| s.origin[1] = -0.4),
        ("viscosity", |s| s.viscosity = 0.02),
        ("speed", |s| s.speed = 1.5),
        ("length", |s| s.length = 0.3),
        ("speed limit", |s| s.speed_limit = 3.0),
        ("cfl", |s| s.settings.cfl = 0.3),
        ("diff", |s| s.settings.diff = 0.09),
        ("cycles", |s| s.settings.cycles = 3),
        ("tolerance", |s| s.settings.tolerance = 1e-3),
        ("the start ramp", |s| s.settings.ramp = START_RAMP + 1),
        ("a wall's speed", |s| s.sides[2] = Side::Wall { speed: 0.5 }),
        ("a side's kind", |s| s.sides[3] = Side::Wall { speed: 0.0 }),
        ("a band", |s| {
            s.sides[0] = Side::Inflow {
                speed: 1.0,
                dye: vec![[-0.25, 0.0, 1.0], [0.0, 0.25, 0.25]],
            }
        }),
        ("an obstacle's size", |s| s.obstacles[0].kind = ball(0.13)),
        ("an obstacle's angle", |s| s.obstacles[1].angle = 0.31),
        ("a hull's point", |s| {
            s.obstacles[3].kind = ShapeKind::ConvexHull {
                points: vec![-0.08, -0.06, 0.08, -0.06, 0.0, 0.09],
            }
        }),
        ("a dye value", |s| s.dye[0].1 = 0.5),
        ("a start in motion", |s| {
            if let Some((us, _)) = &mut s.velocity {
                us[3] = 0.9;
            }
        }),
        ("the lead", |s| s.lead = 7),
    ];
    for (what, change) in changes {
        let mut spec = everything();
        change(&mut spec);
        let c = fluid(spec);
        assert_ne!(a.declaration_bytes(), c.declaration_bytes(), "{what}");
    }
}

fn bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn baking_at_once_is_stepping_tick_by_tick() {
    let rows = 30;
    let mut whole = fluid(everything());
    let [nx, ny] = whole.cells();
    let n = nx * ny;
    let (mut velocity, mut dye) = (vec![0.0f32; rows * n * 2], vec![0.0f32; rows * n]);
    whole.bake(rows, &mut velocity, &mut dye).expect("a bake");
    assert_eq!(whole.ticks(), (whole.lead() as usize + rows - 1) as u64);

    let mut stepped = fluid(everything());
    let (mut v2, mut d2) = (vec![0.0f32; rows * n * 2], vec![0.0f32; rows * n]);
    for _ in 0..stepped.lead() {
        stepped.step();
    }
    for r in 0..rows {
        if r > 0 {
            stepped.step();
        }
        stepped.write_row(
            &mut v2[2 * n * r..2 * n * (r + 1)],
            &mut d2[n * r..n * (r + 1)],
        );
    }
    assert!(
        bits(&velocity) == bits(&v2),
        "stepping changed the velocity"
    );
    assert!(bits(&dye) == bits(&d2), "stepping changed the dye");
    assert_eq!(whole.findings(), stepped.findings());

    let mut bytes = fluid(everything());
    let (mut vb, mut db) = (vec![0u8; rows * n * 8], vec![0u8; rows * n * 4]);
    bytes.bake_bytes(rows, &mut vb, &mut db).expect("a bake");
    let le = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };
    assert!(
        vb == le(&velocity) && db == le(&dye),
        "the bytes are not the numbers"
    );

    // The flow moves, and a solid cell's row is zero.
    assert!(dye.iter().any(|&x| x > 0.0) && velocity.iter().all(|x| x.is_finite()));
    let solid = (0..n)
        .find(|&c| !whole.is_fluid(c / ny, c % ny))
        .expect("a solid cell");
    assert_eq!(
        (velocity[2 * solid], velocity[2 * solid + 1], dye[solid]),
        (0.0, 0.0, 0.0)
    );
}

#[test]
fn a_fluid_bakes_once_and_refuses_a_buffer_of_the_wrong_length_before_any_work() {
    let mut fl = fluid(everything());
    let n = 32 * 16;
    let message = fl
        .bake(10, &mut vec![0.0; 10 * n * 2 - 1], &mut vec![0.0; 10 * n])
        .expect_err("a short buffer")
        .0;
    println!("a short buffer: {message}");
    assert!(message.contains("take 10240 and 5120"), "{message}");
    assert_eq!(fl.ticks(), 0);
    let message = fl.bake(0, &mut [], &mut []).expect_err("no row").0;
    assert!(message.contains("one row or more"), "{message}");
    fl.bake(10, &mut vec![0.0; 10 * n * 2], &mut vec![0.0; 10 * n])
        .expect("a bake");
    let message = fl
        .bake(10, &mut vec![0.0; 10 * n * 2], &mut vec![0.0; 10 * n])
        .expect_err("a second bake")
        .0;
    println!("a second bake: {message}");
    assert!(message.contains("bakes once"), "{message}");
}

#[test]
fn content_and_flow_bytes_refuse_too_many_rows_and_a_used_fluid_before_any_work() {
    type Bytes = fn(&mut Fluid, usize) -> Result<Vec<u8>, arachne_sim::Error>;
    let kinds: [(&str, Bytes); 2] = [
        ("content", Fluid::content_bytes),
        ("flow", Fluid::flow_bytes),
    ];
    for (what, bytes) in kinds {
        let mut fl = fluid(everything());
        for (rows, words) in [
            (usize::MAX, "more than memory can hold"),
            (1usize << 40, "more than memory can hold"),
            (0, "one row or more"),
        ] {
            let message = bytes(&mut fl, rows).expect_err("refused").0;
            println!("{what} bytes of {rows} rows: {message}");
            assert!(message.contains(words), "{what}, {rows}: {message}");
            assert_eq!(fl.ticks(), 0, "{what}: the fluid ran before the refusal");
        }
        fl.step();
        let message = bytes(&mut fl, 1).expect_err("a used fluid").0;
        println!("{what} bytes of a used fluid: {message}");
        assert!(message.contains("bakes once"), "{what}: {message}");
        assert_eq!(fl.ticks(), 1);
    }
}

#[test]
fn what_crosses_the_sides_counts_from_row_0() {
    let lead = 40;
    let mut fl = fluid(Spec {
        lead,
        ..channel(region(cuboid(0.125, 0.125), 1.0, 0.5))
    });
    for _ in 0..lead - 1 {
        fl.step();
    }
    let in_lead = fl.dye_crossed();
    fl.step();
    let at_row_0 = (fl.dye_crossed(), fl.dye_left(), fl.dye_drift());
    let total = fl.dye_total();
    fl.step();
    let crossed = fl.dye_crossed();
    let change = fl.dye_total() - total;
    println!(
        "crossed in the lead {in_lead:.4e}; at row 0 crossed, left and drift {at_row_0:?}; a \
         tick later crossed {crossed:.4e}, the total's change {change:.4e}"
    );
    assert!(in_lead > 0.0, "no dye entered in the lead");
    assert_eq!(at_row_0, (0.0, 0.0, 0.0));
    assert!(crossed > 0.0, "no dye entered after row 0");
    // The tick's change is what crossed and its steps' residuals, each within 1e-6 of the total.
    let drift = fl.dye_drift();
    assert!(
        (change - crossed - drift).abs() <= 1e-12,
        "the total changed by {change}, {crossed} crossed, drift {drift}"
    );
    assert!(
        drift.abs() <= 1e-6 * fl.substeps() as f64 * fl.dye_total(),
        "the drift of one tick is {drift}"
    );
}

fn u32_at(bytes: &[u8], at: &mut usize) -> u32 {
    let x = u32::from_le_bytes(bytes[*at..*at + 4].try_into().expect("four bytes"));
    *at += 4;
    x
}

fn text_at(bytes: &[u8], at: &mut usize) -> String {
    let n = u32_at(bytes, at) as usize;
    let text = String::from_utf8(bytes[*at..*at + n].to_vec()).expect("text");
    *at += n;
    text
}

fn values_at(bytes: &[u8], at: &mut usize, count: usize) -> Vec<u32> {
    (0..count).map(|_| u32_at(bytes, at)).collect()
}

#[test]
fn the_content_bytes_are_the_record_s_canonical_layout() {
    let rows = 12;
    let mut fl = fluid(everything());
    let [nx, ny] = fl.cells();
    let n = nx * ny;
    let (mut velocity, mut dye) = (vec![0.0f32; rows * n * 2], vec![0.0f32; rows * n]);
    fl.bake(rows, &mut velocity, &mut dye).expect("a bake");
    let content = fluid(everything()).content_bytes(rows).expect("a content");
    let id = fl.identity();
    assert_eq!(
        (
            id.producer.as_str(),
            id.solver.as_str(),
            id.features.clone()
        ),
        ("arachne-sim", "arachne-sim", vec!["f32".to_string()])
    );
    let steps = fl.substeps();
    assert_eq!(
        id.integrator,
        format!(
            "fluid: upwind3, tvd dye, ab2, {steps} substeps, multigrid 2 cycles, start ramp \
             {START_RAMP} ticks"
        )
    );

    let at = &mut 0;
    assert_eq!(&content[..4], b"ARBK");
    *at = 4;
    assert_eq!(u32_at(&content, at), 1, "the content's layout");
    let strings: Vec<String> = (0..7).map(|_| text_at(&content, at)).collect();
    assert_eq!(
        strings,
        [
            id.producer,
            id.producer_version,
            id.solver,
            id.solver_version,
            id.integrator,
            id.build,
            "f32".to_string()
        ]
    );
    assert_eq!(u32_at(&content, at), rows as u32);
    assert_eq!(u32_at(&content, at), 2, "two channels");
    for (name, shape, unit, values) in [
        ("dye", vec![nx as u32, ny as u32], "1", &dye),
        ("velocity", vec![nx as u32, ny as u32, 2], "u/s", &velocity),
    ] {
        assert_eq!(text_at(&content, at), name);
        assert_eq!(content[*at], 1, "f32");
        assert_eq!(content[*at + 1] as usize, shape.len(), "{name}'s rank");
        *at += 2;
        assert_eq!(values_at(&content, at, shape.len()), shape);
        assert_eq!(text_at(&content, at), unit);
        assert!(
            values_at(&content, at, values.len()) == bits(values),
            "{name}'s values"
        );
    }
    assert_eq!(u32_at(&content, at), 0, "no event table");
    assert_eq!(*at, content.len());
}

#[test]
fn the_flow_bytes_hold_the_rows_and_no_identity() {
    let rows = 12;
    let mut fl = fluid(everything());
    let [nx, ny] = fl.cells();
    let n = nx * ny;
    let (mut velocity, mut dye) = (vec![0.0f32; rows * n * 2], vec![0.0f32; rows * n]);
    fl.bake(rows, &mut velocity, &mut dye).expect("a bake");
    let flow = fluid(everything()).flow_bytes(rows).expect("a flow");
    let mut expected = b"dye".to_vec();
    for x in [nx as u32, ny as u32].into_iter().chain(bits(&dye)) {
        expected.extend_from_slice(&x.to_le_bytes());
    }
    expected.extend_from_slice(b"velocity");
    for x in [nx as u32, ny as u32, 2].into_iter().chain(bits(&velocity)) {
        expected.extend_from_slice(&x.to_le_bytes());
    }
    assert!(flow == expected, "the flow bytes are not the rows");
    assert_eq!(flow, fluid(everything()).flow_bytes(rows).expect("a flow"));
    // The probe's line hashes these bytes for its own rows.
    let mut fl = fluid(everything());
    let (mut velocity, mut dye) = (
        vec![0.0f32; probe::ROWS * n * 2],
        vec![0.0f32; probe::ROWS * n],
    );
    fl.bake(probe::ROWS, &mut velocity, &mut dye)
        .expect("a bake");
    let flow = probe::flow();
    let values = 4 * probe::ROWS * n;
    assert_eq!(flow.len(), 3 + 8 + values + 8 + 12 + 2 * values);
    assert!(
        flow[3 + 8..3 + 8 + values] == dye.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()
    );
}

/// A closed box of slip walls started at an enormous speed, which the first ticks overflow.
fn overflowing(lead: u32) -> Spec {
    let n = 32;
    Spec {
        velocity: Some(cellular(n, 1.0, 1e15)),
        lead,
        ..base([32, 32], 1.0 / 32.0, 0.01, 1.0, 2.0, slip())
    }
}

#[test]
fn a_state_made_non_finite_is_found_once_and_its_rows_are_nan() {
    let rows = 10;
    let mut fl = fluid(overflowing(0));
    let n = 32 * 32;
    let (mut velocity, mut dye) = (vec![0.0f32; rows * n * 2], vec![0.0f32; rows * n]);
    fl.bake(rows, &mut velocity, &mut dye).expect("a bake");
    let found = fl.findings();
    println!(
        "non-finite: found {found:?}, values {:?}",
        fl.finding_values()
    );
    let at: Vec<usize> = (0..found.len())
        .filter(|&k| found[k][1] == finding::FLOW_NON_FINITE)
        .collect();
    assert_eq!(at.len(), 1, "found once: {found:?}");
    let row = found[at[0]][0] as usize;
    assert!(found[at[0]][2] == 0 && fl.finding_values()[at[0]].is_nan());
    assert!(
        (1..rows).contains(&row),
        "the overflow was not seen within the bake"
    );
    assert_eq!(
        found[0],
        [0, finding::FLOW_SPEED, 0, 0],
        "the speed at row 0"
    );
    for r in 0..rows {
        let v = &velocity[2 * n * r..2 * n * (r + 1)];
        let d = &dye[n * r..n * (r + 1)];
        if r < row {
            assert!(
                v.iter().chain(d).all(|x| x.is_finite()),
                "row {r} before it"
            );
        } else {
            assert!(
                v.iter().chain(d).all(|x| x.to_bits() == NAN_BITS),
                "row {r} is not the one quiet NaN"
            );
        }
    }
}

#[test]
fn a_state_made_non_finite_in_the_lead_is_found_at_row_0_with_its_ticks_before_it() {
    let lead = 8;
    let mut fl = fluid(overflowing(lead));
    let n = 32 * 32;
    let (mut velocity, mut dye) = (vec![0.0f32; 4 * n * 2], vec![0.0f32; 4 * n]);
    fl.bake(4, &mut velocity, &mut dye).expect("a bake");
    // The same flow from row 0 at the declaration: the tick it went non-finite.
    let mut plain = fluid(overflowing(0));
    plain
        .bake(4, &mut vec![0.0; 4 * n * 2], &mut vec![0.0; 4 * n])
        .expect("a bake");
    let tick = plain
        .findings()
        .iter()
        .find(|k| k[1] == finding::FLOW_NON_FINITE)
        .expect("non-finite")[0];
    let found = fl.findings();
    println!("non-finite in the lead: found {found:?}");
    assert!(found.contains(&[0, finding::FLOW_NON_FINITE, lead - tick, 0]));
    // Each kind once, at row 0, some ticks before it.
    assert!(found.windows(2).all(|k| k[0][1] < k[1][1]), "{found:?}");
    assert!(
        found
            .iter()
            .all(|k| k[0] == 0 && (1..=lead).contains(&k[2]))
    );
    assert_eq!(found[0][1], finding::FLOW_NON_FINITE);
    assert!(velocity.iter().chain(&dye).all(|x| x.to_bits() == NAN_BITS));
}

/// A closed box whose top is a lid moving at 1, started at rest; `tolerance` the divergence's.
fn lid(limit: f32, tolerance: f32, lead: u32) -> Spec {
    let still = Side::Wall { speed: 0.0 };
    let sides = [
        still.clone(),
        still.clone(),
        still,
        Side::Wall { speed: 1.0 },
    ];
    Spec {
        speed_limit: limit,
        lead,
        settings: Settings {
            tolerance,
            ..Settings::default()
        },
        ..base([32, 32], 1.0 / 32.0, 0.01, 1.0, 2.0, sides)
    }
}

/// The lid's speed and divergence at each tick, from the declaration, read as it steps; with
/// `lead`, the lead's start ramp.
fn readings(ticks: usize, limit: f32, tolerance: f32, lead: u32) -> Vec<(f32, f32)> {
    let mut fl = fluid(lid(limit, tolerance, lead));
    let mut out = vec![(fl.max_speed(), fl.divergence())];
    for _ in 0..ticks {
        fl.step();
        out.push((fl.max_speed(), fl.divergence()));
    }
    out
}

#[test]
fn a_speed_over_the_limit_is_found_at_each_tick_it_rises_above_it() {
    let (limit, rows) = (0.4, 120);
    let seen = readings(rows - 1, limit, 1.0, 0);
    let mut expected = Vec::new();
    for t in 0..rows {
        let above = seen[t].0 > limit;
        if above && (t == 0 || seen[t - 1].0 <= limit) {
            expected.push(([t as u32, finding::FLOW_SPEED, 0, 0], seen[t].0));
        }
    }
    assert!(
        !expected.is_empty(),
        "the lid never drove the flow past {limit}"
    );
    let mut fl = fluid(lid(limit, 1.0, 0));
    for _ in 1..rows {
        fl.step();
    }
    let found: Vec<([u32; 4], f32)> = fl
        .findings()
        .iter()
        .copied()
        .zip(fl.finding_values().iter().copied())
        .collect();
    println!("speed over {limit}: found {found:?}");
    assert_eq!(found, expected);
}

#[test]
fn a_speed_over_the_limit_in_the_lead_is_found_at_row_0_once_at_its_worst() {
    let (limit, lead) = (0.4, 120u32);
    let seen = readings(lead as usize + 10, limit, 1.0, lead);
    let lead_ticks = &seen[..lead as usize];
    let worst = (0..lead as usize)
        .filter(|&t| lead_ticks[t].0 > limit)
        .max_by(|&a, &b| lead_ticks[a].0.total_cmp(&lead_ticks[b].0).then(b.cmp(&a)))
        .expect("the lid drove the flow past the limit in the lead");
    let mut expected = vec![(
        [0, finding::FLOW_SPEED, lead - worst as u32, 0],
        lead_ticks[worst].0,
    )];
    for t in lead as usize..seen.len() {
        if seen[t].0 > limit && seen[t - 1].0 <= limit {
            let row = (t - lead as usize) as u32;
            expected.push(([row, finding::FLOW_SPEED, 0, 0], seen[t].0));
        }
    }
    expected.sort_by_key(|e| e.0);
    let mut fl = fluid(lid(limit, 1.0, lead));
    let n = 32 * 32;
    fl.bake(11, &mut vec![0.0; 11 * n * 2], &mut vec![0.0; 11 * n])
        .expect("a bake");
    let found: Vec<([u32; 4], f32)> = fl
        .findings()
        .iter()
        .copied()
        .zip(fl.finding_values().iter().copied())
        .collect();
    println!("speed over {limit} in a lead of {lead}: found {found:?}");
    assert_eq!(found, expected);
}

#[test]
fn a_flow_fast_through_its_faces_and_slow_at_its_centres_is_found_over_the_limit() {
    // A divergence-free start from a checkerboard stream function under a hump that is zero
    // on the walls: each face is fast, about 1.5 at the middle, and turns from one face to the
    // next, so the mean of a cell's opposite faces, its centre's velocity, nearly cancels. Each
    // cell has two outflow faces, each crossing 0.8 of a cell in the step at the middle: the
    // two together cross 1.6 of it.
    let n = 32usize;
    let (h, fast, limit) = (1.0 / n as f64, 1.5, 0.5);
    let a = fast * h / 2.0;
    let (us, vs) = stream(n, h, |i, j| {
        let hump = libm::sin(PI * i as f64 / n as f64) * libm::sin(PI * j as f64 / n as f64);
        if (i + j).is_multiple_of(2) {
            a * hump
        } else {
            -a * hump
        }
    });
    let faces = us.iter().chain(&vs).fold(0.0f32, |m, x| m.max(x.abs()));
    let given = outflows(n, &us, &vs);
    let fl = fluid(Spec {
        velocity: Some((us, vs)),
        ..base([32, 32], h, 0.001, 0.5, limit, slip())
    });
    let crossing = h as f32 / fl.step_length();
    let (centres, found) = (centres(&fl, n), found_with_values(&fl));
    println!(
        "fast faces, slow centres: the fastest face {faces} ({:.2} of a cell a step), the \
         largest outflow of a cell {given} ({:.2}), the fastest centre {centres} (limit \
         {limit}), the centres' speed read {}; found {found:?}",
        faces / crossing,
        given / crossing,
        fl.max_speed()
    );
    assert_eq!(fl.substeps(), 1);
    assert!(faces < crossing && given > crossing, "{faces}, {given}");
    assert!(
        centres < 0.25 * limit as f32,
        "the centres do not cancel: {centres}"
    );
    assert!(
        (fl.max_speed() - centres).abs() <= 1e-6 * centres,
        "the speed read is {}, the fastest centre {centres}",
        fl.max_speed()
    );
    let &[(key, value)] = found.as_slice() else {
        panic!("found {found:?}");
    };
    assert_eq!(key, [0, finding::FLOW_SPEED, 0, 0]);
    assert!(
        (value - given).abs() <= 1e-3 * given,
        "found {value}, the largest outflow {given}"
    );
}

#[test]
fn a_cell_whose_two_outflows_cross_more_than_it_in_a_step_is_found() {
    // A stream function of a checkerboard on one cell's four corners only: that cell is a
    // stagnation point, its two x faces each leaving at 0.6 of a cell a step and its two y faces
    // entering, and its centre still. Each face is under a cell a step, the two outflows together
    // 1.2 cells; the fastest centre, a neighbour's beside it, is half a face's speed, 0.3 of a
    // cell a step, under the limit.
    let n = 32usize;
    let h = 1.0 / n as f64;
    let limit = 0.7;
    let crossing = h * 60.0;
    let a = 0.6 * crossing * h / 2.0;
    let (i0, j0) = (n / 2, n / 2);
    let (us, vs) = stream(n, h, |i, j| {
        if !(i0..=i0 + 1).contains(&i) || !(j0..=j0 + 1).contains(&j) {
            0.0
        } else if (i + j).is_multiple_of(2) {
            a
        } else {
            -a
        }
    });
    let given = outflows(n, &us, &vs);
    let fl = fluid(Spec {
        velocity: Some((us, vs)),
        ..base([32, 32], h, 1e-4, 0.5, limit, slip())
    });
    let (centres, found) = (centres(&fl, n), found_with_values(&fl));
    println!(
        "two outflows: the cell's outflows {given} u/s, {:.2} of a cell a step; the fastest \
         centre {centres} (limit {limit}); found {found:?}",
        given as f64 / crossing
    );
    assert_eq!(fl.substeps(), 1);
    assert!(
        (given as f64 / crossing - 1.2).abs() < 1e-6,
        "the cell's outflows cross {} of it",
        given as f64 / crossing
    );
    assert!(centres < limit as f32, "a centre over the limit: {centres}");
    let &[(key, value)] = found.as_slice() else {
        panic!("found {found:?}");
    };
    assert_eq!(key, [0, finding::FLOW_SPEED, 0, 0]);
    assert!(
        (value - given).abs() <= 1e-5 * given,
        "found {value}, the cell's outflows {given}"
    );
}

/// The face velocities of a stream function `psi` given at the cells' corners (`i`, `j` from 0
/// to `n`), as a start in motion takes them: divergence-free.
fn stream(n: usize, h: f64, psi: impl Fn(usize, usize) -> f64) -> (Vec<f32>, Vec<f32>) {
    let mut us = vec![0.0f32; (n + 1) * n];
    let mut vs = vec![0.0f32; n * (n + 1)];
    for i in 0..=n {
        for j in 0..n {
            us[i * n + j] = f((psi(i, j + 1) - psi(i, j)) / h);
        }
    }
    for i in 0..n {
        for j in 0..=n {
            vs[i * (n + 1) + j] = f(-(psi(i + 1, j) - psi(i, j)) / h);
        }
    }
    (us, vs)
}

/// The largest sum of a cell's outflow speeds, from its four faces as a start in motion gives
/// them.
fn outflows(n: usize, us: &[f32], vs: &[f32]) -> f32 {
    let mut most = 0.0f32;
    for i in 0..n {
        for j in 0..n {
            let out = (-us[i * n + j]).max(0.0)
                + us[(i + 1) * n + j].max(0.0)
                + (-vs[i * (n + 1) + j]).max(0.0)
                + vs[i * (n + 1) + j + 1].max(0.0);
            most = most.max(out);
        }
    }
    most
}

/// The fastest speed at a cell's centre.
fn centres(fl: &Fluid, n: usize) -> f32 {
    let mut most = 0.0f32;
    for i in 0..n {
        for j in 0..n {
            let [x, y] = fl.cell_velocity(i, j);
            most = most.max((x * x + y * y).sqrt());
        }
    }
    most
}

fn found_with_values(fl: &Fluid) -> Vec<([u32; 4], f32)> {
    fl.findings()
        .iter()
        .copied()
        .zip(fl.finding_values().iter().copied())
        .collect()
}

#[test]
fn a_divergence_over_the_tolerance_is_found_at_the_tick_it_rises_above_it() {
    let tolerance = 1e-12;
    let seen = readings(30, 10.0, tolerance, 0);
    let first = seen
        .iter()
        .position(|r| r.1 > tolerance)
        .expect("a divergence over the tolerance");
    let mut fl = fluid(lid(10.0, tolerance, 0));
    for _ in 0..30 {
        fl.step();
    }
    let found = fl.findings();
    println!("divergence over {tolerance}: found {found:?}, first at {first}");
    let kinds: Vec<_> = found
        .iter()
        .filter(|k| k[1] == finding::FLOW_DIVERGENCE)
        .collect();
    assert_eq!(
        kinds.first(),
        Some(&&[first as u32, finding::FLOW_DIVERGENCE, 0, 0])
    );
    assert_eq!(fl.finding_values()[0], seen[first].1);
}

/// The round obstacle: a channel of cells of 0.025 with an inflow of speed `U = 1` on the left,
/// an outflow on the right and slip walls; a ball of diameter `D` = 16 cells, its centre six
/// diameters from the inflow and a quarter of a cell above the centreline, so that the mask is
/// not symmetric; `nu = U D / Re`. 400 by 160 cells, a blockage of 10%.
const CELL: f64 = 0.025;
const DIAMETER: f64 = 16.0 * CELL;
/// Ticks in `D / U`.
const PER: usize = 24;

fn obstacle(re: f64) -> (Spec, (f64, f64)) {
    let (xc, yc) = (6.0 * DIAMETER, 160.0 * CELL / 2.0 + 0.25 * CELL);
    let sides = [
        Side::Inflow {
            speed: 1.0,
            dye: Vec::new(),
        },
        Side::Outflow,
        Side::Slip,
        Side::Slip,
    ];
    let spec = Spec {
        obstacles: vec![region(ball(DIAMETER / 2.0), xc, yc)],
        length: f(DIAMETER),
        ..base([400, 160], CELL, DIAMETER / re, 1.0, 2.0, sides)
    };
    (spec, (xc, yc))
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn half_range(xs: &[f64]) -> f64 {
    let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
    0.5 * (hi - lo)
}

/// Upward crossings of `level`, in ticks, interpolated.
fn crossings(xs: &[f64], level: f64) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 1..xs.len() {
        if xs[i - 1] < level && xs[i] >= level {
            out.push((i - 1) as f64 + (level - xs[i - 1]) / (xs[i] - xs[i - 1]));
        }
    }
    out
}

/// The lag from `low` to `high` ticks, either sign, at which `b` follows `a` most closely (means
/// removed): `b` at `t + lag` against `a` at `t`, over the same ticks of `a` for every lag.
fn best_lag(a: &[f64], b: &[f64], low: i64, high: i64) -> i64 {
    let (ma, mb) = (mean(a), mean(b));
    let first = (-low).max(0) as usize;
    let end = a.len().min(b.len()) - high.max(0) as usize;
    let mut best = (f64::NEG_INFINITY, low);
    for lag in low..=high {
        let s: f64 = (first..end)
            .map(|t| (a[t] - ma) * (b[(t as i64 + lag) as usize] - mb))
            .sum();
        if s > best.0 {
            best = (s, lag);
        }
    }
    best.1
}

/// What a run past the obstacle recorded at every tick: the y velocity two and three diameters
/// behind the obstacle's centre on its centreline, and the vorticity half a diameter above and
/// below it, three diameters behind.
struct Downstream {
    at2: Vec<f64>,
    at3: Vec<f64>,
    above: Vec<f64>,
    below: Vec<f64>,
    fastest: f32,
    divergence: f32,
    fluid: Fluid,
}

fn downstream(re: f64, ticks: usize) -> Downstream {
    let (spec, (xc, yc)) = obstacle(re);
    let mut fl = fluid(spec);
    let cell = |x: f64, y: f64| ((x / CELL).floor() as usize, (y / CELL).floor() as usize);
    let corner = |x: f64, y: f64| ((x / CELL).round() as usize, (y / CELL).round() as usize);
    let p2 = cell(xc + 2.0 * DIAMETER, yc);
    let p3 = cell(xc + 3.0 * DIAMETER, yc);
    let up = corner(xc + 3.0 * DIAMETER, yc + 0.5 * DIAMETER);
    let down = corner(xc + 3.0 * DIAMETER, yc - 0.5 * DIAMETER);
    let (mut at2, mut at3, mut above, mut below) = (vec![], vec![], vec![], vec![]);
    let (mut fastest, mut divergence) = (0.0f32, 0.0f32);
    for _ in 0..ticks {
        fl.step();
        at2.push(fl.cell_velocity(p2.0, p2.1)[1] as f64);
        at3.push(fl.cell_velocity(p3.0, p3.1)[1] as f64);
        above.push(fl.corner_vorticity(up.0, up.1) as f64);
        below.push(fl.corner_vorticity(down.0, down.1) as f64);
        fastest = fastest.max(fl.max_speed());
        divergence = divergence.max(fl.divergence());
    }
    Downstream {
        at2,
        at3,
        above,
        below,
        fastest,
        divergence,
        fluid: fl,
    }
}

#[test]
fn the_flow_past_a_round_obstacle_is_steady_at_a_reynolds_number_of_20() {
    // To 100 D/U, the time it was measured to settle by.
    let w = downstream(20.0, 100 * PER);
    let n = w.at2.len();
    let amplitude = half_range(&w.at2[n - 20 * PER..]);
    let (steps, fastest, divergence) = (w.fluid.substeps(), w.fastest, w.divergence);
    println!(
        "obstacle at 20: amplitude {amplitude:.2e} U over the last 20 D/U (bound 0.01); {steps} \
         steps a tick; largest speed {fastest:.3}; divergence {divergence:.2e}"
    );
    assert_eq!(steps, 9);
    assert!(amplitude < 0.01, "the flow is not steady: {amplitude}");
    assert!(
        w.fluid.findings().is_empty(),
        "found {:?}",
        w.fluid.findings()
    );
}

#[test]
fn the_flow_past_a_round_obstacle_sheds_eddies_at_a_reynolds_number_of_150() {
    // To 75 D/U, by which it was measured to have settled, and ten periods more.
    let w = downstream(150.0, 128 * PER);
    let n = w.at2.len();
    let amplitude = half_range(&w.at2[n - 20 * PER..]);
    let tail = &w.at2[n - 60 * PER..];
    let c = crossings(tail, mean(tail));
    let all: Vec<f64> = c.windows(2).map(|p| p[1] - p[0]).collect();
    assert!(
        all.len() >= 8,
        "fewer than eight periods in the last 60 D/U: {all:?}"
    );
    let periods = &all[all.len() - 8..];
    let t = mean(periods);
    let hi = periods.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = periods.iter().copied().fold(f64::INFINITY, f64::min);
    let spread = (hi - lo) / t;
    let strouhal = DIAMETER / (t * TICK);
    // Over the last eight periods: the vorticity's sign above and below the centreline, the lag
    // between its two signals' peaks as a fraction of the period, and how fast the pattern
    // travels from two diameters behind to three: a diameter, crossed in well under half a
    // period, so the lag is found with its sign, searched from half a period back to half a
    // period on.
    let window = (8.0 * t).round() as usize;
    let last = |xs: &[f64]| xs[n - window..].to_vec();
    let (above, below) = (last(&w.above), last(&w.below));
    let (va, vb) = (mean(&above), mean(&below));
    let flipped: Vec<f64> = above.iter().map(|x| -x).collect();
    let tp = t.round() as usize;
    let lag = best_lag(&flipped, &below, 0, tp as i64 - 1) as f64 / t;
    let half = (tp / 2) as i64;
    let ticks = best_lag(&last(&w.at2), &last(&w.at3), -half, half);
    let pattern = DIAMETER / (ticks as f64 * TICK);
    let (steps, fastest, divergence) = (w.fluid.substeps(), w.fastest, w.divergence);
    println!(
        "obstacle at 150: amplitude {amplitude:.3} U (over 0.1); eight periods within {:.2}% \
         (2%); St {strouhal:.4} (0.16 to 0.22); vorticity above {va:.3} (negative), below \
         {vb:.3} (positive); their peaks {lag:.2} of a period apart (0.4 to 0.6); the pattern \
         takes {ticks} ticks from 2 D to 3 D (later, searched over -{half} to {half}), so \
         travels at {pattern:.2} U (0.4 to 1.0); {steps} steps a tick; largest speed \
         {fastest:.3}; divergence {divergence:.2e}",
        100.0 * spread
    );
    assert_eq!(steps, 5);
    assert!(amplitude > 0.1, "the flow does not shed: {amplitude}");
    assert!(spread <= 0.02, "the periods do not agree: {periods:?}");
    assert!((0.16..=0.22).contains(&strouhal), "St {strouhal}");
    assert!(
        va < 0.0 && vb > 0.0,
        "the eddies do not alternate: {va}, {vb}"
    );
    assert!(
        (0.4..=0.6).contains(&lag),
        "their peaks are {lag} of a period apart"
    );
    assert!(
        ticks > 0,
        "the pattern is seen at 3 D before 2 D: {ticks} ticks"
    );
    assert!(
        (0.4..=1.0).contains(&pattern),
        "the pattern travels at {pattern} U"
    );
    assert!(
        w.fluid.findings().is_empty(),
        "found {:?}",
        w.fluid.findings()
    );
}

#[test]
fn a_start_from_rest_brings_its_sides_up_by_a_half_cosine_over_the_lead() {
    let ramped = |lead: u32| {
        fluid(Spec {
            lead,
            ..channel(region(cuboid(0.125, 0.125), 1.0, 0.5))
        })
    };
    let r = START_RAMP;
    let mut fl = ramped(2 * r);
    assert_eq!((fl.ramp_fraction(), fl.max_speed()), (0.0, 0.0));
    let mut seen = vec![fl.ramp_fraction()];
    for k in 1..=2 * r {
        fl.step();
        let s = fl.ramp_fraction();
        seen.push(s);
        if k >= r {
            assert_eq!(s, 1.0, "tick {k} of a ramp of {r}");
        } else {
            let expected = (1.0 - libm::cos(PI * k as f64 / r as f64)) / 2.0;
            assert!(
                (s as f64 - expected).abs() <= 1e-6,
                "tick {k}: {s} against {expected}"
            );
        }
    }
    println!(
        "a start from rest, a ramp of {r} in a lead of {}: {seen:?}",
        2 * r
    );
    assert!(seen.windows(2).all(|p| p[1] >= p[0]));

    // A lead shorter than the ramp is ramped whole.
    let mut short = ramped(3);
    short.step();
    assert!((short.ramp_fraction() - 0.25).abs() <= 1e-6);
    short.step();
    short.step();
    assert_eq!(short.ramp_fraction(), 1.0);

    // Not ramped: no lead, a start in motion, a ramp of 0.
    let unramped = [
        ("no lead", ramped(0)),
        ("a start in motion", fluid(everything())),
        (
            "a ramp of 0",
            fluid(Spec {
                lead: 10,
                settings: Settings {
                    ramp: 0,
                    ..Settings::default()
                },
                ..channel(region(cuboid(0.125, 0.125), 1.0, 0.5))
            }),
        ),
    ];
    for (what, fl) in unramped {
        assert_eq!(fl.ramp_fraction(), 1.0, "{what}");
    }

    // The probe's ramped case starts from rest with a lead past the ramp, so every system
    // compares the ramp's numbers.
    let spec = probe::ramped_spec();
    assert!(spec.velocity.is_none() && spec.lead > START_RAMP);
    assert_eq!(fluid(spec).ramp_fraction(), 0.0);
    let n = 32 * 16;
    // "dye", its row's shape, "velocity", its row's shape, then the numbers.
    let head = 3 + 2 * 4 + 8 + 3 * 4;
    assert_eq!(probe::ramped().len(), head + 4 * probe::RAMPED_ROWS * n * 3);
}

/// A stream switched on from rest at 1 u/s past a box turned 0.25 rad, at a Reynolds number of
/// 128, with banded dye, a lid moving at 0.25 along the top and a lead of 15 ticks; its start
/// ramp `ramp` ticks.
fn switched_on(ramp: u32) -> Spec {
    Spec {
        cells: [128, 64],
        cell: 0.0625,
        origin: [-4.0, -2.0],
        viscosity: 0.003_906_25,
        speed: 1.0,
        length: 0.5,
        speed_limit: 2.0,
        sides: [
            Side::Inflow {
                speed: 1.0,
                dye: vec![[-0.5, 0.0, 1.0], [0.0, 0.5, 0.5]],
            },
            Side::Outflow,
            Side::Slip,
            Side::Wall { speed: 0.25 },
        ],
        obstacles: vec![Region {
            kind: cuboid(0.25, 0.375),
            position: [-2.0, 0.125],
            angle: 0.25,
        }],
        dye: vec![(
            Region {
                kind: ShapeKind::ConvexHull {
                    points: vec![0.5, -1.5, 1.5, -1.5, 1.0, -0.75],
                },
                position: [0.0, 0.0],
                angle: 0.0,
            },
            0.25,
        )],
        velocity: None,
        lead: 15,
        settings: Settings {
            ramp,
            ..Settings::default()
        },
    }
}

/// The largest (value, tick) of `xs`, ticks counted from `first`.
fn peak(xs: &[f32], first: i64) -> (f32, i64) {
    let mut best = (f32::NEG_INFINITY, first);
    for (t, &x) in xs.iter().enumerate() {
        if x > best.0 {
            best = (x, first + t as i64);
        }
    }
    best
}

#[test]
fn a_stream_switched_on_from_rest_past_a_turned_box_finds_nothing_with_the_start_ramp() {
    // Its lead and the 301 rows of 5 s of stay (ticks 0 to 300); a ramp of 0 is the impulsive
    // start, the control.
    let stay = 5 * 60 + 1;
    let mut found_at = Vec::new();
    for ramp in [0, 8, 15] {
        let mut fl = fluid(switched_on(ramp));
        let lead = fl.lead() as i64;
        let (mut speeds, mut divergences) = (vec![fl.max_speed()], vec![fl.divergence()]);
        for _ in 0..lead as usize + stay - 1 {
            fl.step();
            speeds.push(fl.max_speed());
            divergences.push(fl.divergence());
        }
        let n = lead as usize;
        let join = |xs: Vec<String>| xs.join(" ");
        let speed_curve = join(speeds[..=n].iter().map(|x| format!("{x:.4}")).collect());
        let divergence_curve = join(
            divergences[..=n]
                .iter()
                .map(|x| format!("{x:.2e}"))
                .collect(),
        );
        let (sl, tl) = peak(&speeds[..=n], -lead);
        let (dl, ul) = peak(&divergences[..=n], -lead);
        let (ss, ts) = peak(&speeds[n..], 0);
        let (ds, us) = peak(&divergences[n..], 0);
        println!(
            "start ramp {ramp}: by tick from -{lead} to 0, largest speed [{speed_curve}]; \
             divergence [{divergence_curve}]; \
             largest in the lead and at row 0: speed {sl:.4} at tick {tl}, divergence {dl:.3e} \
             at tick {ul}; in the stay: speed {ss:.4} at row {ts}, divergence {ds:.3e} at row \
             {us}; found {:?} valued {:?}",
            fl.findings(),
            fl.finding_values()
        );
        found_at.push((ramp, fl.findings().to_vec()));
    }
    let of = |r: u32| {
        &found_at
            .iter()
            .find(|(ramp, _)| *ramp == r)
            .expect("measured")
            .1
    };
    assert!(!of(0).is_empty(), "the impulsive start found nothing");
    // The default is the shorter of the two candidates that finds nothing.
    let clean = [8, 15].into_iter().find(|&r| of(r).is_empty());
    assert_eq!(
        clean,
        Some(START_RAMP),
        "the first clean ramp of 8 and 15 is {clean:?}; 8 found {:?}, 15 found {:?}",
        of(8),
        of(15)
    );
}

#[test]
fn a_ramped_start_s_first_step_moves_its_momentum_at_the_start_s_speeds() {
    // A lid cavity from rest whose tick is one step: the step's momentum sees the lid at rest,
    // the start's speed, so nothing moves until the next; a lid that already moved in it would
    // drive the flow below it at once.
    let mut spec = lid(0.5, 1.0, START_RAMP);
    spec.viscosity = 0.001;
    let mut fl = fluid(spec);
    assert_eq!(fl.substeps(), 1, "a tick of one step");
    fl.step();
    let first = fl.max_speed();
    fl.step();
    let second = fl.max_speed();
    println!(
        "a ramped lid, one step a tick: largest speed {first} after the first, {second} after \
         the second, the lid at {} of its speed",
        fl.ramp_fraction()
    );
    assert_eq!(first, 0.0, "the first step moved the flow");
    assert!(second > 0.0, "the lid never moved the flow");
}

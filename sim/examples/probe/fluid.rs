//! The probe's fluid: a small flow from literal numbers that uses every part a fluid is given (a
//! banded inflow, an outflow, a moving wall and a slip side; obstacles of each shape kind, turned;
//! painted dye; a start in motion; a lead), whose flow bytes (the rows, without the build's
//! identity) it prints the digest of.

use arachne_sim::ShapeKind;
use arachne_sim::fluid::{Fluid, Region, Settings, Side, Spec};

pub const ROWS: usize = 120;

pub fn spec() -> Spec {
    let (nx, ny) = (32usize, 16usize);
    Spec {
        cells: [nx as u32, ny as u32],
        cell: 0.0625,
        origin: [-1.0, -0.5],
        viscosity: 0.01,
        speed: 1.0,
        length: 0.25,
        speed_limit: 2.0,
        sides: [
            Side::Inflow {
                speed: 1.0,
                dye: vec![[-0.25, 0.0, 1.0], [0.0, 0.25, 0.5]],
            },
            Side::Outflow,
            Side::Wall { speed: 0.25 },
            Side::Slip,
        ],
        obstacles: vec![
            Region {
                kind: ShapeKind::Ball { radius: 0.12 },
                position: [-0.4, -0.05],
                angle: 0.0,
            },
            Region {
                kind: ShapeKind::Cuboid {
                    half_extents: vec![0.08, 0.12],
                },
                position: [0.1, 0.05],
                angle: 0.3,
            },
            Region {
                kind: ShapeKind::Capsule {
                    half_height: 0.06,
                    radius: 0.05,
                },
                position: [0.5, -0.2],
                angle: 1.0,
            },
            Region {
                kind: ShapeKind::ConvexHull {
                    points: vec![-0.08, -0.06, 0.08, -0.06, 0.0, 0.08],
                },
                position: [0.4, 0.25],
                angle: -0.4,
            },
        ],
        dye: vec![(
            Region {
                kind: ShapeKind::Ball { radius: 0.1 },
                position: [-0.7, 0.3],
                angle: 0.0,
            },
            0.75,
        )],
        velocity: Some((vec![1.0; (nx + 1) * ny], vec![0.0; nx * (ny + 1)])),
        lead: 6,
        settings: Settings::default(),
    }
}

pub fn flow() -> Vec<u8> {
    let mut fluid = Fluid::new(spec()).expect("the probe's fluid");
    fluid.flow_bytes(ROWS).expect("the probe's bake")
}

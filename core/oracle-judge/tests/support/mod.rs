//! Scenes for the judging program's tests: small streams built through the core's probe kit and
//! the XF types, decided by the oracle and reported by the core, and the plants these tests make
//! in the core's report.
#![allow(dead_code)]

use std::collections::BTreeMap;

use arachne_core::probes::{first_delta, mesh_record, sheet, view};
use arachne_core::stream::Stream;
use arachne_core::xf::{Delta, ObjectInfo};
use arachne_oracle::decide::decide;
use arachne_oracle::out::{Decisions, STATUS_DECIDED};
use arachne_oracle::stream::State;
use arachne_oracle_judge::read::{Reading, Thresholds, read_frame};
use arachne_oracle_judge::report::{self, Report, ReportedPixel};

pub const RED: [f64; 4] = [1.0, 0.0, 0.0, 1.0];
pub const GREEN: [f64; 4] = [0.0, 1.0, 0.0, 1.0];
pub const BLUE: [f64; 4] = [0.0, 0.0, 1.0, 1.0];
pub const WHITE: [f64; 4] = [1.0, 1.0, 1.0, 1.0];

/// One unshaded, opaque sheet at height `z` over `[x0, x1] x [y0, y1]`, seen from straight above.
pub struct Sheet {
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub z: f64,
    pub rgba: [f64; 4],
}

/// A 64 x 36 view looking straight down on `sheets`, slots 1, 2, ... in paint order (each
/// sheet's object `100 + slot`, its stable id `probe-<slot>`).
pub fn sheets(sheets: &[Sheet]) -> Delta {
    let v = view(64, 36, 0.0, -std::f64::consts::FRAC_PI_2);
    let items: Vec<_> = sheets
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let shape = sheet(
                [
                    [s.x[0], s.y[0], s.z],
                    [s.x[1], s.y[0], s.z],
                    [s.x[1], s.y[1], s.z],
                    [s.x[0], s.y[1], s.z],
                ],
                1,
                1,
            );
            let record = mesh_record(i as u32 + 1, &shape, s.rgba, false);
            (shape, record)
        })
        .collect();
    let order: Vec<u32> = (1..=sheets.len() as u32).collect();
    first_delta(v, &items, &order)
}

/// A red sheet behind a smaller blue one.
pub fn two_sheets() -> Delta {
    sheets(&[
        Sheet {
            x: [-3.0, 3.0],
            y: [-2.0, 2.0],
            z: 0.0,
            rgba: RED,
        },
        Sheet {
            x: [-1.0, 1.0],
            y: [-1.0, 1.0],
            z: 1.0,
            rgba: BLUE,
        },
    ])
}

/// A frame decided and reported: the oracle's decisions at the last delta, the stream's object
/// table, and the core's report of its draw.
pub struct Frame {
    pub d: Decisions,
    pub objects: BTreeMap<u32, ObjectInfo>,
    pub report: Report,
}

impl Frame {
    pub fn of(deltas: &[Delta]) -> Frame {
        let (mut core, mut state) = (Stream::new(), State::new());
        for delta in deltas {
            core.apply(delta).unwrap();
            state.apply(delta).unwrap();
        }
        let last = deltas.last().unwrap();
        let d = decide(&state, last.version, last.seq, None);
        assert_eq!(d.header.status, STATUS_DECIDED, "{:?}", d.refused);
        let v = core.view().unwrap();
        let report = report::report(&core, v.pixel_width, v.pixel_height).unwrap();
        Frame {
            d,
            objects: state.objects.clone(),
            report,
        }
    }

    pub fn read(&self) -> Reading {
        read_frame(&self.d, &self.objects, &self.report, &Thresholds::default())
    }

    /// Applies `plant` to every reported pixel `pick` chooses; how many it chose.
    pub fn plant(
        &mut self,
        pick: impl Fn(&ReportedPixel) -> bool,
        plant: impl Fn(&mut ReportedPixel),
    ) -> usize {
        let mut n = 0;
        for p in self.report.values_mut() {
            if pick(p) {
                plant(p);
                n += 1;
            }
        }
        n
    }
}

/// A pixel of `n` reported fragments, each covering every sample whole.
pub fn whole(n: usize) -> impl Fn(&ReportedPixel) -> bool {
    move |p| p.rep.entries.len() == n && p.rep.entries.iter().all(|e| e.cells == [255; 16])
}

/// Removes the entries `drop` names from a reported pixel, with their places in every sample's
/// order; its depth reads no longer line up and are dropped.
pub fn remove_entries(p: &mut ReportedPixel, drop: impl Fn(usize) -> bool) {
    let keep: Vec<usize> = (0..p.rep.entries.len()).filter(|e| !drop(*e)).collect();
    let new_index = |e: usize| keep.iter().position(|k| *k == e);
    p.rep.entries = keep.iter().map(|&e| p.rep.entries[e].clone()).collect();
    p.colours = keep.iter().map(|&e| p.colours[e]).collect();
    for order in &mut p.rep.order {
        *order = order.iter().filter_map(|&e| new_index(e)).collect();
    }
    p.reads = None;
}

/// The member pixels of a reading's mismatch set.
pub fn members(r: &Reading) -> usize {
    r.members.iter().filter(|m| **m > 0).count()
}

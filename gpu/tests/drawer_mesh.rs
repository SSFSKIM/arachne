//! Meshes drawn by the drawer against the core: every state of the core's fixtures whose prepared
//! frame holds mesh triangles alone, each drawn by both from the same prepared frame in this run.
//! Every pixel lies within one level of the core's and takes its resolve, but where the drawer's
//! 32-bit depth reading flags it undecided; every pixel's list holds the core's fragments with
//! their masks bit for bit.

mod drawer_support;

use std::collections::BTreeMap;

use arachne_gpu::drawer::{Arm, UNDECIDED};
use drawer_support::core_common::streams::every_state;
use drawer_support::{core_frame, drawer, gap};

#[test]
fn every_mesh_only_state_lies_within_one_level_of_the_core_with_its_masks_exact() {
    let mut drawn_states = 0;
    for (name, w, h, stream) in every_state() {
        let Some(core) = core_frame(&stream, w, h) else {
            continue;
        };
        let data = &core.data;
        let mesh_only = !data.triangles.is_empty()
            && data.layers.is_empty()
            && data.blocks.is_empty()
            && data.labels.as_ref().is_none_or(|l| l.groups.is_empty())
            && data.needs.is_empty();
        if !mesh_only {
            continue;
        }
        drawn_states += 1;
        for arm in [Arm::Exact, Arm::Approximate] {
            let mut d = drawer(w, h);
            d.set_arm(arm);
            let (drawn, lists) = d
                .draw_traced(data, [0, 0, w, h])
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let g = gap(&core, &drawn, w, UNDECIDED);
            println!(
                "{name} {arm:?}: widest {} past-one {} resolves-differ {} undecided {} deepest {} batches {}",
                g.widest,
                g.past_one,
                g.resolve,
                g.flagged,
                drawn.stats.deepest,
                drawn.stats.batches
            );
            assert_eq!(g.past_one, 0, "{name} {arm:?}: {g:?}");
            assert_eq!(g.resolve, 0, "{name} {arm:?}: {g:?}");

            // Each pixel's fragments: (order, sub, mask) as a multiset, the core's from its
            // diagnostic report of the same frame.
            let report = stream
                .diagnostic_resolves(0, 0, w, h, false)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut pixels = 0;
            for y in 0..h {
                for x in 0..w {
                    let mut core_list: Vec<(u32, u32, u16)> = report
                        .get(&(x, y))
                        .map(|p| {
                            p.entries
                                .iter()
                                .map(|e| {
                                    let mask = (0..16)
                                        .filter(|&k| e.coverage[k] != 0)
                                        .fold(0u16, |m, k| m | 1 << k);
                                    (e.order, e.sub, mask)
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut ours: Vec<(u32, u32, u16)> = lists
                        .get(&(x, y))
                        .map(|l| l.iter().map(|f| (f.order, f.sub, f.mask)).collect())
                        .unwrap_or_default();
                    core_list.sort_unstable();
                    ours.sort_unstable();
                    assert_eq!(ours, core_list, "{name} {arm:?}: pixel {x},{y}'s fragments");
                    pixels += usize::from(!ours.is_empty());
                }
            }
            assert!(pixels > 0, "{name}: no fragment drawn");
        }
    }
    assert!(drawn_states >= 4, "{drawn_states} mesh-only states");
}

#[test]
fn a_triangle_s_colour_is_read_at_its_mask_s_centroid() {
    // The soft sphere's translucent faces, interpolated in linear light: every fragment's colour
    // within one level of the core's (the planes are read in 32 bits here, in 64 there).
    let (name, w, h, stream) = every_state()
        .into_iter()
        .find(|(n, ..)| n == "mesh-sphere-soft")
        .expect("the soft sphere");
    let core = core_frame(&stream, w, h).unwrap();
    let mut d = drawer(w, h);
    let (_, lists) = d.draw_traced(&core.data, [0, 0, w, h]).unwrap();
    let report = stream.diagnostic_resolves(0, 0, w, h, false).unwrap();
    let mut compared = 0;
    let mut widest = 0;
    for ((x, y), list) in &lists {
        let entries = &report[&(*x, *y)].entries;
        let by_key: BTreeMap<(u32, u32, u16), [u8; 4]> = entries
            .iter()
            .map(|e| {
                let mask = (0..16)
                    .filter(|&k| e.coverage[k] != 0)
                    .fold(0u16, |m, k| m | 1 << k);
                ((e.order, e.sub, mask), e.colour)
            })
            .collect();
        for f in list {
            let want = by_key[&(f.order, f.sub, f.mask)];
            let gap = (0..4).map(|k| want[k].abs_diff(f.colour[k])).max().unwrap();
            widest = widest.max(gap);
            assert!(
                gap <= 1,
                "{name}: pixel {x},{y}: {:?} against {want:?}",
                f.colour
            );
            compared += 1;
        }
    }
    println!("{name}: {compared} fragments' colours, widest gap {widest}");
    assert!(compared > 1000);
}

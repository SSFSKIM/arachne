//! The prepared frame (`Stream::prepared`): read-only, the core's own frame, pure, refusing as
//! drawing refuses, and stating what a rasterizer must honour beyond its layout; its export is
//! plain arrays whose every index lands in its own tables.

mod common;

use arachne_core::prepared::{PREPARED_VERSION, PreparedData};
use arachne_core::project::FrameMap;
use arachne_core::stream::{DrawError, Stream};
use arachne_core::xf::*;

/// Every state, built once for the whole file.
fn states() -> Vec<(String, u32, u32, Stream)> {
    static STATES: std::sync::OnceLock<Vec<(String, u32, u32, Stream)>> =
        std::sync::OnceLock::new();
    STATES.get_or_init(common::streams::every_state).clone()
}

/// Whether two exports have the same bytes: equal, or, where a NaN makes them unequal, the same
/// in every field (`Debug` prints each float exactly, NaN as NaN and the two zeros apart).
fn same(a: &PreparedData, b: &PreparedData) -> bool {
    a == b || format!("{a:?}") == format!("{b:?}")
}

#[test]
fn the_prepared_frame_rasterizes_to_the_bytes_drawing_under_the_overlay_drew_before() {
    let (mut drawn, mut refused) = (0, 0);
    for (name, w, h, stream) in states() {
        for threads in [1, 4] {
            let before = stream.render_under_overlay_unprepared(w, h, threads);
            let prepared = stream.prepared(w, h).and_then(|p| p.rasterize(threads));
            assert!(
                before == prepared,
                "{name}, {threads} threads: the prepared frame differs"
            );
            if threads == 1 {
                let now = stream.render_under_overlay(w, h, threads);
                assert!(before == now, "{name}: the drawn frame differs");
            }
            if before.is_ok() {
                drawn += 1;
            } else {
                refused += 1;
            }
        }
    }
    assert!(drawn >= 20, "{drawn} frames drawn");
    assert!(refused >= 2, "{refused} frames refused");
}

#[test]
fn preparing_a_frame_leaves_the_stream_as_it_was_however_often_and_on_any_thread() {
    for (name, w, h, stream) in states() {
        let before = stream.clone();
        let first = stream.prepared(w, h).map(|p| p.export());
        let others: Vec<Result<PreparedData, DrawError>> = std::thread::scope(|s| {
            let calls: Vec<_> = (0..2)
                .map(|_| s.spawn(|| stream.prepared(w, h).map(|p| p.export())))
                .collect();
            calls.into_iter().map(|c| c.join().unwrap()).collect()
        });
        assert!(stream == before, "{name}: preparing changed the stream");
        for other in others {
            let agree = match (&other, &first) {
                (Ok(a), Ok(b)) => same(a, b),
                (Err(a), Err(b)) => a == b,
                _ => false,
            };
            assert!(agree, "{name}: two preparations differ");
        }
    }
}

#[test]
fn an_export_is_a_function_of_the_stream_s_state_and_the_size_alone() {
    for (name, w, h, stream) in states() {
        let Ok(prepared) = stream.prepared(w, h) else {
            continue;
        };
        let (a, b) = (prepared.export(), prepared.export());
        assert!(same(&a, &b), "{name}: two exports of one frame differ");
        let again = stream.clone().prepared(w, h).unwrap().export();
        assert!(
            same(&a, &again),
            "{name}: a copy of the stream exports otherwise"
        );
        assert_eq!(a.version, PREPARED_VERSION);
        assert_eq!(a.size, [w, h]);
        assert_eq!(prepared.size(), (w, h));
        assert_eq!(prepared.version(), PREPARED_VERSION);
        assert_eq!(a.background.len(), (w * h * 4) as usize, "{name}");
    }
}

#[test]
fn the_prepared_frame_refuses_exactly_what_drawing_refuses_with_the_same_error() {
    for (name, w, h, stream) in states() {
        let drawn = stream.render_under_overlay_unprepared(w, h, 1).map(|_| ());
        let prepared = stream.prepared(w, h).map(|_| ());
        assert!(
            drawn == prepared,
            "{name}: {drawn:?} drawn, {prepared:?} prepared"
        );
    }
    let empty = Stream::new();
    assert!(matches!(empty.prepared(4, 4), Err(DrawError::NoView)));
    let (_, w, h, stream) = states().swap_remove(0);
    for (sw, sh) in [(0, h), (w, 0), (100_000, h)] {
        let prepared = stream.prepared(sw, sh).map(|_| ());
        let drawn = stream
            .render_under_overlay_unprepared(sw, sh, 1)
            .map(|_| ());
        assert!(
            matches!(prepared, Err(DrawError::Invalid(_))),
            "{sw} x {sh}"
        );
        assert!(prepared == drawn, "{sw} x {sh}");
    }
    let no_threads = stream.prepared(w, h).unwrap().rasterize(0);
    assert!(no_threads == stream.render_under_overlay_unprepared(w, h, 0));
    assert!(stream.render_under_overlay(w, h, 0) == no_threads);
    let refused = states().into_iter().find(|s| s.0 == "refused").unwrap().3;
    let Err(DrawError::Unsupported(u)) = refused.prepared(16, 9) else {
        panic!("not refused")
    };
    assert!(u.reason.contains("feature"), "{}", u.reason);
    // Drawing with no thread and a frame it refuses: the thread count is refused first, as before.
    assert!(
        refused.render_under_overlay(16, 9, 0) == refused.render_under_overlay_unprepared(16, 9, 0)
    );
}

#[test]
fn what_a_frame_needs_beyond_the_layout_is_stated_and_a_reader_refuses_a_need_it_does_not_know() {
    for (name, w, h, stream) in states() {
        if let Ok(p) = stream.prepared(w, h) {
            assert!(p.needs().is_empty(), "{name}: {:?}", p.needs());
            assert!(p.refuse_unknown(&[]).is_ok());
        }
    }
    let (_, w, h, stream) = states().swap_remove(0);
    let p = stream
        .prepared(w, h)
        .unwrap()
        .stating("a_clip_unknown_here");
    assert_eq!(p.needs(), ["a_clip_unknown_here"]);
    assert_eq!(p.export().needs, vec!["a_clip_unknown_here".to_string()]);
    assert!(p.refuse_unknown(&["a_clip_unknown_here"]).is_ok());
    let Err(DrawError::Unsupported(u)) = p.refuse_unknown(&["another"]) else {
        panic!("a need the reader does not know is not refused")
    };
    assert!(u.reason.contains("a_clip_unknown_here"), "{}", u.reason);
    assert_eq!(u.kind, "prepared");
}

#[test]
fn the_preparation_s_clock_names_its_stages_in_order() {
    let (_, w, h, stream) = states().swap_remove(0);
    let p = stream.prepared(w, h).unwrap();
    let names: Vec<&str> = p.stages().iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "check", "records", "meshes", "registry", "paths", "points", "labels", "entries"
        ]
    );
    // The stages are a breakdown of the preparation's wall time, which also holds the work
    // between them.
    let sum: std::time::Duration = p.stages().iter().map(|(_, d)| *d).sum();
    assert!(sum <= p.preparation(), "{sum:?} > {:?}", p.preparation());
}

fn within(range: [u32; 2], len: usize) -> bool {
    range[0] <= range[1] && range[1] as usize <= len
}

/// Whether `starts` and `items` are bins over `tiles` tiles of rows `0..rows`, each listing its
/// rows once, ascending: the order the rasterizer visits them is their row order.
fn bins_hold(starts: &[u32], items: &[u32], tiles: usize, rows: usize) -> bool {
    starts.len() == tiles + 1
        && starts[0] == 0
        && starts.windows(2).all(|w| w[0] <= w[1])
        && *starts.last().unwrap() as usize == items.len()
        && items.iter().all(|&i| (i as usize) < rows)
        && starts
            .windows(2)
            .all(|w| items[w[0] as usize..w[1] as usize].is_sorted_by(|a, b| a < b))
}

#[test]
fn every_index_of_an_export_lands_in_its_own_tables() {
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for (name, w, h, stream) in states() {
        let Ok(p) = stream.prepared(w, h) else {
            continue;
        };
        let d = p.export();
        let tiles = (w.div_ceil(64) * h.div_ceil(64)) as usize;
        assert_eq!(d.entries.len(), stream.order().len(), "{name}");
        for e in &d.entries {
            assert!(within(e.members, d.entry_objects.len()), "{name}");
        }
        for t in &d.triangles {
            // The corners give back the edge functions the rasterizer tests sub-samples on.
            for k in 0..3 {
                let (a, b) = (t.corners[k], t.corners[(k + 1) % 3]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let e = t.edges[k];
                assert_eq!(
                    [e[0], e[1], e[2]],
                    [dx, -dy, dy * a[0] - dx * a[1]],
                    "{name}"
                );
            }
            assert!(
                t.bbox[0] < t.bbox[2] && t.bbox[2] <= w && t.bbox[3] <= h,
                "{name}"
            );
            assert!((t.record as usize) <= d.registry.len(), "{name}");
            assert!((t.handle as usize) <= d.registry.len(), "{name}");
        }
        let triangle_bins = &d.triangle_bins;
        assert!(
            bins_hold(
                &triangle_bins.starts,
                &triangle_bins.items,
                tiles,
                d.triangles.len()
            ),
            "{name}"
        );
        for l in &d.layers {
            assert!(
                within(l.edges, d.edges.len()) && within(l.flats, d.flats.len()),
                "{name}"
            );
            assert!(within(l.bands, d.bands.len()), "{name}");
            for band in &d.bands[l.bands[0] as usize..l.bands[1] as usize] {
                assert!(within(*band, d.band_edges.len()), "{name}");
                for &edge in &d.band_edges[band[0] as usize..band[1] as usize] {
                    assert!(l.edges[0] <= edge && edge < l.edges[1], "{name}");
                }
            }
            match l.paint {
                0 => {}
                1 => {
                    let g = &d.gradients[l.paint_index as usize];
                    assert!(within(g.stops, d.gradient_stops.len()), "{name}");
                    assert!(within(l.run_rows, d.run_rows.len()), "{name}");
                    assert_eq!(
                        l.run_rows[1] - l.run_rows[0],
                        l.bbox[3] - l.bbox[1],
                        "{name}"
                    );
                }
                2 => assert!((l.paint_index as usize) < d.lit.len(), "{name}"),
                other => panic!("{name}: paint {other}"),
            }
            if l.depth == 1 {
                assert!((l.curve as usize) < d.centrelines.len(), "{name}");
            }
            assert!((l.record as usize) <= d.registry.len(), "{name}");
        }
        for r in &d.run_rows {
            assert!(within(*r, d.runs.len()), "{name}");
        }
        let layer_bins = &d.layer_bins;
        assert!(
            bins_hold(&layer_bins.starts, &layer_bins.items, tiles, d.layers.len()),
            "{name}"
        );
        for c in &d.centrelines {
            assert!(within(c.segments, d.curve_segments.len()), "{name}");
            let segments = c.segments[0]..c.segments[1];
            let tile_starts =
                &d.curve_tile_starts[c.tile_starts[0] as usize..c.tile_starts[1] as usize];
            assert_eq!(
                tile_starts.len(),
                (c.across * c.down + 1) as usize,
                "{name}"
            );
            for s in tile_starts.windows(2) {
                for &seg in &d.curve_tiled[s[0] as usize..s[1] as usize] {
                    assert!(segments.contains(&seg), "{name}");
                }
            }
            for &seg in &d.curve_beyond[c.beyond[0] as usize..c.beyond[1] as usize] {
                assert!(segments.contains(&seg), "{name}");
            }
            let fine = &d.curve_fine_starts[c.fine_starts[0] as usize..c.fine_starts[1] as usize];
            if c.fine_cols > 0 {
                assert_eq!(fine.len() as i64, c.fine_cols * c.fine_rows + 1, "{name}");
            }
            for s in fine.windows(2) {
                for &seg in &d.curve_fine_filed[s[0] as usize..s[1] as usize] {
                    assert!(segments.contains(&seg), "{name}");
                }
            }
            for seg in &d.curve_segments[c.segments[0] as usize..c.segments[1] as usize] {
                for partner in seg.partners {
                    assert!(
                        partner == -1 || segments.contains(&(partner as u32)),
                        "{name}"
                    );
                }
                assert!(
                    seg.cubic == -1
                        || (c.cubics[0] as i64 <= seg.cubic && seg.cubic < c.cubics[1] as i64),
                    "{name}"
                );
            }
            for j in &d.curve_joints[c.joints[0] as usize..c.joints[1] as usize] {
                assert!(segments.contains(&j.segment), "{name}");
            }
        }
        let block_bins = &d.block_bins;
        assert!(
            bins_hold(&block_bins.starts, &block_bins.items, tiles, d.blocks.len()),
            "{name}"
        );
        for o in &d.registry {
            assert!(within(o.points, d.registry_points.len()), "{name}");
            for id in o.identities {
                assert!((id as usize) <= d.identities.len(), "{name}");
            }
        }
        if let Some(labels) = &d.labels {
            assert_eq!(labels.label_of.len(), d.entries.len(), "{name}");
            for b in &labels.behind {
                assert!(within(*b, labels.behind_sheets.len()), "{name}");
            }
            *seen.entry("labels").or_default() += 1;
        }
        for (kind, n) in [
            ("triangles", d.triangles.len()),
            ("layers", d.layers.len()),
            ("gradients", d.gradients.len()),
            ("lit", d.lit.len()),
            ("centrelines", d.centrelines.len()),
            ("blocks", d.blocks.len()),
            ("registry", d.registry.len()),
            ("identities", d.identities.len()),
        ] {
            if n > 0 {
                *seen.entry(kind).or_default() += 1;
            }
        }
    }
    // Every table is exercised by some state.
    for kind in [
        "triangles",
        "layers",
        "gradients",
        "lit",
        "centrelines",
        "blocks",
        "registry",
        "identities",
        "labels",
    ] {
        assert!(
            seen.get(kind).copied().unwrap_or(0) > 0,
            "no state exports {kind}: {seen:?}"
        );
    }
}

#[test]
fn an_entry_names_the_leaf_its_fragments_are_read_as() {
    for (name, w, h, stream) in states() {
        let Ok(p) = stream.prepared(w, h) else {
            continue;
        };
        let d = p.export();
        for (at, e) in stream.order().iter().zip(&d.entries) {
            let record = stream.record(at.slot).unwrap();
            assert_eq!(
                (e.slot, e.part, e.object),
                (at.slot, at.part, record.object),
                "{name}"
            );
            assert_eq!(e.kind, record.kind.code(), "{name}");
            if let Body::Instances(body) = &record.body {
                let members = &d.entry_objects[e.members[0] as usize..e.members[1] as usize];
                assert_eq!(members, &body.objects[..], "{name}");
                assert!(e.per_member > 0, "{name}");
            } else {
                assert_eq!(e.per_member, 0, "{name}");
            }
        }
    }
}

#[test]
fn an_instances_entry_s_stride_names_the_members_the_core_reports_as_leaves() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut checked = 0;
    for (name, w, h, stream) in states() {
        if !name.starts_with("instances-") {
            continue;
        }
        let d = stream.prepared(w, h).unwrap().export();
        let across = w.div_ceil(64) as usize;
        // Per tile, per instances entry, the members its binned triangles and layers name by the
        // export's stride.
        let mut named =
            vec![BTreeMap::<u32, BTreeSet<u32>>::new(); d.triangle_bins.starts.len() - 1];
        let rows = [
            (
                &d.triangle_bins,
                d.triangles
                    .iter()
                    .map(|t| (t.order, t.sub))
                    .collect::<Vec<_>>(),
            ),
            (
                &d.layer_bins,
                d.layers.iter().map(|l| (l.order, l.sub)).collect(),
            ),
        ];
        for (bins, keys) in &rows {
            for (tile, span) in bins.starts.windows(2).enumerate() {
                for &row in &bins.items[span[0] as usize..span[1] as usize] {
                    let (order, sub) = keys[row as usize];
                    let e = &d.entries[order as usize];
                    if e.per_member == 0 {
                        continue;
                    }
                    let members = &d.entry_objects[e.members[0] as usize..e.members[1] as usize];
                    let Some(&member) = members.get((sub / e.per_member) as usize) else {
                        panic!("{name}: sub-order {sub} names no member")
                    };
                    named[tile].entry(order).or_default().insert(member);
                }
            }
        }
        // The tile naming the most members of its least-named entry: the core's report there
        // (`leaf_of`, through its contributors; one call, since each lowers the whole frame).
        let entries: BTreeSet<u32> = named.iter().flat_map(|t| t.keys().copied()).collect();
        assert!(!entries.is_empty(), "{name}: no instances entry drawn");
        let least = |t: &BTreeMap<u32, BTreeSet<u32>>| {
            entries
                .iter()
                .map(|e| t.get(e).map_or(0, |m| m.len()))
                .min()
                .unwrap()
        };
        let tile = (0..named.len())
            .max_by_key(|&t| (least(&named[t]), usize::MAX - t))
            .unwrap();
        let (x0, y0) = ((tile % across) as u32 * 64, (tile / across) as u32 * 64);
        let reported: BTreeSet<u32> = stream
            .contributors(x0, y0, x0 + 64, y0 + 64)
            .unwrap()
            .values()
            .flat_map(|p| p.leaves.iter().map(|l| l.object))
            .collect();
        // Every member the core reports there is one the stride names there, and it reports
        // several of each entry.
        for order in &entries {
            let e = &d.entries[*order as usize];
            let members = &d.entry_objects[e.members[0] as usize..e.members[1] as usize];
            let by_stride = named[tile].get(order).cloned().unwrap_or_default();
            let seen: Vec<u32> = members
                .iter()
                .copied()
                .filter(|m| reported.contains(m))
                .collect();
            assert!(seen.len() >= 2, "{name}: {} members reported", seen.len());
            for m in seen {
                assert!(
                    by_stride.contains(&m),
                    "{name}: member {m} is reported but the stride names no row of it there"
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= 2, "{checked} instances entries checked");
}

/// A flat view whose frame and mapping centres are off the origin, so a map's offset depends on
/// the size it is taken at.
fn off_centre_view(width: u32, height: u32) -> View {
    let mut view = common::flat_view(width, height, [0.1, 0.1, 0.1, 1.0]);
    view.frame_center = [0.25, 0.125, 0.0];
    view.mapping_centre = [0.5, -0.25, 0.0];
    view
}

#[test]
fn the_view_s_maps_are_taken_at_the_size_the_frame_is_drawn_at() {
    let view = off_centre_view(160, 90);
    let corners = [
        [-3.0, -2.0, 0.0],
        [2.5, -1.5, 0.0],
        [3.0, 2.0, 0.0],
        [-2.0, 1.5, 0.0],
    ];
    let shape = common::meshes::quad(corners);
    let record = common::meshes::mesh_record(1, &shape, [0.9, 0.6, 0.1, 1.0], Space::Screen);
    let stream = common::meshes::stream_of(view.clone(), &[(shape, record)], &[1]);
    let mut maps = Vec::new();
    for (w, h) in [(160, 90), (320, 180), (96, 54)] {
        let d = stream.prepared(w, h).unwrap().export();
        let of = |kind| {
            let m = FrameMap::of_kind(&view, kind, w, h);
            [m.xx, m.yy, m.x0, m.y0]
        };
        assert_eq!(d.view.map_paths, of(RecordKind::Path), "{w} x {h}");
        assert_eq!(d.view.map_points, of(RecordKind::Points), "{w} x {h}");
        // The paths' map puts the quad's corners where the lowering put its triangles' corners.
        let [xx, yy, x0, y0] = d.view.map_paths;
        let at: Vec<[f64; 2]> = corners
            .iter()
            .map(|p| [(xx * p[0] + x0) * 256.0, (yy * p[1] + y0) * 256.0])
            .collect();
        assert_eq!(d.triangles.len(), 2, "{w} x {h}");
        for t in &d.triangles {
            for c in t.corners {
                assert!(
                    at.iter().any(|a| (a[0] - c[0] as f64).abs() <= 0.501
                        && (a[1] - c[1] as f64).abs() <= 0.501),
                    "{w} x {h}: corner {c:?} is at none of {at:?}"
                );
            }
        }
        maps.push(d.view.map_paths);
    }
    assert!(maps[0] != maps[1] && maps[1] != maps[2], "{maps:?}");
}

#[test]
fn a_triangle_cut_by_the_guard_band_is_several_rows_in_the_order_the_core_draws_them() {
    // A triangle reaching about 225,000 pixels to the right: the guard band (65,536 pixels) cuts
    // it into a quadrilateral, fanned into two triangles of one order and sub-order.
    let shape = Shape::new(ShapeData::Mesh {
        positions: vec![[-6.0, -3.5, 0.0], [-6.0, 3.5, 0.0], [20000.0, 0.0, 0.0]],
        triangles: vec![[0, 1, 2]],
        normals: None,
    });
    let stream = common::meshes::stream_of(
        common::flat_view(160, 90, [0.1, 0.1, 0.1, 1.0]),
        &[(
            shape.clone(),
            common::meshes::mesh_record(1, &shape, [0.9, 0.6, 0.1, 0.5], Space::Screen),
        )],
        &[1],
    );
    let d = stream.prepared(160, 90).unwrap().export();
    assert!(d.triangles.len() >= 2, "{} rows", d.triangles.len());
    let first = &d.triangles[0];
    for t in &d.triangles {
        assert_eq!(
            (t.order, t.sub, t.surface),
            (first.order, first.sub, first.surface)
        );
    }
    // Two rows sharing that key are told apart by their index alone.
    assert!(d.triangles[0].corners != d.triangles[1].corners);
    // Every tile visits the pieces it holds in row order, which is the order the core's
    // rasterizer visits them, and the pieces reach the frame's tiles.
    let tiles = (160u32.div_ceil(64) * 90u32.div_ceil(64)) as usize;
    let bins = &d.triangle_bins;
    assert!(bins_hold(
        &bins.starts,
        &bins.items,
        tiles,
        d.triangles.len()
    ));
    assert!(bins.starts.windows(2).any(|w| w[1] - w[0] >= 2));
    // And the frame drawn through them is the one the core drew before.
    for threads in [1, 4] {
        assert!(
            stream.prepared(160, 90).unwrap().rasterize(threads)
                == stream.render_under_overlay_unprepared(160, 90, threads)
        );
    }
}

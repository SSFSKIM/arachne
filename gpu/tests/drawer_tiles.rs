//! Counted tiles and batches: a frame drawn in one batch and in many, its lists arriving in
//! another order, its batches packed from counts too low (and so thrown away and drawn again),
//! drawn twice: the same bytes every way. Overdraw concentrated in one tile splits it down to
//! pixels; a pixel past the pool or past the resolve's loop bound is refused by name.

mod drawer_support;

use arachne_core::stream::Stream;
use arachne_core::xf::*;
use arachne_gpu::DrawError;
use arachne_gpu::drawer::{Arm, COVERAGE, Drawn, LOOP_BOUND, Tuning, UNDECIDED};
use drawer_support::core_common::flat_view;
use drawer_support::core_common::streams::every_state;
use drawer_support::{core_frame, drawer, gap};

fn state(name: &str) -> (u32, u32, Stream) {
    every_state()
        .into_iter()
        .find(|(n, ..)| n == name)
        .map(|(_, w, h, s)| (w, h, s))
        .unwrap_or_else(|| panic!("no state {name}"))
}

fn same(a: &Drawn, b: &Drawn, what: &str) {
    assert!(a.rgba == b.rgba, "{what}: the bytes differ");
    assert!(a.resolves == b.resolves, "{what}: the resolves differ");
    assert!(a.flags == b.flags, "{what}: the flags differ");
}

#[test]
fn a_frame_draws_the_same_bytes_in_one_batch_or_many_in_any_arrival_order_and_twice() {
    for name in ["mesh-sphere-ce", "gradient"] {
        let (w, h, stream) = state(name);
        let core = core_frame(&stream, w, h).unwrap();
        for arm in [Arm::Exact, Arm::Approximate] {
            let mut d = drawer(w, h);
            d.set_arm(arm);
            // At the pool one binding holds: as few batches as the frame's fragments take (one or
            // two, as the pool record's scratch grows with the loop bound).
            let one = d.draw_data(&core.data).unwrap();
            assert_eq!(one.stats.discarded_batches, 0, "{name} {arm:?}");
            let again = d.draw_data(&core.data).unwrap();
            same(&one, &again, &format!("{name} {arm:?}: two calls"));

            let pool = (one.stats.fragments / 7).max(64);
            d.tune(Tuning {
                pool_records: Some(pool),
                chunk_bytes: Some(4096),
                ..Tuning::default()
            });
            let many = d.draw_data(&core.data).unwrap();
            println!(
                "{name} {arm:?}: {} fragments; {} batches of at most {pool}, {} chunks",
                one.stats.fragments, many.stats.batches, many.stats.chunks
            );
            assert!(
                many.stats.batches > 3 && many.stats.batches > one.stats.batches,
                "{name} {arm:?}: {:?} against {:?}",
                many.stats,
                one.stats
            );
            if name.starts_with("mesh") {
                assert!(many.stats.chunks > 1, "{name} {arm:?}: {:?}", many.stats);
            }
            assert_eq!(many.stats.fragments, one.stats.fragments);
            same(&one, &many, &format!("{name} {arm:?}: many batches"));

            d.tune(Tuning {
                pool_records: Some(pool),
                chunk_bytes: Some(4096),
                reverse: true,
                ..Tuning::default()
            });
            same(
                &one,
                &d.draw_data(&core.data).unwrap(),
                &format!("{name} {arm:?}: reversed"),
            );

            d.tune(Tuning {
                pool_records: Some(pool),
                undercount: 4,
                ..Tuning::default()
            });
            let redrawn = d.draw_data(&core.data).unwrap();
            println!(
                "{name} {arm:?}: under-counted: {} batches kept, {} thrown away, {} rounds",
                redrawn.stats.batches, redrawn.stats.discarded_batches, redrawn.stats.rounds
            );
            assert!(
                redrawn.stats.discarded_batches > 0,
                "{name} {arm:?}: {:?}",
                redrawn.stats
            );
            assert!(redrawn.stats.rounds > 1);
            assert_eq!(redrawn.stats.fragments, one.stats.fragments);
            same(&one, &redrawn, &format!("{name} {arm:?}: under-counted"));
        }
    }
}

/// `count` translucent squares stacked over one small region of a flat frame.
fn stacked(count: u32) -> Stream {
    let mut items = Vec::new();
    for i in 0..count {
        let shape = Shape::new(ShapeData::Path {
            points: drawer_support::core_common::square_points(0.6 + 0.0004 * f64::from(i % 7)),
        });
        let mut r = Record::new(RecordKind::Path, i + 1, 100 + i + 1);
        r.geometry.shape_a = Some(shape.key());
        let c = f64::from(i % 5) / 5.0;
        r.paint.fill = Paint::One([c, 1.0 - c, 0.5, 0.3]);
        items.push((shape, r));
    }
    let order: Vec<u32> = (1..=count).collect();
    let d =
        arachne_core::probes::first_delta(flat_view(160, 90, [0.0, 0.0, 0.0, 1.0]), &items, &order);
    let mut s = Stream::new();
    s.apply(&d).expect("the stack's delta applies");
    s
}

fn refusal(result: Result<Drawn, DrawError>) -> String {
    match result {
        Err(DrawError::Unsupported(what)) => what,
        Err(other) => panic!("not a refusal: {other}"),
        Ok(d) => panic!("drawn ({:?}), where it must be refused", d.stats),
    }
}

#[test]
fn overdraw_in_one_tile_splits_it_to_pixels_and_a_pixel_past_the_pool_or_the_loop_bound_is_refused()
{
    let depth = 40;
    let stream = stacked(depth);
    let core = core_frame(&stream, 160, 90).unwrap();
    let mut d = drawer(160, 90);
    let whole = d.draw_data(&core.data).unwrap();
    let g = gap(&core, &whole, 160, UNDECIDED | COVERAGE);
    assert_eq!(g.past_one, 0, "{g:?}");
    assert_eq!(whole.stats.deepest, depth);
    assert_eq!(whole.stats.split_tiles, 0);

    // A pool smaller than one tile's fragments and larger than one pixel's: the tiles holding the
    // stack are counted again per pixel and cut, and the bytes are the same.
    d.tune(Tuning {
        pool_records: Some(u64::from(depth) * 30),
        ..Tuning::default()
    });
    let split = d.draw_data(&core.data).unwrap();
    println!(
        "stack of {depth}: {} fragments, {} tiles split, {} batches",
        whole.stats.fragments, split.stats.split_tiles, split.stats.batches
    );
    assert!(split.stats.split_tiles > 0, "{:?}", split.stats);
    assert!(split.stats.batches > 4, "{:?}", split.stats);
    same(&whole, &split, "split");

    // A pool below one pixel's fragments: refused, naming a pixel and its count.
    d.tune(Tuning {
        pool_records: Some(u64::from(depth) - 1),
        ..Tuning::default()
    });
    let why = refusal(d.draw_data(&core.data));
    assert!(
        why.contains("pixel (") && why.contains(&format!("holds {depth} fragments")),
        "{why}"
    );
    // Counted too low, the same pixel is found by its batch's own allocation.
    d.tune(Tuning {
        pool_records: Some(u64::from(depth) - 1),
        undercount: 1000,
        ..Tuning::default()
    });
    let why = refusal(d.draw_data(&core.data));
    assert!(
        why.contains("pixel (") && why.contains(&format!("holds {depth} fragments")),
        "{why}"
    );

    // At the resolve's loop bound, drawn as the core draws it; one past it, refused with its count.
    let at = core_frame(&stacked(LOOP_BOUND), 160, 90).unwrap();
    let drawn = drawer(160, 90).draw_data(&at.data).unwrap();
    assert_eq!(drawn.stats.deepest, LOOP_BOUND);
    let g = gap(&at, &drawn, 160, UNDECIDED | COVERAGE);
    assert_eq!(g.past_one, 0, "{g:?}");
    let past = stacked(LOOP_BOUND + 1).prepared(160, 90).unwrap().export();
    let why = refusal(drawer(160, 90).draw_data(&past));
    assert!(
        why.contains(&format!(
            "holds {} fragments, past the {LOOP_BOUND} one pixel's resolve holds",
            LOOP_BOUND + 1
        )),
        "{why}"
    );

    // Thousands in one pixel: past the bound (only the refusal is asserted, so the core does not
    // draw it).
    let deep = stacked(2000).prepared(160, 90).unwrap().export();
    let why = refusal(drawer(160, 90).draw_data(&deep));
    // The pixel named is any of the stack's, whose count lies past the bound.
    assert!(
        why.contains("pixel (")
            && why.contains(&format!(
                "fragments, past the {LOOP_BOUND} one pixel's resolve holds"
            )),
        "{why}"
    );
}

//! A frame's files, in `<out>/<seq>/`:
//!
//! - `frame.json`: its status, why it was refused, its size and counts, the mismatch set's groups,
//!   the tie regions, each object's footprints and counts (`README.md` beside this crate);
//! - for a judged frame, `members.png` (one byte per pixel: 0, or the pixel's strength) and
//!   `classes.png` (one byte per pixel: 0 nothing drawn, 1 decisive agreement, 2 tied, 3 unable or
//!   open, 4 mismatched) and `decisive.png` (one byte per pixel: how many of its 16 samples are
//!   decisive, agreeing or mismatched, 0 to 16) and `ties.png` (the pixel's tie region, its index
//!   into `tie_regions` from 1, or 0; 16-bit where there are more than 255);
//! - with the aid asked for, `aid.png`: each member pixel painted by its strength over the core's
//!   frame dimmed, for triage and sheets. Nothing reads it.

use std::path::Path;

use crate::json::Json;
use crate::read::{Area, Counts, Reading};
use crate::{Frame, Outcome, Refused, png};

fn area(a: &Option<Area>) -> Json {
    match a {
        None => Json::Null,
        Some(a) => Json::obj([
            ("pixels", Json::int(a.pixels)),
            (
                "box",
                Json::Arr(a.bbox.iter().map(|v| Json::int(*v)).collect()),
            ),
        ]),
    }
}

fn names(v: &[String]) -> Json {
    Json::Arr(v.iter().map(|s| Json::str(s.clone())).collect())
}

fn bbox(b: &[u32; 4]) -> Json {
    Json::Arr(b.iter().map(|v| Json::int(*v)).collect())
}

fn tally(m: &std::collections::BTreeMap<String, u64>) -> Json {
    Json::obj(m.iter().map(|(k, v)| (k.clone(), Json::int(*v))))
}

fn counts(c: &Counts) -> Vec<(&'static str, Json)> {
    vec![
        ("samples", Json::int(c.samples)),
        ("decisive", Json::int(c.decisive())),
        ("agree", Json::int(c.agree)),
        (
            "tie",
            Json::obj([
                ("band", Json::int(c.tie_band)),
                ("either", Json::int(c.tie_either)),
                ("policy", Json::int(c.tie_policy)),
                ("exact", Json::int(c.tie_exact)),
            ]),
        ),
        ("unable", tally(&c.unable)),
        ("open", tally(&c.open)),
        (
            "mismatch",
            Json::obj([
                ("order", Json::int(c.mismatch_order)),
                ("presence", Json::int(c.mismatch_presence)),
                ("coverage", Json::int(c.mismatch_coverage)),
                ("colour", Json::int(c.mismatch_colour)),
            ]),
        ),
        ("hidden_differences", Json::int(c.hidden_differences)),
        ("colour_outside", Json::int(c.colour_outside)),
        (
            "excess",
            Json::obj([
                ("reads", Json::int(c.excess_reads)),
                ("over", Json::int(c.excess_over)),
                ("untested", Json::int(c.excess_untested)),
            ]),
        ),
    ]
}

/// `frame.json`'s value for a frame.
pub fn frame_json(f: &Frame) -> Json {
    let refused = |r: &[Refused]| {
        Json::Arr(
            r.iter()
                .map(|r| {
                    Json::obj([
                        ("reason", Json::str(r.reason.clone())),
                        ("detail", Json::str(r.detail.clone())),
                    ])
                })
                .collect(),
        )
    };
    let (status, refusals, reading) = match &f.outcome {
        Outcome::Judged(r) => ("judged", Json::Arr(Vec::new()), Some(&**r)),
        Outcome::TruthUnable(r) => ("truth_unable", refused(r), None),
        Outcome::Unfaithful(r) => ("unfaithful", refused(r), None),
    };
    let empty = Counts::default();
    let c = reading.map_or(&empty, |r| &r.counts);
    let mut members = vec![
        ("seq", Json::int(f.seq)),
        ("status", Json::str(status)),
        ("refused", refusals),
        (
            "size",
            Json::Arr(f.size.iter().map(|v| Json::int(*v)).collect()),
        ),
    ];
    members.extend(counts(c));
    let groups = reading.map_or(Vec::new(), |r| {
        r.groups
            .iter()
            .map(|g| {
                Json::obj([
                    ("box", bbox(&g.bbox)),
                    ("pixels", Json::int(g.pixels)),
                    ("samples", Json::int(g.samples)),
                    ("objects", names(&g.objects)),
                    ("kind", Json::str(g.kind.clone())),
                    ("name", Json::str(g.name.clone())),
                    ("peak", Json::int(g.peak)),
                ])
            })
            .collect()
    });
    let tie_regions = reading.map_or(Vec::new(), |r| {
        r.tie_regions
            .iter()
            .map(|t| {
                Json::obj([
                    ("box", bbox(&t.bbox)),
                    ("pixels", Json::int(t.pixels)),
                    ("objects", names(&t.objects)),
                    ("peak", Json::int(t.peak)),
                ])
            })
            .collect()
    });
    let footprints = reading.map_or(Vec::new(), |r| {
        r.footprints
            .iter()
            .map(|(name, fp)| {
                (
                    name.clone(),
                    Json::obj([
                        ("shown", area(&fp.shown)),
                        ("must", area(&fp.must)),
                        ("may", area(&fp.may)),
                        ("missing", area(&fp.missing)),
                        ("extra", area(&fp.extra)),
                        ("presence", fp.presence.map_or(Json::Null, Json::str)),
                        ("source", fp.source.clone().map_or(Json::Null, Json::Str)),
                    ]),
                )
            })
            .collect()
    });
    let by_pair = reading.map_or(Vec::new(), |r| {
        r.by_pair
            .iter()
            .map(|(key, p)| {
                (
                    key.clone(),
                    Json::obj([
                        ("tie", Json::int(p.tie)),
                        ("exact", Json::int(p.exact)),
                        ("decisive", Json::int(p.decisive)),
                        ("mismatch", Json::int(p.mismatch)),
                    ]),
                )
            })
            .collect()
    });
    let by_object = reading.map_or(Vec::new(), |r| {
        r.by_object
            .iter()
            .map(|(name, o)| {
                (
                    name.clone(),
                    Json::obj([
                        ("decisive", Json::int(o.decisive)),
                        ("agree", Json::int(o.agree)),
                        ("tie", Json::int(o.tie)),
                        ("unable", Json::int(o.unable)),
                        ("open", Json::int(o.open)),
                        ("mismatch", Json::int(o.mismatch)),
                        ("colour_outside", Json::int(o.colour_outside)),
                    ]),
                )
            })
            .collect()
    });
    members.extend([
        ("groups", Json::Arr(groups)),
        ("tie_regions", Json::Arr(tie_regions)),
        ("footprints", Json::Obj(footprints)),
        ("by_object", Json::Obj(by_object)),
        ("by_pair", Json::Obj(by_pair)),
    ]);
    Json::obj(members)
}

/// The aid's picture: each member pixel by its strength, from pale (1) to red (255), over the
/// core's frame (`rgba`) at a third of its brightness.
pub fn aid(r: &Reading, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(r.members.len() * 3);
    for (i, m) in r.members.iter().enumerate() {
        if *m > 0 {
            out.extend([255, 255 - *m, 255 - *m]);
        } else {
            out.extend(rgba[i * 4..i * 4 + 3].iter().map(|v| v / 3));
        }
    }
    out
}

/// `ties.png`: one byte per pixel, the pixel's tie region as its index into `tie_regions` from 1,
/// or 0; two bytes per pixel (16-bit greyscale) where the frame has more than 255 regions.
pub fn ties_png(r: &Reading) -> Vec<u8> {
    if r.tie_regions.len() <= 255 {
        let bytes: Vec<u8> = r.ties.iter().map(|v| *v as u8).collect();
        png::grey(r.width, r.height, &bytes)
    } else {
        png::grey16(r.width, r.height, &r.ties)
    }
}

/// Writes a frame's files into `dir/<seq>/`, with the aid where asked and the frame was drawn.
pub fn write_frame(dir: &Path, f: &Frame, with_aid: bool) -> Result<(), String> {
    let at = dir.join(f.seq.to_string());
    std::fs::create_dir_all(&at).map_err(|e| format!("{}: {e}", at.display()))?;
    let write = |name: &str, bytes: &[u8]| {
        let p = at.join(name);
        std::fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))
    };
    write("frame.json", frame_json(f).text().as_bytes())?;
    if let Outcome::Judged(r) = &f.outcome {
        write("members.png", &png::grey(r.width, r.height, &r.members))?;
        write("classes.png", &png::grey(r.width, r.height, &r.classes))?;
        write("decisive.png", &png::grey(r.width, r.height, &r.decisive))?;
        write("ties.png", &ties_png(r))?;
        if with_aid && let Some(rgba) = &f.pixels {
            write("aid.png", &png::rgb(r.width, r.height, &aid(r, rgba)))?;
        }
    }
    Ok(())
}

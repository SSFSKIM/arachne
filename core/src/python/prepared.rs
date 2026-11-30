//! `Stream.prepared`: the prepared frame's arrays ([`PreparedData`]) as NumPy arrays under the
//! same names, a structured array where a row has fields (built by `arachne_core._prepared`).

use crate::prepared::*;
use numpy::{Element, PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// One table: its row count and its columns, each a flat array with the shape of one row's value.
struct Table<'py> {
    py: Python<'py>,
    rows: usize,
    columns: Vec<(&'static str, Bound<'py, PyAny>, Vec<usize>)>,
}

impl<'py> Table<'py> {
    fn new(py: Python<'py>, rows: usize) -> Table<'py> {
        Table {
            py,
            rows,
            columns: Vec::new(),
        }
    }

    fn col<T: Element>(mut self, name: &'static str, shape: &[usize], flat: Vec<T>) -> Table<'py> {
        let array = PyArray1::from_vec(self.py, flat).into_any();
        self.columns.push((name, array, shape.to_vec()));
        self
    }

    fn build(self) -> PyResult<Bound<'py, PyAny>> {
        let columns = PyList::empty(self.py);
        for (name, array, shape) in self.columns {
            columns.append((name, array, shape))?;
        }
        self.py
            .import("arachne_core._prepared")?
            .getattr("table")?
            .call1((self.rows, columns))
    }
}

/// Rows of `K` values as an array `(rows, K)`.
fn rows_of<'py, T: Element + Copy, const K: usize>(
    py: Python<'py>,
    rows: &[[T; K]],
) -> PyResult<Bound<'py, PyAny>> {
    let flat: Vec<T> = rows.iter().flatten().copied().collect();
    Ok(PyArray1::from_vec(py, flat)
        .reshape([rows.len(), K])?
        .into_any())
}

fn list_of<'py, T: Element + Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyAny> {
    PyArray1::from_vec(py, v.to_vec()).into_any()
}

fn bins<'py>(py: Python<'py>, out: &Bound<'py, PyDict>, name: &str, b: &Bins) -> PyResult<()> {
    out.set_item(format!("{name}_starts"), list_of(py, &b.starts))?;
    out.set_item(format!("{name}_items"), list_of(py, &b.items))
}

/// The prepared frame as a dict of NumPy arrays.
pub(super) fn to_dict<'py>(py: Python<'py>, d: &PreparedData) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("version", d.version)?;
    out.set_item("size", (d.size[0], d.size[1]))?;
    out.set_item("needs", d.needs.clone())?;
    let (w, h) = (d.size[0] as usize, d.size[1] as usize);
    out.set_item(
        "background",
        PyArray1::from_vec(py, d.background.clone()).reshape([h, w, 4])?,
    )?;

    let e = &d.entries;
    let entries = Table::new(py, e.len())
        .col("slot", &[], e.iter().map(|r| r.slot).collect())
        .col("object", &[], e.iter().map(|r| r.object).collect())
        .col("part", &[], e.iter().map(|r| r.part).collect())
        .col("kind", &[], e.iter().map(|r| r.kind).collect())
        .col("drawn", &[], e.iter().map(|r| r.drawn).collect())
        .col("overlay", &[], e.iter().map(|r| r.overlay).collect())
        .col("label", &[], e.iter().map(|r| r.label).collect())
        .col("members", &[2], e.iter().flat_map(|r| r.members).collect())
        .col("per_member", &[], e.iter().map(|r| r.per_member).collect())
        .build()?;
    out.set_item("entries", entries)?;
    out.set_item("entry_objects", list_of(py, &d.entry_objects))?;

    let t = &d.triangles;
    let triangles = Table::new(py, t.len())
        .col(
            "corners",
            &[3, 2],
            t.iter()
                .flat_map(|r| r.corners.into_iter().flatten())
                .collect(),
        )
        .col(
            "edges",
            &[3, 4],
            t.iter()
                .flat_map(|r| r.edges.into_iter().flatten())
                .collect(),
        )
        .col("bbox", &[4], t.iter().flat_map(|r| r.bbox).collect())
        .col("depth", &[4], t.iter().flat_map(|r| r.depth).collect())
        .col("colour", &[], t.iter().map(|r| r.colour).collect())
        .col("flat", &[4], t.iter().flat_map(|r| r.flat).collect())
        .col(
            "channels",
            &[3, 4],
            t.iter()
                .flat_map(|r| r.channels.into_iter().flatten())
                .collect(),
        )
        .col("alpha", &[], t.iter().map(|r| r.alpha).collect())
        .col("opaque", &[], t.iter().map(|r| r.opaque).collect())
        .col("order", &[], t.iter().map(|r| r.order).collect())
        .col("sub", &[], t.iter().map(|r| r.sub).collect())
        .col("surface", &[], t.iter().map(|r| r.surface).collect())
        .col(
            "identities",
            &[4],
            t.iter().flat_map(|r| r.identities).collect(),
        )
        .col("handle", &[], t.iter().map(|r| r.handle).collect())
        .col("record", &[], t.iter().map(|r| r.record).collect())
        .col("snap", &[], t.iter().map(|r| r.snap).collect())
        .col("wide", &[], t.iter().map(|r| r.wide).collect())
        .build()?;
    out.set_item("triangles", triangles)?;
    bins(py, &out, "triangle_bins", &d.triangle_bins)?;

    let l = &d.layers;
    let layers = Table::new(py, l.len())
        .col("order", &[], l.iter().map(|r| r.order).collect())
        .col("sub", &[], l.iter().map(|r| r.sub).collect())
        .col("bbox", &[4], l.iter().flat_map(|r| r.bbox).collect())
        .col("paint", &[], l.iter().map(|r| r.paint).collect())
        .col("solid", &[4], l.iter().flat_map(|r| r.solid).collect())
        .col(
            "paint_index",
            &[],
            l.iter().map(|r| r.paint_index).collect(),
        )
        .col(
            "run_rows",
            &[2],
            l.iter().flat_map(|r| r.run_rows).collect(),
        )
        .col("opaque", &[], l.iter().map(|r| r.opaque).collect())
        .col("depth", &[], l.iter().map(|r| r.depth).collect())
        .col("plane", &[4], l.iter().flat_map(|r| r.plane).collect())
        .col("curve", &[], l.iter().map(|r| r.curve).collect())
        .col("body", &[], l.iter().map(|r| r.body).collect())
        .col(
            "identities",
            &[4],
            l.iter().flat_map(|r| r.identities).collect(),
        )
        .col("snap", &[], l.iter().map(|r| r.snap).collect())
        .col("wide", &[], l.iter().map(|r| r.wide).collect())
        .col("own", &[], l.iter().map(|r| r.own).collect())
        .col("shift", &[], l.iter().map(|r| r.shift).collect())
        .col("on_fill", &[], l.iter().map(|r| r.on_fill).collect())
        .col(
            "on_plane",
            &[4, 4],
            l.iter()
                .flat_map(|r| r.on_plane.into_iter().flatten())
                .collect(),
        )
        .col(
            "on_plane_set",
            &[4],
            l.iter().flat_map(|r| r.on_plane_set).collect(),
        )
        .col("record", &[], l.iter().map(|r| r.record).collect())
        .col("edges", &[2], l.iter().flat_map(|r| r.edges).collect())
        .col("flats", &[2], l.iter().flat_map(|r| r.flats).collect())
        .col("band0", &[], l.iter().map(|r| r.band0).collect())
        .col("bands", &[2], l.iter().flat_map(|r| r.bands).collect())
        .build()?;
    out.set_item("layers", layers)?;
    bins(py, &out, "layer_bins", &d.layer_bins)?;

    let g = &d.edges;
    let edges = Table::new(py, g.len())
        .col("x0", &[], g.iter().map(|r| r.x0).collect())
        .col("y0", &[], g.iter().map(|r| r.y0).collect())
        .col("x1", &[], g.iter().map(|r| r.x1).collect())
        .col("y1", &[], g.iter().map(|r| r.y1).collect())
        .col("dir", &[], g.iter().map(|r| r.dir).collect())
        .build()?;
    out.set_item("edges", edges)?;
    out.set_item("flats", rows_of(py, &d.flats)?)?;
    out.set_item("bands", rows_of(py, &d.bands)?)?;
    out.set_item("band_edges", list_of(py, &d.band_edges))?;
    out.set_item("run_rows", rows_of(py, &d.run_rows)?)?;
    out.set_item("runs", rows_of(py, &d.runs)?)?;

    let g = &d.gradients;
    let gradients = Table::new(py, g.len())
        .col(
            "transform",
            &[3, 3],
            g.iter()
                .flat_map(|r| r.transform.into_iter().flatten())
                .collect(),
        )
        .col("offset", &[2], g.iter().flat_map(|r| r.offset).collect())
        .col("p1", &[2], g.iter().flat_map(|r| r.p1).collect())
        .col("p2", &[2], g.iter().flat_map(|r| r.p2).collect())
        .col("stops", &[2], g.iter().flat_map(|r| r.stops).collect())
        .col("opaque", &[], g.iter().map(|r| r.opaque).collect())
        .build()?;
    out.set_item("gradients", gradients)?;
    let s = &d.gradient_stops;
    let stops = Table::new(py, s.len())
        .col("position", &[], s.iter().map(|r| r.position).collect())
        .col("colour", &[4], s.iter().flat_map(|r| r.colour).collect())
        .build()?;
    out.set_item("gradient_stops", stops)?;

    let t = &d.lit;
    let lit = Table::new(py, t.len())
        .col("linear", &[3], t.iter().flat_map(|r| r.linear).collect())
        .col("alpha", &[], t.iter().map(|r| r.alpha).collect())
        .col(
            "corner",
            &[2, 2],
            t.iter()
                .flat_map(|r| r.corner.into_iter().flatten())
                .collect(),
        )
        .col(
            "e1",
            &[2, 2],
            t.iter().flat_map(|r| r.e1.into_iter().flatten()).collect(),
        )
        .col(
            "e2",
            &[2, 2],
            t.iter().flat_map(|r| r.e2.into_iter().flatten()).collect(),
        )
        .col("inverse", &[2], t.iter().flat_map(|r| r.inverse).collect())
        .col(
            "shares",
            &[2, 3],
            t.iter()
                .flat_map(|r| r.shares.into_iter().flatten())
                .collect(),
        )
        .col("origin", &[2], t.iter().flat_map(|r| r.origin).collect())
        .col("along", &[2], t.iter().flat_map(|r| r.along).collect())
        .col("side", &[], t.iter().map(|r| r.side).collect())
        .build()?;
    out.set_item("lit", lit)?;

    let c = &d.centrelines;
    let centrelines = Table::new(py, c.len())
        .col(
            "segments",
            &[2],
            c.iter().flat_map(|r| r.segments).collect(),
        )
        .col("margin", &[], c.iter().map(|r| r.margin).collect())
        .col("across", &[], c.iter().map(|r| r.across).collect())
        .col("down", &[], c.iter().map(|r| r.down).collect())
        .col(
            "tile_starts",
            &[2],
            c.iter().flat_map(|r| r.tile_starts).collect(),
        )
        .col("beyond", &[2], c.iter().flat_map(|r| r.beyond).collect())
        .col(
            "fine_origin",
            &[2],
            c.iter().flat_map(|r| r.fine_origin).collect(),
        )
        .col("fine_cols", &[], c.iter().map(|r| r.fine_cols).collect())
        .col("fine_rows", &[], c.iter().map(|r| r.fine_rows).collect())
        .col(
            "fine_starts",
            &[2],
            c.iter().flat_map(|r| r.fine_starts).collect(),
        )
        .col("joints", &[2], c.iter().flat_map(|r| r.joints).collect())
        .col("splits", &[2], c.iter().flat_map(|r| r.splits).collect())
        .col("cubics", &[2], c.iter().flat_map(|r| r.cubics).collect())
        .col(
            "joined_most",
            &[],
            c.iter().map(|r| r.joined_most).collect(),
        )
        .col("scale", &[], c.iter().map(|r| r.scale).collect())
        .build()?;
    out.set_item("centrelines", centrelines)?;
    let s = &d.curve_segments;
    let segments = Table::new(py, s.len())
        .col("p0", &[2], s.iter().flat_map(|r| r.p0).collect())
        .col("k0", &[], s.iter().map(|r| r.k0).collect())
        .col("p1", &[2], s.iter().flat_map(|r| r.p1).collect())
        .col("k1", &[], s.iter().map(|r| r.k1).collect())
        .col("error", &[], s.iter().map(|r| r.error).collect())
        .col("turn", &[], s.iter().map(|r| r.turn).collect())
        .col(
            "partners",
            &[2],
            s.iter().flat_map(|r| r.partners).collect(),
        )
        .col("cubic", &[], s.iter().map(|r| r.cubic).collect())
        .col("bounds", &[4], s.iter().flat_map(|r| r.bounds).collect())
        .build()?;
    out.set_item("curve_segments", segments)?;
    let j = &d.curve_joints;
    let joints = Table::new(py, j.len())
        .col("segment", &[], j.iter().map(|r| r.segment).collect())
        .col("end", &[], j.iter().map(|r| r.end).collect())
        .col("gap", &[], j.iter().map(|r| r.gap).collect())
        .col("tol", &[], j.iter().map(|r| r.tol).collect())
        .col("key", &[], j.iter().map(|r| r.key).collect())
        .col("split", &[], j.iter().map(|r| r.split).collect())
        .build()?;
    out.set_item("curve_joints", joints)?;
    out.set_item("curve_splits", rows_of(py, &d.curve_splits)?)?;
    let f = &d.curve_cubics;
    let cubics = Table::new(py, f.len())
        .col("length", &[], f.iter().map(|r| r.length).collect())
        .col("step", &[], f.iter().map(|r| r.step).collect())
        .col("chord", &[], f.iter().map(|r| r.chord).collect())
        .col("far", &[], f.iter().map(|r| r.far).collect())
        .col("lateral", &[], f.iter().map(|r| r.lateral).collect())
        .col("along", &[2], f.iter().flat_map(|r| r.along).collect())
        .col("low", &[], f.iter().map(|r| r.low).collect())
        .col("high", &[], f.iter().map(|r| r.high).collect())
        .col("kmax", &[], f.iter().map(|r| r.kmax).collect())
        .col("kends", &[], f.iter().map(|r| r.kends).collect())
        .col("span", &[], f.iter().map(|r| r.span).collect())
        .col("adjacent", &[], f.iter().map(|r| r.adjacent).collect())
        .col("slope", &[], f.iter().map(|r| r.slope).collect())
        .build()?;
    out.set_item("curve_cubics", cubics)?;
    out.set_item("curve_tile_starts", list_of(py, &d.curve_tile_starts))?;
    out.set_item("curve_tiled", list_of(py, &d.curve_tiled))?;
    out.set_item("curve_beyond", list_of(py, &d.curve_beyond))?;
    out.set_item("curve_fine_starts", list_of(py, &d.curve_fine_starts))?;
    out.set_item("curve_fine_filed", list_of(py, &d.curve_fine_filed))?;

    let b = &d.blocks;
    let blocks = Table::new(py, b.len())
        .col("bbox", &[4], b.iter().flat_map(|r| r.bbox).collect())
        .col("at", &[2], b.iter().flat_map(|r| r.at).collect())
        .col("lo", &[], b.iter().map(|r| r.lo).collect())
        .col("side", &[], b.iter().map(|r| r.side).collect())
        .col("point", &[], b.iter().map(|r| r.point).collect())
        .col("points", &[], b.iter().map(|r| r.points).collect())
        .col("colour", &[4], b.iter().flat_map(|r| r.colour).collect())
        .col("depth", &[4], b.iter().flat_map(|r| r.depth).collect())
        .col("order", &[], b.iter().map(|r| r.order).collect())
        .build()?;
    out.set_item("blocks", blocks)?;
    bins(py, &out, "block_bins", &d.block_bins)?;

    let o = &d.registry;
    let registry = Table::new(py, o.len())
        .col(
            "own_normal",
            &[3],
            o.iter().flat_map(|r| r.own.normal).collect(),
        )
        .col("own_offset", &[], o.iter().map(|r| r.own.offset).collect())
        .col(
            "own_unrounded_normal",
            &[3],
            o.iter().flat_map(|r| r.own.unrounded_normal).collect(),
        )
        .col(
            "own_unrounded_offset",
            &[],
            o.iter().map(|r| r.own.unrounded_offset).collect(),
        )
        .col(
            "own_unrounded_offset_err",
            &[],
            o.iter().map(|r| r.own.unrounded_offset_err).collect(),
        )
        .col("own_set", &[], o.iter().map(|r| r.own_set).collect())
        .col("flat", &[], o.iter().map(|r| r.flat).collect())
        .col("axis", &[], o.iter().map(|r| r.axis).collect())
        .col("exact", &[], o.iter().map(|r| r.exact).collect())
        .col("points", &[2], o.iter().flat_map(|r| r.points).collect())
        .col("dep", &[], o.iter().map(|r| r.dep).collect())
        .col("widest", &[], o.iter().map(|r| r.widest).collect())
        .col("spread", &[], o.iter().map(|r| r.spread).collect())
        .col(
            "own_tolerance",
            &[],
            o.iter().map(|r| r.own_tolerance).collect(),
        )
        .col(
            "identities",
            &[4],
            o.iter().flat_map(|r| r.identities).collect(),
        )
        .col("attached", &[], o.iter().map(|r| r.attached).collect())
        .build()?;
    out.set_item("registry", registry)?;
    out.set_item("registry_points", rows_of(py, &d.registry_points)?)?;
    let i = &d.identities;
    let identities = Table::new(py, i.len())
        .col("normal", &[3], i.iter().flat_map(|r| r.normal).collect())
        .col("offset", &[], i.iter().map(|r| r.offset).collect())
        .col(
            "unrounded_normal",
            &[3],
            i.iter().flat_map(|r| r.unrounded_normal).collect(),
        )
        .col(
            "unrounded_offset",
            &[],
            i.iter().map(|r| r.unrounded_offset).collect(),
        )
        .col(
            "unrounded_offset_err",
            &[],
            i.iter().map(|r| r.unrounded_offset_err).collect(),
        )
        .build()?;
    out.set_item("identities", identities)?;

    match &d.labels {
        None => out.set_item("labels", py.None())?,
        Some(p) => {
            let labels = PyDict::new(py);
            labels.set_item("groups", list_of(py, &p.groups))?;
            labels.set_item("label_of", list_of(py, &p.label_of))?;
            labels.set_item("overlay", list_of(py, &p.overlay))?;
            labels.set_item("sheet_of", rows_of(py, &p.sheet_of)?)?;
            labels.set_item("behind", rows_of(py, &p.behind)?)?;
            labels.set_item("behind_sheets", list_of(py, &p.behind_sheets))?;
            let q = &p.pairs;
            let pairs = Table::new(py, q.len())
                .col("group", &[], q.iter().map(|r| r.group).collect())
                .col("surface", &[], q.iter().map(|r| r.surface).collect())
                .col("sheet", &[], q.iter().map(|r| r.sheet).collect())
                .col("centre", &[], q.iter().map(|r| r.centre).collect())
                .col("outcome", &[], q.iter().map(|r| r.outcome).collect())
                .col("open", &[], q.iter().map(|r| r.open).collect())
                .build()?;
            labels.set_item("pairs", pairs)?;
            out.set_item("labels", labels)?;
        }
    }

    let v = &d.view;
    let view = PyDict::new(py);
    view.set_item("camera", v.camera)?;
    view.set_item("shading", v.shading)?;
    view.set_item("rotation", rows_of(py, &v.rotation)?)?;
    view.set_item("focal_distance", v.focal_distance)?;
    view.set_item("zoom", v.zoom)?;
    view.set_item("exponential", v.exponential)?;
    view.set_item("frame_center", list_of(py, &v.frame_center))?;
    view.set_item("frame_size", list_of(py, &v.frame_size))?;
    view.set_item("map_paths", list_of(py, &v.map_paths))?;
    view.set_item("map_points", list_of(py, &v.map_points))?;
    view.set_item("pixel_size", list_of(py, &v.pixel_size))?;
    view.set_item("input_grid", v.input_grid)?;
    out.set_item("view", view)?;
    Ok(out)
}

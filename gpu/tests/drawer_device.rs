//! The drawer's device and its refusals: the device it opens reports what the lists need, and a
//! frame it does not draw is refused by name before anything is drawn.

mod drawer_support;

use arachne_core::prepared::{LabelsData, PREPARED_VERSION};
use arachne_gpu::DrawError;
use drawer_support::core_common::streams::every_state;
use drawer_support::{core_frame, drawer};

#[test]
fn the_device_reports_its_adapter_driver_features_limits_and_downlevel_flags() {
    let d = drawer(64, 36);
    let report = d.report();
    let text = report.to_string();
    println!("DRAWER DEVICE REPORT\n{text}");
    assert!(text.contains(&report.adapter.driver_info), "{text}");
    assert!(
        report.downlevel.flags.contains(
            wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE | wgpu::DownlevelFlags::VERTEX_STORAGE
        ),
        "{text}"
    );
    assert!(
        wgpu::Limits::defaults().check_limits(&report.requested),
        "{text}"
    );
}

fn state(name: &str) -> (u32, u32, arachne_core::stream::Stream) {
    every_state()
        .into_iter()
        .find(|(n, ..)| n == name)
        .map(|(_, w, h, s)| (w, h, s))
        .unwrap_or_else(|| panic!("no state {name}"))
}

fn refused(result: Result<arachne_gpu::Drawn, DrawError>) -> String {
    match result {
        Err(DrawError::Unsupported(what)) => what,
        Err(other) => panic!("not a refusal: {other}"),
        Ok(_) => panic!("drawn, where it must be refused"),
    }
}

#[test]
fn a_frame_of_another_version_or_stating_a_need_or_with_a_labels_table_is_refused_by_name() {
    let (w, h, stream) = state("gradient");
    let mut d = drawer(w, h);
    let mut data = core_frame(&stream, w, h).unwrap().data;
    data.version = PREPARED_VERSION + 1;
    let why = refused(d.draw_data(&data));
    assert!(why.contains("version"), "{why}");

    let prepared = stream.prepared(w, h).unwrap().stating("clip");
    let why = refused(d.draw(&prepared));
    assert!(why.contains("`clip`"), "{why}");

    let mut other = drawer(w + 1, h);
    match other.draw(&stream.prepared(w, h).unwrap()) {
        Err(DrawError::SizeMismatch(_)) => {}
        Err(e) => panic!("not a size mismatch: {e}"),
        Ok(_) => panic!("a frame of another size drawn"),
    }

    // A labels table, even one placing no label, is refused: the drawer places none.
    let mut data = core_frame(&stream, w, h).unwrap().data;
    assert!(data.labels.is_none(), "the gradient state draws no label");
    data.labels = Some(LabelsData::default());
    let why = refused(d.draw_data(&data));
    assert!(why.contains("labels"), "{why}");

    let (w, h, stream) = state("label-placed-true");
    let mut d = drawer(w, h);
    let why = refused(d.draw(&stream.prepared(w, h).unwrap()));
    assert!(why.contains("labels"), "{why}");
}

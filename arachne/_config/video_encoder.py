"""Resolved settings for cached video-segment encoding."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

import av

from .output import OutputSpec

__all__ = [
    "X264_THREADS",
    "VideoEncoderSpec",
    "opened_options",
    "opened_threads",
    "resolve_video_encoder",
    "to_av_frame_rate",
    "video_encoder_fingerprint",
    "with_thread_share",
]

_CONFLICTING_OPTION_KEYS = frozenset(
    {
        "codec",
        "codec_name",
        "framerate",
        "height",
        "pix_fmt",
        "pixel_format",
        "rate",
        "video_size",
        "width",
    },
)
_DEFAULT_OPTIONS = {
    "libx264": {"crf": "23"},
    "libvpx-vp9": {"crf": "23"},
    "qtrle": {},
}


@dataclass(frozen=True, slots=True)
class VideoEncoderSpec:
    """Complete byte-affecting settings for one cached video segment, but for
    the thread settings the engine pins for libx264 (:data:`X264_THREADS`).

    With ``gaps``, a run of equal frames is written as one frame that lasts
    the run (a variable frame rate on the frame grid); without, every frame
    of the grid is written.
    """

    container_format: str
    codec: str
    pixel_format: str
    width: int
    height: int
    frame_rate: Fraction
    options: tuple[tuple[str, str], ...]
    gaps: bool = False


def video_encoder_fingerprint(spec: VideoEncoderSpec | None) -> str:
    """Return the stable cache-identity token for resolved encoder settings."""
    if spec is None:
        return "none"
    payload: dict[str, object] = {
        "schema": "manim-video-segment-v1",
        "container_format": spec.container_format,
        "codec": spec.codec,
        "pixel_format": spec.pixel_format,
        "width": spec.width,
        "height": spec.height,
        "frame_rate": {
            "numerator": spec.frame_rate.numerator,
            "denominator": spec.frame_rate.denominator,
        },
        "options": [
            {"name": name, "value": value} for name, value in sorted(spec.options)
        ],
    }
    if spec.gaps:
        # Only when set: a segment written without gaps keeps its identity.
        payload["gaps"] = True
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def to_av_frame_rate(frame_rate: int | float | Fraction) -> Fraction:
    """Return a positive exact rate suitable for a PyAV video stream."""
    if isinstance(frame_rate, bool):
        raise ValueError("frame rate must be a positive finite number")
    if isinstance(frame_rate, Fraction):
        resolved = frame_rate
    elif isinstance(frame_rate, int):
        resolved = Fraction(frame_rate, 1)
    elif isinstance(frame_rate, float) and math.isfinite(frame_rate):
        if abs(frame_rate - round(frame_rate)) < 1e-4:
            resolved = Fraction(round(frame_rate), 1)
        else:
            ntsc_rate = Fraction(round(frame_rate * 1001 / 1000) * 1000, 1001)
            resolved = (
                ntsc_rate
                if abs(frame_rate - float(ntsc_rate)) < 0.02
                else Fraction(str(frame_rate))
            )
    else:
        raise ValueError("frame rate must be a positive finite number")

    if resolved <= 0:
        raise ValueError("frame rate must be positive")
    return resolved


def _default_profile(output: OutputSpec) -> tuple[str, str, str]:
    extension = output.segment_extension
    if extension is None:
        raise ValueError("Video output requires a segment container.")

    container_format = extension.removeprefix(".")
    if extension == ".webm":
        return (
            container_format,
            "libvpx-vp9",
            "yuva420p" if output.transparent else "yuv420p",
        )
    if output.transparent:
        return container_format, "qtrle", "argb"
    return container_format, "libx264", "yuv420p"


def _validate_geometry(width: int, height: int) -> None:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Video dimensions must be positive integers.")


def _validate_profile(
    *,
    container_format: str,
    codec_name: str,
    pixel_format: str,
    transparent: bool,
) -> None:
    try:
        container = av.format.ContainerFormat(container_format)
    except ValueError as error:
        raise ValueError(f"Unknown output container: {container_format}") from error
    if not container.is_output:
        raise ValueError(f"Container does not support output: {container_format}")

    try:
        codec = av.codec.Codec(codec_name, "w")
    except ValueError as error:
        raise ValueError(f"Unknown video encoder: {codec_name}") from error
    if codec.type != "video":
        raise ValueError(f"Encoder is not a video encoder: {codec_name}")

    try:
        video_format = av.VideoFormat(pixel_format)
    except ValueError as error:
        raise ValueError(f"Unknown pixel format: {pixel_format}") from error

    supported_formats = codec.video_formats
    if supported_formats is not None and pixel_format not in {
        supported.name for supported in supported_formats
    }:
        raise ValueError(
            f"Pixel format {pixel_format} is not supported by encoder {codec_name}.",
        )
    if transparent and not any(
        component.is_alpha for component in video_format.components
    ):
        raise ValueError(
            f"Transparent output requires an alpha-bearing pixel format; "
            f"got {pixel_format}.",
        )


def resolve_video_encoder(
    output: OutputSpec,
    *,
    width: int,
    height: int,
    frame_rate: int | float | Fraction,
    codec: str = "auto",
    pixel_format: str = "auto",
    options: Mapping[str, str] | None = None,
    gaps: bool = False,
) -> VideoEncoderSpec | None:
    """Resolve and validate cached-segment encoder settings.

    ``gaps`` asks for a run of equal frames to be written as one frame that
    lasts the run. A GIF's segments are decoded and renumbered frame by
    frame, so they are written without. With gaps the encoder is asked for no
    B-frames (``bf=0``, unless the options set ``bf``): with them, libx264's
    segments with gaps in MP4 can come out with a stream duration short of
    their last frame's end, losing part of a trailing hold. The opened
    encoder refuses B-frames asked for in any spelling (see
    :class:`.VideoSegmentEncoder`); an encoder that may reorder frames
    without saying so when opened is refused here.
    """
    if not output.is_video:
        return None

    _validate_geometry(width, height)
    resolved_rate = to_av_frame_rate(frame_rate)
    container_format, default_codec, default_pixel_format = _default_profile(output)
    resolved_codec = default_codec if codec == "auto" else codec
    resolved_pixel_format = (
        default_pixel_format if pixel_format == "auto" else pixel_format
    )

    supplied_options = {} if options is None else dict(options)
    if any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in supplied_options.items()
    ):
        raise TypeError("Video encoder option keys and values must be strings.")
    conflicting = sorted(_CONFLICTING_OPTION_KEYS.intersection(supplied_options))
    if conflicting:
        raise ValueError(
            "Video encoder options conflict with explicit stream settings: "
            + ", ".join(conflicting),
        )

    resolved_options = (
        dict(_DEFAULT_OPTIONS[default_codec]) if resolved_codec == default_codec else {}
    )
    resolved_options.update(supplied_options)
    gaps = gaps and not output.is_gif
    if gaps:
        resolved_options.setdefault("bf", "0")

    _validate_profile(
        container_format=container_format,
        codec_name=resolved_codec,
        pixel_format=resolved_pixel_format,
        transparent=output.transparent,
    )
    if gaps and not _says_when_it_reorders(resolved_codec):
        raise ValueError(
            f"hold_gaps cannot be written by {resolved_codec}: it may reorder "
            "frames without saying so. Choose another encoder, or turn "
            "hold_gaps off.",
        )
    return VideoEncoderSpec(
        container_format=container_format,
        codec=resolved_codec,
        pixel_format=resolved_pixel_format,
        width=width,
        height=height,
        frame_rate=resolved_rate,
        options=tuple(sorted(resolved_options.items())),
        gaps=gaps,
    )


#: The libx264 options that carry a list of x264's own settings
#: (``name=value``, joined by ``:``). FFmpeg applies them after the generic
#: options, so a setting there overrides ``bf`` or ``threads``.
_X264_LISTS = ("x264-params", "x264opts")


def _x264_items(text: str) -> list[tuple[str, str | None]]:
    """The settings of an x264 option list: ``(name, value)``, ``None`` for a
    setting given without a value.
    """
    items: list[tuple[str, str | None]] = []
    for part in text.split(":"):
        if part:
            name, equals, value = part.partition("=")
            items.append((name, value if equals else None))
    return items


def _x264_name(name: str) -> str:
    """An x264 setting's name as x264 reads it (``_`` and ``-`` alike)."""
    return name.strip().replace("_", "-")


#: Encoders of formats that may reorder frames, each seen either to report
#: it when opened (``has_b_frames``) or never to reorder. Not here: libx265,
#: which reorders with ``has_b_frames`` false, and h264_videotoolbox, which
#: could not be seen writing B-frames.
_REPORTS_REORDERING = frozenset(
    {
        "h263",
        "h263p",
        "hevc_videotoolbox",
        "libopenh264",
        "libx264",
        "libx264rgb",
        "mpeg1video",
        "mpeg2video",
        "mpeg4",
    },
)


#: libx264's threads in every movie: four threads of whole frames
#: (``thread_count``, ``thread_type``), whatever the host. PyAV opens an
#: encoder with a thread per processor, as slices, and libx264 then runs a
#: lookahead thread per slice thread: equal frames came out as other bytes
#: from one run to the next, and the count followed the host. Frame threads
#: at a fixed count write the same bytes on every host, as fast as that did.
#: Threads the options ask for set the count; the lookahead keeps one thread
#: unless the x264 lists name it (:func:`opened_options`). These are the
#: encoder's settings, not the options': they are not in the cache identity.
X264_THREADS = (4, "FRAME")
_PINNED = frozenset({"libx264", "libx264rgb"})
_ONE_LOOKAHEAD = "lookahead-threads=1"


def opened_threads(spec: VideoEncoderSpec) -> tuple[int, str] | None:
    """The thread count and kind the encoder of ``spec`` is opened with, if
    the engine pins them (:data:`X264_THREADS`).
    """
    return X264_THREADS if spec.codec in _PINNED else None


def opened_options(spec: VideoEncoderSpec) -> dict[str, str]:
    """The options the encoder of ``spec`` is opened with: its own, and for
    libx264 one lookahead thread unless the x264 lists name it, joined to
    ``x264-params`` (:data:`X264_THREADS`).
    """
    options = dict(spec.options)
    if spec.codec not in _PINNED or any(
        _x264_name(name) == "lookahead-threads"
        for key in _X264_LISTS
        if key in options
        for name, _ in _x264_items(options[key])
    ):
        return options
    params = options.get("x264-params", "").rstrip(":")
    options["x264-params"] = f"{params}:{_ONE_LOOKAHEAD}" if params else _ONE_LOOKAHEAD
    return options


def _says_when_it_reorders(codec_name: str) -> bool:
    """Whether the encoder's packets come in presentation order unless its
    opened encoder says otherwise.
    """
    codec = av.codec.Codec(codec_name, "w")
    reorders = bool(codec.properties & av.codec.codec.Properties.REORDER.value)
    return not reorders or codec.name in _REPORTS_REORDERING


def with_thread_share(
    spec: VideoEncoderSpec,
    workers: int,
    cores: int | None = None,
) -> VideoEncoderSpec:
    """The settings for one of ``workers`` encoders running at once on
    ``cores`` processors (by default, those this process may run on): its
    encoder's threads capped at its share of them, at least one.

    Threads asked for in the options, generic (``threads``) or x264's own,
    are capped too: a count above the share, or ``0`` or ``auto`` (one per
    processor, or more), becomes the share; a count within it is kept. One
    encoder keeps the settings, and so does libx264 asked for no threads:
    its count is pinned (:data:`X264_THREADS`), so that a movie's bytes do
    not follow the host's processors.
    """
    if workers <= 1:
        return spec
    options = dict(spec.options)
    asked = "threads" in options or any(
        _x264_name(name) == "threads"
        for key in _X264_LISTS
        if key in options
        for name, _ in _x264_items(options[key])
    )
    if not asked and spec.codec in _PINNED:
        return spec
    if cores is None:
        cores = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    share = max(1, cores // workers)

    def capped(value: str | None) -> str:
        try:
            count = int((value or "").strip())
        except ValueError:
            count = 0  # auto
        return str(share) if count <= 0 or count > share else str(count)

    options["threads"] = capped(options.get("threads"))
    for key in _X264_LISTS:
        if key in options:
            options[key] = ":".join(
                f"{name}={capped(value)}"
                if _x264_name(name) == "threads"
                else name
                if value is None
                else f"{name}={value}"
                for name, value in _x264_items(options[key])
            )
    return replace(spec, options=tuple(sorted(options.items())))

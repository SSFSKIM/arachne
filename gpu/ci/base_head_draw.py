"""One pass of ``base_head.sh``: renders ``cpu_bytes_scenes`` at 480 x 270 into ``<roots>``, and
the scenes of the render-worker tests whose scripts read a frame they show (:data:`FRAME_READS`,
from ``<tree>``'s tests), and draws each through a session's ``frame``, with the engine of
``<tree>``; writes what a comparison of two commits reads.

``python base_head_draw.py <tree> <roots> <out.json>``, from ``<tree>``, with the interpreter of
the environment made from it. A second pass into the same ``<roots>`` finds the cache the first
left.

The JSON holds, per scene: the sha256 of every raw frame as it reaches the file writer (``frames``)
or as the session returns it (``session``); each play's partial-movie key (``keys``); each look-up
of the cache and whether it found the segment (``lookups``); per segment encoder, the processors
the process may run on as it is made and as its first frame is encoded, when x264 opens and sizes
its threads (``encoders``, evidence only). And ``files``: every file the renders
published under ``videos/`` and ``images/`` of each scene's media directory, by path, with the
sha256 of its bytes once ``<roots>`` is written as ``<roots>`` in them (the concat manifest names
the segments by their absolute paths).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: Scenes whose scripts read a frame mid-script, through the renderer or from the camera, and show
#: it in later plays: the pixels they read are drawn before their record is complete.
FRAME_READS = (
    "FrameRead",
    "FrameGot",
    "CameraImageGot",
    "FrameReadFirst",
    "SkippedStaticFrameGot",
    "SkippedCentreSnapshot",
)


def digest(pixels) -> str:
    import numpy as np

    array = np.ascontiguousarray(pixels)
    return hashlib.sha256(
        f"{array.shape} {array.dtype} ".encode() + array.tobytes()
    ).hexdigest()


def published(roots: Path) -> dict[str, str]:
    marker = str(roots).encode()
    found: dict[str, str] = {}
    media = roots / "media"
    for scene in sorted(media.iterdir()) if media.exists() else ():
        for part in ("videos", "images"):
            for path in sorted((scene / part).rglob("*")):
                if path.is_file():
                    data = path.read_bytes().replace(marker, b"<roots>")
                    name = path.relative_to(roots).as_posix()
                    found[name] = hashlib.sha256(data).hexdigest()
    return found


def main() -> None:
    tree, roots, out = (Path(argument).resolve() for argument in sys.argv[1:4])
    os.environ["ARACHNE_STORE"] = str(roots / "store")
    sys.path[:0] = [str(tree), str(HERE)]

    import cpu_bytes_scenes as scenes
    import numpy as np

    import arachne
    from arachne import tempconfig
    from arachne.scene.scene_file_writer import SceneFileWriter
    from arachne.scene.video_segment_encoder import VideoSegmentEncoder
    from arachne.session import Session
    from tests.renderer import workers_scenes

    assert Path(arachne.__file__).resolve().is_relative_to(tree), arachne.__file__

    written: list[list] = []
    lookups: list[list] = []
    write_frame, save_image = SceneFileWriter.write_frame, SceneFileWriter.save_image
    is_already_cached = SceneFileWriter.is_already_cached

    def hashed_write_frame(self, pixels, *, repeat=1):
        written.append([digest(pixels), repeat])
        return write_frame(self, pixels, repeat=repeat)

    def hashed_save_image(self, pixels):
        written.append([digest(pixels), 1])
        return save_image(self, pixels)

    def noted_is_already_cached(self, key):
        found = is_already_cached(self, key)
        lookups.append([key, found])
        return found

    encoders: list[list] = []
    made_encoder, encoded = (
        VideoSegmentEncoder.__init__,
        VideoSegmentEncoder.write_frame,
    )

    def processors(at: str) -> list:
        affinity = (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        )
        thread = threading.current_thread().name.rstrip("0123456789")
        return [at, thread, os.cpu_count(), affinity, threading.active_count()]

    def noted_encoder(self, *args, **kwargs):
        made_encoder(self, *args, **kwargs)
        encoders.append(processors("made"))

    def noted_encode(self, pixels, *, repeat=1):
        if not getattr(self, "_noted", False):
            self._noted = True
            encoders.append(processors("first frame"))
        return encoded(self, pixels, repeat=repeat)

    VideoSegmentEncoder.__init__ = noted_encoder
    VideoSegmentEncoder.write_frame = noted_encode
    SceneFileWriter.write_frame = hashed_write_frame
    SceneFileWriter.save_image = hashed_save_image
    SceneFileWriter.is_already_cached = noted_is_already_cached

    listed = [(scenes, scene) for scene in scenes.SCENES] + [
        (workers_scenes, getattr(workers_scenes, name)) for name in FRAME_READS
    ]
    result: dict[str, dict] = {
        "frames": {},
        "session": {},
        "keys": {},
        "lookups": {},
        "encoders": {},
    }
    for module, scene in listed:
        name = scene.__name__
        config = {
            "pixel_width": 480,
            "pixel_height": 270,
            "frame_rate": 15,
            "media_dir": str(roots / "media" / name),
        }
        with tempconfig(config):
            made = scene()
            made.render()
        result["frames"][name] = written[:]
        result["keys"][name] = list(made.renderer.animations_hashes)
        result["lookups"][name] = lookups[:]
        result["encoders"][name] = encoders[:]
        written.clear()
        lookups.clear()
        encoders.clear()

        session = Session.open(Path(module.__file__), name, config=config)
        try:
            result["session"][name] = [
                digest(np.asarray(session.frame(t))) for t in scenes.INSTANTS
            ]
        finally:
            session.close()

    result["files"] = published(roots)
    # A warm pass may take every play from the cache and write no frame.
    empty = [
        name
        for name, frames in result["frames"].items()
        if not frames and not any(found for _, found in result["lookups"][name])
    ]
    if empty:
        sys.exit(f"FAIL: nothing rendered or found in the cache for {', '.join(empty)}")
    out.write_text(json.dumps(result, indent=1))
    hits = sum(
        found for found_list in result["lookups"].values() for _, found in found_list
    )
    print(
        f"{sum(len(f) for f in result['frames'].values())} frame writes,"
        f" {hits} plays from the cache, {len(result['files'])} files published"
    )


if __name__ == "__main__":
    main()

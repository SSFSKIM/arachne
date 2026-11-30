"""Evidence beside ``base_head_compare.py``'s verdict, which it never changes. It prints:

- every movie and partial movie the two arms' roots hold under one name with other bytes, and
  where they differ: the encoder settings each names, the container's boxes, the stream's
  parameters, the packets and the decoded pictures;
- each arm's x264 settings strings, each once, with how many movies name it;
- the processors each arm's process could run on as each segment encoder was made and as it
  encoded its first frame (when x264 opens and sizes its threads), from ``base_head_draw.py``;
- the controls: each arm rendered cold again into fresh roots (``<arm>-control-<n>``), every
  published file compared with that arm's first cold pass, so that an arm that differs from
  itself shows.

``python base_head_media.py <work>``, with an interpreter that has PyAV.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import av

#: The boxes that hold other boxes; ``meta`` holds them after its version and flags.
CONTAINERS = {
    "moov",
    "trak",
    "mdia",
    "minf",
    "stbl",
    "edts",
    "dinf",
    "udta",
    "mvex",
    "moof",
}


def short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def boxes(data: bytes, start: int = 0, end: int | None = None, path: str = "") -> list:
    """Every leaf box of ``data`` as ``(path, offset, size, digest)``, in order."""
    end = len(data) if end is None else end
    found = []
    at = start
    while at + 8 <= end:
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", data[at + 8 : at + 16])
            header = 16
        elif size == 0:
            size = end - at
        name = f"{path}/{kind.decode('latin-1')}"
        if kind.decode("latin-1") in CONTAINERS:
            found.extend(boxes(data, at + header, at + size, name))
        elif kind == b"meta":
            found.extend(boxes(data, at + header + 4, at + size, name))
        else:
            found.append((name, at, size, short(data[at : at + size])))
        at += max(size, header)
    return found


def stream_of(path: Path) -> tuple[dict, list, list]:
    """The stream's parameters, its packets and its decoded pictures' digests."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        context = stream.codec_context
        extradata = context.extradata or b""
        params = {
            "codec": context.name,
            "profile": context.profile,
            "pix_fmt": context.pix_fmt,
            "size": (context.width, context.height),
            "time_base": str(stream.time_base),
            "average_rate": str(stream.average_rate),
            "frames": stream.frames,
            "duration": stream.duration,
            "extradata": short(extradata),
            "container metadata": dict(container.metadata),
            "stream metadata": dict(stream.metadata),
        }
        packets = [
            (p.pts, p.dts, p.duration, p.size, p.is_keyframe, short(bytes(p)))
            for p in container.demux(stream)
            if p.size
        ]
    with av.open(str(path)) as container:
        pictures = [
            short(frame.to_ndarray(format="rgb24").tobytes())
            for frame in container.decode(video=0)
        ]
    return params, packets, pictures


def encoder_says(data: bytes) -> str | None:
    """The settings an x264 stream writes into its first picture, if it wrote them."""
    at = data.find(b"x264 - core")
    if at < 0:
        return None
    end = data.find(b"\x00", at)
    return data[at : end if end > 0 else at + 2000].decode("latin-1")


def explain(base: Path, head: Path) -> None:
    a, b = base.read_bytes(), head.read_bytes()
    print(f"  bytes: base {len(a)}, head {len(b)}")
    said_a, said_b = encoder_says(a), encoder_says(b)
    if said_a != said_b:
        words_a, words_b = (said_a or "").split(), (said_b or "").split()
        print(
            f"  encoder settings, base only: {[w for w in words_a if w not in words_b]}"
        )
        print(
            f"  encoder settings, head only: {[w for w in words_b if w not in words_a]}"
        )
    boxes_a, boxes_b = boxes(a), boxes(b)
    if [x[0] for x in boxes_a] != [x[0] for x in boxes_b]:
        print(f"  box layout differs: base {[x[0] for x in boxes_a]}")
        print(f"                      head {[x[0] for x in boxes_b]}")
    for x, y in zip(boxes_a, boxes_b, strict=False):
        if x[0] == y[0] and (x[2], x[3]) != (y[2], y[3]):
            print(f"  box {x[0]}: base size {x[2]} {x[3]}, head size {y[2]} {y[3]}")
    params_a, packets_a, pictures_a = stream_of(base)
    params_b, packets_b, pictures_b = stream_of(head)
    for key in params_a:
        if params_a[key] != params_b[key]:
            print(f"  stream {key}: base {params_a[key]!r}, head {params_b[key]!r}")
    print(f"  packets: base {len(packets_a)}, head {len(packets_b)}")
    shown = 0
    for index, (x, y) in enumerate(zip(packets_a, packets_b, strict=False)):
        if x != y and shown < 8:
            shown += 1
            print(f"  packet {index}: base {x}")
            print(f"  {' ' * len(str(index))}         head {y}")
    same = sum(x == y for x, y in zip(pictures_a, pictures_b, strict=False))
    print(
        f"  decoded pictures: base {len(pictures_a)}, head {len(pictures_b)},"
        f" {same} equal in order"
    )


def unequal(work: Path) -> None:
    base_roots, head_roots = work / "base-roots", work / "head-roots"
    for head in sorted((head_roots / "media").rglob("*.mp4")):
        name = head.relative_to(head_roots)
        base = base_roots / name
        if not base.is_file() or base.read_bytes() == head.read_bytes():
            continue
        print(f"--- {name.as_posix()}")
        try:
            explain(base, head)
        except Exception as error:  # noqa: BLE001 (a diagnosis reports what it could not read)
            print(f"  not read: {type(error).__name__}: {error}")


def settings(work: Path, arm: str) -> None:
    said: Counter[str] = Counter()
    for movie in sorted((work / f"{arm}-roots" / "media").rglob("*.mp4")):
        said[encoder_says(movie.read_bytes()) or "(none)"] += 1
    for text, count in said.most_common():
        print(f"  {arm}, {count} movies: {text}")


def processors(work: Path, arm: str) -> None:
    found = json.loads((work / f"{arm}-cold.json").read_text()).get("encoders", {})
    seen: Counter[str] = Counter()
    for entries in found.values():
        for at, thread, cpus, affinity, threads in entries:
            seen[
                f"{at} on {thread}: cpu_count {cpus}, affinity {affinity},"
                f" {threads} threads alive"
            ] += 1
    for line, count in sorted(seen.items()):
        print(f"  {arm}: {count} x {line}")


def controls(work: Path, arm: str) -> None:
    first = json.loads((work / f"{arm}-cold.json").read_text())["files"]
    runs = sorted(work.glob(f"{arm}-control-*.json"))
    if not runs:
        print(f"  {arm}: no control ran")
        return
    for run in runs:
        files = json.loads(run.read_text())["files"]
        names = sorted(set(first) | set(files))
        differing = [n for n in names if first.get(n) != files.get(n)]
        print(
            f"  {arm} {run.stem.rsplit('-', 1)[1]} against its first cold pass:"
            f" {len(names) - len(differing)} of {len(names)} files equal"
        )
        roots = run.with_suffix("")
        for name in differing:
            print(f"    differs: {name}")
            mine, theirs = work / f"{arm}-roots" / name, roots / name
            if name.endswith(".mp4") and mine.is_file() and theirs.is_file():
                a, b = (
                    encoder_says(mine.read_bytes()),
                    encoder_says(theirs.read_bytes()),
                )
                if a != b:
                    words_a, words_b = (a or "").split(), (b or "").split()
                    print(
                        f"      first only: {[w for w in words_a if w not in words_b]}"
                    )
                    print(
                        f"      control only: {[w for w in words_b if w not in words_a]}"
                    )


def main() -> None:
    work = Path(sys.argv[1])
    print("=== movies whose bytes differ between the commits")
    unequal(work)
    print("=== x264 settings each arm's movies name")
    for arm in ("base", "head"):
        settings(work, arm)
    print("=== processors as each segment encoder was made and first encoded")
    for arm in ("base", "head"):
        processors(work, arm)
    print("=== controls: each arm rendered cold again, against its first cold pass")
    for arm in ("base", "head"):
        controls(work, arm)


if __name__ == "__main__":
    main()

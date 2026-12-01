"""A cache's files: one array per channel in NumPy's ``.npy`` form, read
through once to be digested and checked, and mapped to be read.

**The admitted form.** A channel's file is a ``.npy`` file of format version
1.0 or 2.0 holding one array in C order of little-endian 32- or 64-bit
floats (:data:`ADMITTED`), of shape steps by grid (``(steps, nx, ny)`` or
``(steps, nx, ny, nz)``) for a scalar, with a last axis of components for a
vector: two in the plane, three in space. NumPy writes it with
``numpy.save(file, array.astype("<f4"))``. Nothing else is read: a
simulation in another format is converted when the cache is prepared.

**No read holds a whole file.** A cache may be larger than memory, so a file
is digested in one pass of :data:`CHUNK`-byte reads (:func:`measure`), and
read by mapping it (:func:`mapped`): a read touches only the samples it
asks for.

**Where the digest is checked.** Every file is digested, against the digest
its channel lists, before any of its values is read, and once in each
process that maps it (a process forked from one that did reads the mapping
it inherits, checked there, under the same guard):

- loading the cache reads each file through once, in bounded chunks, for
  the asset's digest (which strict loading compares with the admission
  record's) and for the file's own SHA-256, and notes the file's identity,
  size and times as they were read (:func:`streamed_digest`);
- :func:`mapped` maps a file read-only, from a descriptor it opened, only
  when the file's identity, size and times are still those its digest was
  taken at, else digesting it again through that very descriptor; and it
  compares them again before every read it serves, so a file changed after
  it was mapped is digested again before anything of it is read. A file
  whose bytes no longer have their digest is refused, as ``cache.changed``,
  and one reached through a link, as when the asset loaded, is
  ``asset.remote``.

The guard reads a file's identity, size and times, not its bytes: a writer
that keeps the file mapped writable and changes it in place may leave all of
them as they were, and is not found (a stated limit; a scene's caches are
left alone while it reads them). A whole step handed over
(:meth:`~arachne.fields.CacheSource.grid_values`) is a copy, so nothing
handed out reads the file later.

A file is digested in full rather than step by step because the asset's
digest, which strict loading checks, already reads every byte of it: a
digest a step in the manifest would add a check without removing one.
"""

from __future__ import annotations

__all__ = [
    "ADMITTED",
    "CHUNK",
    "Header",
    "Measure",
    "expected_shape",
    "mapped",
    "measure",
    "streamed_digest",
]

import hashlib
import io
import json
import math
import mmap
import os
import stat
import threading
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np
from numpy.lib import format as npy

from .manifest import CacheChannelSpec, CacheSpec, normalised, refuse, thawed

#: The array types a channel's file may hold: little-endian floats of 32 or
#: 64 bits, read as they are stored.
ADMITTED = ("<f4", "<f8")
#: The ``.npy`` format versions read: 1.0, and 2.0 for a header too long
#: for 1.0's.
_VERSIONS = ((1, 0), (2, 0))
#: How many bytes a streamed pass reads at once.
CHUNK = 1 << 20
#: The longest ``.npy`` header read, in bytes: NumPy's own limit, applied
#: before a byte of a longer one is read.
HEADER_MAX = 10_000
#: How many mapped files a process keeps (each costs address space, not
#: memory); the oldest goes first.
_KEPT = 64
#: Opens a file's bytes as they are, without waiting for a writer, and not
#: through a link where the system says so.
_OPEN = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)


@dataclass(frozen=True)
class Header:
    """A ``.npy`` file's header: its array's ``shape`` and type (``dtype``,
    as NumPy spells it), whether it is in Fortran order, and the ``offset``
    of its first value.
    """

    shape: tuple[int, ...]
    dtype: str
    fortran: bool
    offset: int


@dataclass(frozen=True)
class Measure:
    """A file of a cache as one pass read it: its ``size`` in bytes and the
    ``digest`` of those bytes; its ``header``, or ``None`` and why not in
    ``form``, which also says why an array in the admitted form is not read
    whole (its values cut short); and, when asked for, whether every value
    is ``finite`` (``None`` when not measured).
    """

    file: str
    size: int
    digest: str
    header: Header | None
    form: str | None
    finite: bool | None


def expected_shape(spec: CacheSpec, channel: CacheChannelSpec) -> tuple[int, ...]:
    """The shape of the array of ``channel``'s file: steps by grid, by two
    components (in the plane) or three (in space) for a vector.
    """
    shape = (spec.steps, *spec.shape)
    if channel.rank == "vector":
        shape += (len(spec.shape),)
    return shape


def _signature(found: os.stat_result) -> tuple[int, ...]:
    """What identifies a file's bytes as they stand without reading them: its
    device and inode, its size, and its modification and change times.
    """
    return (
        found.st_dev,
        found.st_ino,
        found.st_size,
        found.st_mtime_ns,
        found.st_ctime_ns,
    )


def _opened(directory: str, file: str, label: str) -> int:
    """A descriptor of the regular file ``file`` in ``directory`` (of the
    asset ``label``), opened without waiting: one reached through a link is
    ``asset.remote``, as at loading, anything else not a regular file
    ``asset.unreadable``.
    """
    path = os.path.join(directory, file)
    inside = os.path.join(os.path.realpath(directory), file)
    if os.path.lexists(path) and os.path.realpath(path) != inside:
        refuse(
            "asset.remote",
            f"the asset {label} names the file {file}, which is now reached"
            " through a link; an asset's files are plain files inside its"
            " directory",
            asset=label,
            file=file,
        )
    try:
        handle = os.open(path, _OPEN)
    except FileNotFoundError:
        refuse(
            "asset.file_missing",
            f"the asset {label} names the file {file}, which is not in its directory",
            asset=label,
            file=file,
        )
    except OSError as error:
        _unreadable(label, file, f"it cannot be read ({error.strerror or error})")
    if not stat.S_ISREG(os.fstat(handle).st_mode):
        os.close(handle)
        _unreadable(label, file, "it cannot be read: it is not a regular file")
    return handle


def _unreadable(label: str, file: str, reason: str) -> NoReturn:
    refuse(
        "asset.unreadable",
        f"the file {file} of the asset {label} cannot be read: {reason}",
        asset=label,
        file=file,
        reason=reason,
    )


def _exactly(handle: int, count: int) -> bytes:
    """Up to ``count`` bytes of the file open as ``handle``, from where it
    stands: fewer only at its end.
    """
    found = b""
    while len(found) < count:
        more = os.read(handle, count - len(found))
        if not more:
            break
        found += more
    return found


def _header(handle: int) -> tuple[Header | None, str | None]:
    """The header of the ``.npy`` file open as ``handle``, read from its
    start, or ``None`` and why it is not one in the admitted form. A header
    longer than :data:`HEADER_MAX` is refused from its stated length, before
    it is read.
    """
    os.lseek(handle, 0, os.SEEK_SET)
    start = _exactly(handle, 8)
    if len(start) < 8 or start[:6] != npy.MAGIC_PREFIX:
        return None, "it is not a .npy file (its first bytes are not NumPy's)"
    version = (start[6], start[7])
    if version not in _VERSIONS:
        return None, (
            f"it is a .npy file of format {version[0]}.{version[1]}, and 1.0 and"
            " 2.0 are read"
        )
    width = 2 if version == (1, 0) else 4
    stated = _exactly(handle, width)
    length = int.from_bytes(stated, "little")
    if len(stated) < width or length > HEADER_MAX:
        return None, (
            f"its .npy header states {length} bytes, and a header holds at most"
            f" {HEADER_MAX}"
            if len(stated) == width
            else "its .npy header is cut short"
        )
    text = _exactly(handle, length)
    if len(text) < length:
        return None, "its .npy header is cut short"
    read = npy.read_array_header_1_0 if version == (1, 0) else npy.read_array_header_2_0
    try:
        shape, fortran, dtype = read(io.BytesIO(stated + text))
    except (ValueError, SyntaxError) as error:
        return None, f"its .npy header cannot be read ({error})"
    offset = 8 + width + length
    spelled = dtype.str
    if spelled not in ADMITTED:
        return None, (
            f"it holds values of type {spelled}, and a cache holds little-endian"
            " floats of 32 or 64 bits (<f4 or <f8)"
        )
    if fortran:
        return None, "its array is in Fortran order, and a cache's is in C order"
    return Header(tuple(int(n) for n in shape), spelled, False, offset), None


def measure(
    directory: str | os.PathLike[str],
    file: str,
    label: str,
    *,
    into: Any = None,
    finite: bool = False,
) -> Measure:
    """The file ``file`` (as :func:`~.manifest.normalised` gives it) of the
    cache in ``directory`` (asked for as ``label``), read through once in
    :data:`CHUNK`-byte reads: its size, its SHA-256 and its header, and,
    with ``finite``, whether every value it holds is finite. ``into``, a
    hash being made of the asset, is given the file as the asset's digest
    takes it (its path, a zero byte, its length in 8 bytes big-endian and its
    bytes). The file's identity is noted as digested (:func:`mapped`).
    """
    directory = os.path.abspath(os.fspath(directory))
    path = os.path.join(directory, file)
    handle = _opened(directory, file, label)
    try:
        before = os.fstat(handle)
        header, form = _header(handle)
        size = before.st_size
        if into is not None:
            into.update(file.encode("utf-8") + b"\0" + size.to_bytes(8, "big"))
        own = hashlib.sha256()
        values = _Finite(header) if finite and header is not None else None
        read = 0
        for chunk in _chunks(handle):
            own.update(chunk)
            if into is not None:
                into.update(chunk)
            if values is not None:
                values.see(read, chunk)
            read += len(chunk)
        after = os.fstat(handle)
    except OSError as error:
        _unreadable(label, file, f"it cannot be read ({error.strerror or error})")
    finally:
        os.close(handle)
    if read != size or _signature(after) != _signature(before):
        _unreadable(label, file, "it changed while it was read")
    if header is not None:
        held = size - header.offset
        needed = math.prod(header.shape) * np.dtype(header.dtype).itemsize
        if held != needed:
            form = (
                f"it holds {held} bytes of values, and its header's array of shape"
                f" {header.shape} takes {needed}"
            )
    digest = f"sha256:{own.hexdigest()}"
    _note(path, _signature(before), digest)
    return Measure(
        file=file,
        size=size,
        digest=digest,
        header=header,
        form=form,
        finite=None if values is None or form is not None else values.finite,
    )


def _chunks(handle: int) -> Iterator[memoryview]:
    """The bytes of the file open as ``handle`` from its start, in reads of
    :data:`CHUNK` bytes into one buffer, each a view of it valid until the
    next is read.
    """
    os.lseek(handle, 0, os.SEEK_SET)
    buffer = bytearray(CHUNK)
    view = memoryview(buffer)
    with os.fdopen(handle, "rb", buffering=0, closefd=False) as raw:
        while count := raw.readinto(buffer):
            yield view[:count]


class _Finite:
    """Whether the values of a ``.npy`` file read in chunks are all finite."""

    def __init__(self, header: Header) -> None:
        self.offset = header.offset
        self.dtype = np.dtype(header.dtype)
        self.finite = True
        self._held = b""

    def see(self, at: int, chunk: memoryview) -> None:
        """Take the chunk that starts at the byte ``at`` of the file."""
        size = self.dtype.itemsize
        data = chunk[max(0, self.offset - at) :]
        if self._held:
            head = self._held + bytes(data[: size - len(self._held)])
            data = data[size - len(self._held) :]
            self._held = head
            if len(head) < size:
                return
            self._check(head)
            self._held = b""
        whole = len(data) - len(data) % size
        if whole:
            self._check(data[:whole])
        self._held = bytes(data[whole:])

    def _check(self, data: Any) -> None:
        if self.finite:
            self.finite = bool(np.isfinite(np.frombuffer(data, self.dtype)).all())


def streamed_digest(
    document: Mapping[str, Any],
    directory: str | os.PathLike[str],
    files: Iterable[str],
    label: str,
    *,
    finite: bool = False,
) -> tuple[str, dict[str, Measure]]:
    """The digest of the cache whose manifest is ``document`` and whose
    files, in ``directory``, are ``files`` (as named), each read through
    once (:func:`measure`): the value :func:`~.manifest.digest` gives of the
    same bytes, never holding a file whole; and each file's measure, by its
    normalised path.
    """
    sha = hashlib.sha256()
    measures: dict[str, Measure] = {}
    for file in sorted({normalised(f) for f in files}):
        measures[file] = measure(directory, file, label, into=sha, finite=finite)
    attested = {key: thawed(v) for key, v in document.items() if key != "checks"}
    sha.update(
        json.dumps(
            attested,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    )
    return f"sha256:{sha.hexdigest()}", measures


@dataclass(frozen=True)
class _Mapped:
    """A file mapped: the identity it was digested at, and its array."""

    signature: tuple[int, ...]
    array: np.ndarray


_LOCK = threading.Lock()
#: The files this process digested, by path: their identity then and digest.
_DIGESTED: dict[str, tuple[tuple[int, ...], str]] = {}
#: The files this process mapped, by path and digest.
_MAPS: dict[tuple[str, str], _Mapped] = {}


def _note(path: str, signature: tuple[int, ...], digest: str) -> None:
    with _LOCK:
        _DIGESTED.pop(path, None)
        _DIGESTED[path] = (signature, digest)
        while len(_DIGESTED) > 16 * _KEPT:
            del _DIGESTED[next(iter(_DIGESTED))]


def mapped(
    directory: str,
    file: str,
    digest: str,
    shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    """The array of the cache file ``file`` (as :func:`~.manifest.normalised`
    gives it) in ``directory``, whose digest is ``digest`` and whose array
    is of ``shape``, mapped read-only: no value is read until it is indexed.
    A file changed since it was digested is digested again first, through
    the descriptor it is mapped from; one whose bytes do not have
    ``digest`` is ``cache.changed``, and one that is not the array declared
    ``asset.unreadable``.
    """
    path = os.path.abspath(os.path.join(directory, file))
    try:
        now = _signature(os.stat(path))
    except OSError:
        now = None
    with _LOCK:
        held = _MAPS.get((path, digest))
    if held is not None and held.signature == now:
        return held.array
    handle = _opened(os.path.abspath(directory), file, label)
    try:
        return _map(handle, path, file, digest, shape, label)
    except OSError as error:
        _unreadable(label, file, f"it cannot be read ({error.strerror or error})")
    finally:
        os.close(handle)


def _map(
    handle: int,
    path: str,
    file: str,
    digest: str,
    shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    """:func:`mapped`'s work on the file open as ``handle``: digested again
    unless this process digested it as it stands, then mapped.
    """
    found = os.fstat(handle)
    signature = _signature(found)
    with _LOCK:
        digested = _DIGESTED.get(path)
    if digested != (signature, digest):
        own = hashlib.sha256()
        for chunk in _chunks(handle):
            own.update(chunk)
        actual = f"sha256:{own.hexdigest()}"
        if _signature(os.fstat(handle)) != signature or actual != digest:
            refuse(
                "cache.changed",
                f"the file {file} of the cache {label} has the digest {actual},"
                f" and its manifest lists {digest}: it changed after the cache"
                " was loaded, and nothing is read from it",
                asset=label,
                file=file,
                expected=digest,
                found=actual,
            )
        _note(path, signature, digest)
    header, form = _header(handle)
    if header is None:
        _unreadable(label, file, form or "it is not a .npy file")
    if header.shape != tuple(shape):
        _unreadable(
            label,
            file,
            f"its array is of shape {header.shape}, and the cache declares"
            f" {tuple(shape)}",
        )
    needed = header.offset + math.prod(shape) * np.dtype(header.dtype).itemsize
    if found.st_size != needed:
        _unreadable(
            label,
            file,
            f"it holds {found.st_size} bytes, and its array takes {needed}",
        )
    # The mapping keeps a descriptor of its own: closing ours leaves it.
    view = mmap.mmap(handle, 0, access=mmap.ACCESS_READ)
    array = np.ndarray(
        tuple(shape), dtype=np.dtype(header.dtype), buffer=view, offset=header.offset
    )
    with _LOCK:
        _MAPS.pop((path, digest), None)
        _MAPS[(path, digest)] = _Mapped(signature, array)
        while len(_MAPS) > _KEPT:
            del _MAPS[next(iter(_MAPS))]
    return array

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Read a robot file someone else uploaded: bounded, and confined to the upload.

This module owns the guard behind :func:`~jaxterity.robot.from_urdf_bytes` and
:func:`~jaxterity.robot.from_mjcf_bytes`. Those take a file's bytes, and the
other files of its upload as ``members`` (``{"assets/arm.stl": b"...", ...}``,
keyed by their path inside the upload), and read nothing else: no file on the
reading machine's disk, no URL. The path forms (``from_urdf(path)``,
``from_mjcf(path)``) are unchanged and remain for files you trust.

What the guard refuses, each as an :class:`UploadError` naming its ``reason``
and its ``place`` (``file:line <element attribute="value">``):

- a reference that leaves the upload — an absolute path, a URL, or ``..`` past
  the upload's root — in an MJCF ``<include>``, a ``meshdir`` / ``texturedir`` /
  ``assetdir``, an asset's ``file``, or a URDF mesh / texture ``filename``
  (``"outside-upload"``);
- an include, or a texture / height field / skin file, that is not one of the
  upload's members (``"not-in-upload"``);
- a DTD that declares an entity, so no entity is ever expanded
  (``"entity-declaration"``), and anything that names an external DTD or entity
  (``"external-entity"``);
- a document, member or whole upload past its size bound, too many members, too
  many elements, or nesting too deep (``"too-large"``, ``"too-many-members"``,
  ``"too-many-elements"``, ``"too-deep"``; bounds in :class:`UploadLimits`).

An MJCF mesh whose file is not a member is kept as an opaque handle: its asset
and the geoms that draw it are left out, with an
:class:`~jaxterity.robot.MjcfWarning`, unless a body's mass would come from that
geom (``"mesh-needed-for-inertia"``). XML is pre-scanned with the standard
library's expat before any tree is built, so the check needs no dependency.
"""

from __future__ import annotations

import dataclasses
import io
import posixpath
import re
import stat
import zipfile
from typing import Mapping
from xml.etree import ElementTree as ET
from xml.parsers import expat

from ..errors import SchemaError

#: Every ``reason`` an :class:`UploadError` can carry.
REASONS = (
    "outside-upload",
    "not-in-upload",
    "repeated-include",
    "entity-declaration",
    "external-entity",
    "not-well-formed",
    "not-a-model",
    "unsupported-element",
    "mesh-needed-for-inertia",
    "bad-member-name",
    "not-an-archive",
    "too-large",
    "too-many-members",
    "too-many-elements",
    "too-deep",
    "mujoco-refused",
)

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")


@dataclasses.dataclass(frozen=True)
class UploadLimits:
    """The bounds an upload is read within.

    Args
    ----
    max_document_bytes : int
        Bytes of one XML document (the main file or an included one).
    max_member_bytes : int
        Bytes of one member of the upload (a mesh, say).
    max_total_bytes : int
        Bytes of the whole upload: the main file and every member.
    max_members : int
        Members in the upload.
    max_elements : int
        XML elements across every document read, includes counted.
    max_depth : int
        Element nesting, after includes are put in place.
    """

    max_document_bytes: int = 8 * 2**20
    max_member_bytes: int = 64 * 2**20
    max_total_bytes: int = 256 * 2**20
    max_members: int = 1024
    max_elements: int = 200_000
    max_depth: int = 200


class UploadError(SchemaError):
    """An uploaded robot file was refused.

    Attributes
    ----------
    reason : str
        One of :data:`REASONS`, e.g. ``"outside-upload"``.
    place : str
        Where: ``"file:line <element attribute=\\"value\\">"``, or the file (or
        member) the bound was passed in.
    """

    def __init__(self, reason: str, place: str, detail: str) -> None:
        self.reason = reason
        self.place = place
        super().__init__(
            f"Refused the uploaded robot file ({reason}) at {place}: {detail}"
        )


def _place(where: str, el: ET.Element | None = None, attr: str | None = None) -> str:
    if el is None:
        return where
    shown = f' {attr}="{el.get(attr)}"' if attr is not None else ""
    return f"{where} <{el.tag}{shown}>"


def _member_name(name: object, place: str) -> str:
    """The normalised path of a member inside the upload, or refuse it."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise UploadError(
            "bad-member-name",
            place,
            f"{name!r} is not a file name. Fix: name "
            "each member by its relative path inside the upload.",
        )
    clean = posixpath.normpath(name.replace("\\", "/"))
    if (
        clean.startswith("/")
        or _SCHEME.match(clean)
        or clean == ".."
        or (clean.startswith("../"))
        or clean == "."
    ):
        raise UploadError(
            "bad-member-name",
            place,
            f"{name!r} is not a relative path inside "
            "the upload. Fix: name each member by its path from the upload's root.",
        )
    return clean


class _Upload:
    """One upload: the main file's name, the members, and the running budget."""

    def __init__(
        self,
        data: bytes,
        members: Mapping[str, bytes] | None,
        filename: str,
        limits: UploadLimits | None,
    ) -> None:
        self.limits = limits or UploadLimits()
        self.main = _member_name(filename, "filename")
        if not isinstance(data, (bytes, bytearray)):
            raise UploadError(
                "not-well-formed",
                self.main,
                f"expected the file's bytes, got "
                f"{type(data).__name__}. Fix: pass the upload's bytes.",
            )
        self.data = bytes(data)
        self.members: dict[str, bytes] = {}
        self.elements = 0
        members = dict(members or {})
        if len(members) > self.limits.max_members:
            raise UploadError(
                "too-many-members",
                self.main,
                f"{len(members)} members, more than {self.limits.max_members}.",
            )
        total = len(self.data)
        for raw, blob in members.items():
            name = _member_name(raw, f"member {raw!r}")
            if name in self.members:
                raise UploadError(
                    "bad-member-name", name, "two members have the same path."
                )
            if not isinstance(blob, (bytes, bytearray)):
                raise UploadError(
                    "bad-member-name",
                    name,
                    f"member is {type(blob).__name__}, not bytes.",
                )
            if len(blob) > self.limits.max_member_bytes:
                raise UploadError(
                    "too-large",
                    name,
                    f"{len(blob)} bytes, more than "
                    f"{self.limits.max_member_bytes} for one member.",
                )
            total += len(blob)
            self.members[name] = bytes(blob)
        if total > self.limits.max_total_bytes:
            raise UploadError(
                "too-large",
                self.main,
                f"the upload is {total} bytes, more than "
                f"{self.limits.max_total_bytes}.",
            )

    def resolve(self, base_dir: str, ref: str, place: str) -> str:
        """The member path ``ref`` names from ``base_dir``, or refuse it."""
        text = ref.replace("\\", "/")
        if not text or "\x00" in text or text.startswith("/") or _SCHEME.match(text):
            raise UploadError(
                "outside-upload",
                place,
                f"{ref!r} is an absolute path or a URL; "
                "an upload may only name its own files, by relative path.",
            )
        key = posixpath.normpath(posixpath.join(base_dir, text))
        if key == ".." or key.startswith("../") or key.startswith("/"):
            raise UploadError(
                "outside-upload",
                place,
                f"{ref!r} leaves the upload. Fix: keep "
                "every referenced file inside the upload and name it relatively.",
            )
        return key

    def parse(self, data: bytes, name: str) -> tuple[ET.Element, dict[int, str]]:
        """Parse one document within the bounds; its root and each element's place."""
        limits = self.limits
        if len(data) > limits.max_document_bytes:
            raise UploadError(
                "too-large",
                name,
                f"{len(data)} bytes, more than "
                f"{limits.max_document_bytes} for one XML document.",
            )
        parser = expat.ParserCreate()
        parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
        lines: list[int] = []
        depth = 0

        def here() -> str:
            return f"{name}:{parser.CurrentLineNumber}"

        def doctype(_name, system_id, public_id, _has_internal_subset) -> None:
            if system_id or public_id:
                raise UploadError(
                    "external-entity",
                    here(),
                    f"the DOCTYPE names an external DTD ({system_id or public_id!r}); "
                    "nothing outside the upload is read.",
                )

        def entity(entity_name, _param, value, _base, system_id, public_id, *_) -> None:
            if system_id or public_id:
                raise UploadError(
                    "external-entity",
                    here(),
                    f"entity {entity_name!r} names an "
                    f"external resource ({system_id or public_id!r}).",
                )
            raise UploadError(
                "entity-declaration",
                here(),
                f"the DTD declares entity "
                f"{entity_name!r}; entities are not expanded in an upload.",
            )

        def external_ref(_context, _base, system_id, public_id) -> int:
            raise UploadError(
                "external-entity",
                here(),
                f"a reference to the external entity {system_id or public_id!r}.",
            )

        def start(_tag, _attrs) -> None:
            nonlocal depth
            depth += 1
            self.elements += 1
            if depth > limits.max_depth:
                raise UploadError(
                    "too-deep",
                    here(),
                    f"elements nest more than {limits.max_depth} deep.",
                )
            if self.elements > limits.max_elements:
                raise UploadError(
                    "too-many-elements",
                    here(),
                    f"more than {limits.max_elements} XML elements in the upload.",
                )
            lines.append(parser.CurrentLineNumber)

        def end(_tag) -> None:
            nonlocal depth
            depth -= 1

        parser.StartDoctypeDeclHandler = doctype
        parser.EntityDeclHandler = entity
        parser.UnparsedEntityDeclHandler = lambda n, b, s, p, _note: entity(
            n, False, None, b, s or "unparsed", p
        )
        parser.ExternalEntityRefHandler = external_ref
        parser.StartElementHandler = start
        parser.EndElementHandler = end
        try:
            parser.Parse(data, True)
        except expat.ExpatError as exc:
            raise UploadError(
                "not-well-formed",
                f"{name}:{exc.lineno}",
                f"not well-formed XML ({expat.ErrorString(exc.code)}).",
            ) from None
        # The scan above saw no DTD entity, so the standard tree builder parses
        # the same document with nothing to expand.
        root = ET.fromstring(data)
        places = {id(el): f"{name}:{line}" for el, line in zip(root.iter(), lines)}
        return root, places

    def check_depth(self, root: ET.Element, where: str) -> None:
        """Refuse a tree nested past the bound (after includes are in place)."""
        stack = [(root, 1)]
        while stack:
            el, depth = stack.pop()
            if depth > self.limits.max_depth:
                raise UploadError(
                    "too-deep",
                    where,
                    f"elements nest more than "
                    f"{self.limits.max_depth} deep once includes are in place.",
                )
            stack.extend((child, depth + 1) for child in el)


def read_archive(
    data: bytes, *, limits: UploadLimits | None = None
) -> dict[str, bytes]:
    """Read a zip archive's members, within bounds, for the bytes forms.

    Directories are skipped; each member is read up to ``max_member_bytes``
    whatever its header claims, so a member that inflates past a bound is
    refused rather than read.

    Args
    ----
    data : bytes
        The archive's bytes.
    limits : UploadLimits | None
        The bounds (default :class:`UploadLimits`).

    Returns
    -------
    dict[str, bytes]
        ``{path inside the archive: bytes}``, ready for
        ``from_mjcf_bytes(members[main], members, filename=main)``.

    Raises
    ------
    UploadError
        ``"not-an-archive"``, ``"bad-member-name"`` (an absolute or ``..``
        name, a symbolic link, an encrypted member, a duplicate), or a bound.

    Examples
    --------
    >>> members = read_archive(open("so101.zip", "rb").read())  # doctest: +SKIP
    >>> robot = from_mjcf_bytes(members["scene.xml"], members,
    ...                         filename="scene.xml")  # doctest: +SKIP
    """
    limits = limits or UploadLimits()
    if len(data) > limits.max_total_bytes:
        raise UploadError(
            "too-large",
            "archive",
            f"{len(data)} bytes, more than {limits.max_total_bytes}.",
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise UploadError(
            "not-an-archive", "archive", f"not a zip archive ({exc})."
        ) from None
    files = [info for info in infos if not info.is_dir()]
    if len(files) > limits.max_members:
        raise UploadError(
            "too-many-members",
            "archive",
            f"{len(files)} members, more than {limits.max_members}.",
        )
    out: dict[str, bytes] = {}
    total = 0
    for info in files:
        name = _member_name(info.filename, f"archive member {info.filename!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise UploadError("bad-member-name", name, "a symbolic link is not read.")
        if info.flag_bits & 0x1:
            raise UploadError(
                "bad-member-name", name, "an encrypted member is not read."
            )
        if name in out:
            raise UploadError(
                "bad-member-name", name, "two members have the same path."
            )
        try:
            with archive.open(info) as handle:
                blob = handle.read(limits.max_member_bytes + 1)
        except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError) as exc:
            raise UploadError(
                "not-an-archive", name, f"unreadable member ({exc})."
            ) from None
        if len(blob) > limits.max_member_bytes:
            raise UploadError(
                "too-large", name, f"inflates past {limits.max_member_bytes} bytes."
            )
        total += len(blob)
        if total > limits.max_total_bytes:
            raise UploadError(
                "too-large",
                name,
                f"the archive inflates past {limits.max_total_bytes} bytes.",
            )
        out[name] = blob
    return out


__all__ = ["REASONS", "UploadError", "UploadLimits", "read_archive"]

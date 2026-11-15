# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The bytes forms on an untrusted upload: hostile files refused, the SO-101 read
the same as through its path."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from jaxterity.errors import JaxterityError
from jaxterity.robot import (
    MjcfWarning,
    UploadError,
    UploadLimits,
    from_mjcf,
    from_mjcf_bytes,
    from_urdf,
    from_urdf_bytes,
    read_archive,
)

pytest.importorskip("mujoco")

_ROOT = Path(__file__).resolve().parents[2]
_SO101_URDF = _ROOT / "jaxterity" / "zoo" / "so100" / "so101.urdf"
_SO101_MJCF = _ROOT / "examples" / "assets" / "so101_mjcf"

_BODY = (
    '<body name="base"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>'
    '<body name="bob"><joint name="pivot" type="hinge" axis="0 1 0"/>'
    '<inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.1"/>{geom}'
    "</body></body>"
)


def _mjcf(head: str = "", geom: str = "", asset: str = "") -> bytes:
    return (
        f'<mujoco model="m">\n{head}\n<asset>{asset}</asset>\n'
        f"<worldbody>{_BODY.format(geom=geom)}</worldbody>\n</mujoco>"
    ).encode()


_URDF = """<?xml version="1.0"?>
{doctype}<robot name="arm">
  <link name="base">
    <inertial><mass value="0.5"/><inertia ixx="0.01" iyy="0.01" izz="0.01"/></inertial>
    <visual><geometry><mesh filename="{mesh}"/></geometry></visual>
  </link>
  <link name="tip">
    <inertial><mass value="{mass}"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01"/></inertial>
  </link>
  <joint name="j" type="revolute"><parent link="base"/><child link="tip"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>
"""


def _urdf(mesh: str = "meshes/base.stl", doctype: str = "", mass: str = "1") -> bytes:
    return _URDF.format(mesh=mesh, doctype=doctype, mass=mass).encode()


def _refused(reason: str, read, *args, **kwargs) -> UploadError:
    with pytest.raises(UploadError) as info:
        read(*args, **kwargs)
    assert info.value.reason == reason, str(info.value)
    assert isinstance(info.value, JaxterityError)
    return info.value


def _cube_stl(side: float) -> bytes:
    """A closed binary STL cube, ``side`` metres, centred on the origin."""
    h = side / 2.0
    v = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    quads = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    out = bytearray(b"\0" * 80 + struct.pack("<I", len(tris)))
    for tri in tris:
        out += struct.pack("<3f", 0.0, 0.0, 0.0)
        for i in tri:
            out += struct.pack("<3f", *v[i])
        out += b"\0\0"
    return bytes(out)


# --- the hostile files ---------------------------------------------------------


def test_an_include_of_etc_passwd_is_refused_with_its_place():
    data = b'<mujoco model="m">\n  <include file="/etc/passwd"/>\n</mujoco>'
    err = _refused("outside-upload", from_mjcf_bytes, data, filename="scene.xml")
    assert err.place == 'scene.xml:2 <include file="/etc/passwd">'


@pytest.mark.parametrize("ref", ["../../../../etc/passwd", "parts/../../x.xml"])
def test_an_include_climbing_out_of_the_upload_is_refused(ref):
    data = f'<mujoco model="m"><include file="{ref}"/></mujoco>'.encode()
    err = _refused("outside-upload", from_mjcf_bytes, data, filename="scene.xml")
    assert ref in err.place


def test_a_dotdot_mesh_path_is_refused_in_mjcf_and_urdf():
    data = _mjcf(asset='<mesh name="arm" file="../../secret.stl"/>')
    err = _refused("outside-upload", from_mjcf_bytes, data, {"a.stl": b"x"})
    assert err.place == 'model.xml:3 <mesh file="../../secret.stl">'
    err = _refused("outside-upload", from_urdf_bytes, _urdf(mesh="../meshes/base.stl"))
    assert err.place == 'robot.urdf:5 <mesh filename="../meshes/base.stl">'


@pytest.mark.parametrize("meshdir", ["/etc", "../.."])
def test_a_meshdir_outside_the_upload_is_refused(meshdir):
    data = _mjcf(head=f'<compiler meshdir="{meshdir}"/>')
    err = _refused("outside-upload", from_mjcf_bytes, data)
    assert f'<compiler meshdir="{meshdir}">' in err.place


@pytest.mark.parametrize(
    "ref", ["/etc/hosts.stl", "file:///etc/hosts.stl", "https://example.com/a.stl"]
)
def test_an_asset_path_or_url_outside_the_upload_is_refused(ref):
    data = _mjcf(head='<compiler strippath="true"/>', asset=f'<mesh file="{ref}"/>')
    _refused("outside-upload", from_mjcf_bytes, data)
    _refused("outside-upload", from_urdf_bytes, _urdf(mesh=ref))


_LAUGHS = (
    '<!DOCTYPE {root} [<!ENTITY lol "lol">'
    + "".join(
        f'<!ENTITY lol{i} "{("&lol%s;" % (i - 1 if i > 1 else "")) * 10}">'
        for i in range(1, 10)
    )
    + "]>\n"
)


def test_a_billion_laughs_entity_is_refused():
    urdf = _urdf(doctype=_LAUGHS.format(root="robot"), mass="&lol9;")
    err = _refused("entity-declaration", from_urdf_bytes, urdf)
    assert err.place.startswith("robot.urdf:2")
    mjcf = _LAUGHS.format(root="mujoco").encode() + _mjcf(head="<!-- &lol9; -->")
    _refused("entity-declaration", from_mjcf_bytes, mjcf)


@pytest.mark.parametrize(
    "doctype",
    [
        '<!DOCTYPE robot [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n',
        '<!DOCTYPE robot [<!ENTITY % dtd SYSTEM "http://example.com/x.dtd"> %dtd;]>\n',
        '<!DOCTYPE robot SYSTEM "http://example.com/robot.dtd">\n',
    ],
    ids=["external-entity", "external-parameter-entity", "external-dtd"],
)
def test_an_external_entity_is_refused(doctype):
    err = _refused(
        "external-entity", from_urdf_bytes, _urdf(doctype=doctype, mass="&xxe;")
    )
    assert err.place.startswith("robot.urdf:2")


def test_a_file_past_the_size_bound_is_refused():
    big = b'<robot name="r">' + b" " * (8 * 2**20) + b"</robot>"
    err = _refused("too-large", from_urdf_bytes, big)
    assert err.place == "robot.urdf"
    small = UploadLimits(max_document_bytes=256)
    _refused("too-large", from_mjcf_bytes, _mjcf(), limits=small)
    _refused(
        "too-large",
        from_mjcf_bytes,
        _mjcf(),
        {"m.stl": b"x" * 300},
        limits=UploadLimits(max_member_bytes=256),
    )
    _refused(
        "too-large",
        from_mjcf_bytes,
        _mjcf(),
        {"m.stl": b"x" * 300},
        limits=UploadLimits(max_total_bytes=len(_mjcf()) + 100),
    )


def test_too_many_elements_too_deep_or_too_many_members_is_refused():
    many = b'<robot name="r">' + b"<link/>" * 50 + b"</robot>"
    _refused(
        "too-many-elements", from_urdf_bytes, many, limits=UploadLimits(max_elements=20)
    )
    deep = b'<robot name="r">' + b"<a>" * 30 + b"</a>" * 30 + b"</robot>"
    _refused("too-deep", from_urdf_bytes, deep, limits=UploadLimits(max_depth=10))
    members = {f"m{i}.stl": b"" for i in range(5)}
    _refused(
        "too-many-members",
        from_mjcf_bytes,
        _mjcf(),
        members,
        limits=UploadLimits(max_members=4),
    )


def test_a_deep_tree_made_of_includes_is_refused():
    leaf = b'<mujoco model="p">' + b"<a>" * 6 + b"</a>" * 6 + b"</mujoco>"
    main = (
        b'<mujoco model="m"><x><x><x><x><include file="p.xml"/></x></x></x></x>'
        b"</mujoco>"
    )
    _refused(
        "too-deep",
        from_mjcf_bytes,
        main,
        {"p.xml": leaf},
        limits=UploadLimits(max_depth=8),
    )


def test_an_include_must_be_a_member_and_is_read_once():
    data = b'<mujoco model="m"><include file="arm.xml"/></mujoco>'
    _refused("not-in-upload", from_mjcf_bytes, data)
    loop = {
        "arm.xml": b'<mujoco model="a"><include file="model.xml"/></mujoco>',
        "model.xml": data,
    }
    _refused("repeated-include", from_mjcf_bytes, data, loop)


def test_a_nested_include_resolves_from_the_main_files_directory_as_in_mujoco(
    tmp_path,
):
    def body(name: str) -> bytes:
        return (
            f'<mujoco><worldbody><body name="{name}"><joint type="hinge"/>'
            '<geom size="0.1"/></body></worldbody></mujoco>'
        ).encode()

    members = {
        "robot/sub/a.xml": b'<mujoco><include file="b.xml"/></mujoco>',
        "robot/b.xml": body("from_main_dir"),
        "robot/sub/b.xml": body("from_including_dir"),
    }
    main = b'<mujoco model="m"><include file="sub/a.xml"/></mujoco>'
    for name, blob in {**members, "robot/main.xml": main}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(blob)
    robot = from_mjcf_bytes(main, members, filename="robot/main.xml")
    assert [lk.name for lk in robot.links] == ["from_main_dir"]
    _same_robot(from_mjcf(tmp_path / "robot" / "main.xml"), robot)


def test_a_plugin_or_attached_model_is_refused():
    plugin = _mjcf(head='<extension><plugin plugin="mujoco.pid"/></extension>')
    _refused("unsupported-element", from_mjcf_bytes, plugin)
    attach = _mjcf(asset='<model name="other" file="other.xml"/>')
    _refused(
        "unsupported-element", from_mjcf_bytes, attach, {"other.xml": b"<mujoco/>"}
    )


def test_a_texture_not_in_the_upload_is_refused():
    data = _mjcf(asset='<texture name="t" type="2d" file="wood.png"/>')
    err = _refused("not-in-upload", from_mjcf_bytes, data)
    assert "wood.png" in err.place


def test_a_member_name_leaving_the_upload_is_refused():
    _refused("bad-member-name", from_mjcf_bytes, _mjcf(), {"../x.stl": b""})
    _refused("bad-member-name", from_mjcf_bytes, _mjcf(), {"/abs/x.stl": b""})
    _refused("bad-member-name", from_urdf_bytes, _urdf(), filename="../robot.urdf")


def test_malformed_xml_or_the_wrong_root_is_refused():
    _refused("not-well-formed", from_urdf_bytes, b"<robot><link></robot>")
    _refused("not-well-formed", from_urdf_bytes, b"<robot>&undeclared;</robot>")
    _refused("not-a-model", from_urdf_bytes, _mjcf())
    _refused("not-a-model", from_mjcf_bytes, _urdf())


def test_mujocos_own_refusal_is_carried():
    data = _mjcf(geom='<geom type="sphere" size="0.1" material="missing"/>')
    err = _refused("mujoco-refused", from_mjcf_bytes, data)
    assert "missing" in str(err)


# --- meshes: read from the upload, or an opaque handle ---------------------------


def test_a_mesh_in_the_upload_is_read_from_the_upload():
    """Mass from a member's geometry: a 0.1 m cube at density 1000 is 1 kg."""
    data = (
        b'<mujoco model="m"><compiler meshdir="meshes"/>'
        b'<asset><mesh file="cube.stl"/></asset><worldbody><body name="b">'
        b'<joint type="hinge"/><geom type="mesh" mesh="cube" density="1000"/>'
        b"</body></worldbody></mujoco>"
    )
    robot = from_mjcf_bytes(data, {"meshes/cube.stl": _cube_stl(0.1)})
    np.testing.assert_allclose(float(robot.link_map["b"].mass), 1.0, rtol=1e-6)


def test_an_asset_path_resolves_from_its_directory_as_in_mujoco(tmp_path):
    """``meshdir="meshes/visual"`` and ``../collision/cube.stl`` stay inside."""
    data = (
        b'<mujoco model="m"><compiler meshdir="meshes/visual"/>'
        b'<asset><mesh file="../collision/cube.stl"/></asset><worldbody>'
        b'<body name="b"><joint type="hinge"/><geom type="mesh" mesh="cube"/>'
        b"</body></worldbody></mujoco>"
    )
    members = {"meshes/collision/cube.stl": _cube_stl(0.1)}
    for name, blob in {**members, "model.xml": data}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(blob)
    _same_robot(from_mjcf(tmp_path / "model.xml"), from_mjcf_bytes(data, members))
    climbing = data.replace(b"../collision", b"../../../collision")
    _refused("outside-upload", from_mjcf_bytes, climbing, members)


def test_a_mesh_not_in_the_upload_stays_an_opaque_handle():
    geom = '<geom type="mesh" mesh="shell"/>'
    data = _mjcf(asset='<mesh name="shell" file="shell.stl"/>', geom=geom)
    with pytest.warns(MjcfWarning, match="shell.stl"):
        robot = from_mjcf_bytes(data)
    np.testing.assert_allclose(float(robot.link_map["bob"].mass), 1.0)


def test_a_mesh_a_bodys_mass_needs_is_refused_when_absent():
    data = (
        b'<mujoco model="m"><asset><mesh file="shell.stl"/></asset><worldbody>'
        b'<body name="b"><joint type="hinge"/><geom type="mesh" mesh="shell"/>'
        b"</body></worldbody></mujoco>"
    )
    err = _refused("mesh-needed-for-inertia", from_mjcf_bytes, data)
    assert err.place == 'model.xml:1 <geom mesh="shell">'


def test_a_urdf_mesh_is_an_opaque_handle_and_package_uris_stay_in_their_package():
    robot = from_urdf_bytes(_urdf(mesh="package://arm/meshes/base.stl"))
    assert robot.link_map["base"].visual == "package://arm/meshes/base.stl"
    _refused("outside-upload", from_urdf_bytes, _urdf(mesh="package://arm/../../x.stl"))


# --- the SO-101 reads the same through its bytes as through its path ------------


def _members(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _same_robot(a, b) -> None:
    assert (a.name, len(a.links), len(a.joints)) == (
        b.name,
        len(b.links),
        len(b.joints),
    )
    pa, pb = a.parameters(), b.parameters()
    assert pa.keys() == pb.keys()
    for key in pa:
        np.testing.assert_array_equal(np.asarray(pa[key]), np.asarray(pb[key]), key)
    assert [j.limits for j in a.joints] == [j.limits for j in b.joints]
    assert [(lk.visual, lk.collision) for lk in a.links] == [
        (lk.visual, lk.collision) for lk in b.links
    ]
    assert a.attestation_handle == b.attestation_handle


def test_the_so101_urdf_reads_the_same_through_its_bytes():
    robot = from_urdf_bytes(_SO101_URDF.read_bytes(), filename="so101.urdf")
    _same_robot(from_urdf(_SO101_URDF), robot)
    assert robot.source == "upload:so101.urdf"


def test_the_so101_mjcf_and_its_scene_read_the_same_through_their_bytes():
    members = _members(_SO101_MJCF)
    for main in ("scene.xml", "so101_new_calib.xml"):
        robot = from_mjcf_bytes(members[main], members, filename=main)
        _same_robot(from_mjcf(_SO101_MJCF / main), robot)


def test_the_so101_scene_reads_the_same_from_an_archive():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, blob in _members(_SO101_MJCF).items():
            archive.writestr(f"so101/{name}", blob)
    members = read_archive(buffer.getvalue())
    robot = from_mjcf_bytes(
        members["so101/scene.xml"], members, filename="so101/scene.xml"
    )
    _same_robot(from_mjcf(_SO101_MJCF / "scene.xml"), robot)


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, blob in entries.items():
            archive.writestr(name, blob)
    return buffer.getvalue()


def test_an_archive_with_a_hostile_member_is_refused():
    _refused("bad-member-name", read_archive, _zip({"../../evil.xml": b"x"}))
    _refused("bad-member-name", read_archive, _zip({"/etc/evil.xml": b"x"}))
    bomb = _zip({"zeros.stl": b"\0" * 2_000_000})
    assert len(bomb) < 50_000
    _refused(
        "too-large", read_archive, bomb, limits=UploadLimits(max_member_bytes=10**6)
    )
    _refused("not-an-archive", read_archive, b"not a zip")
    link = zipfile.ZipInfo("link.stl")
    link.external_attr = 0o120777 << 16  # a symbolic link
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(link, "/etc/passwd")
    _refused("bad-member-name", read_archive, buffer.getvalue())

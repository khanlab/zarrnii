"""Voxel sizes must survive writing and reading, in every format.

ZarrNii stores spatial values in mm. Each writer has to convert from
``axes_units`` to the unit it declares in the file, and each reader back to mm.
To cover a new format, add a line to ``FORMATS``.
"""

import warnings

import dask.array as da
import ngff_zarr as nz
import numpy as np
import pytest
from numpy.testing import assert_allclose

from zarrnii import ZarrNii, density_from_points
from zarrnii.core import (
    VALID_AXES_UNITS,
    _convert_spatial_unit_to_mm,
    _normalize_ngff_image_to_mm,
)

# A different voxel size and shape on each axis, so that swapped axes also fail
SHAPE_ZYX = (16, 24, 32)
ZOOMS_MM_ZYX = (0.004, 0.0018, 0.0016)

# (extension, writer, reader)
FORMATS = [
    pytest.param(".ome.zarr", "to_ome_zarr", "from_ome_zarr", id="ome-zarr"),
    pytest.param(".ozx", "to_ome_zarr", "from_ome_zarr", id="ozx"),
    pytest.param(".nii.gz", "to_nifti", "from_nifti", id="nifti"),
    pytest.param(".ims", "to_imaris", "from_imaris", id="imaris"),
]

# The same voxel size, given in different units: (axes_units, units per mm)
SOURCE_UNITS = [
    pytest.param(None, 1.0, id="no-unit"),
    pytest.param("millimeter", 1.0, id="mm"),
    pytest.param("micrometer", 1000.0, id="um"),
]


def _make_image(unit, per_mm, axes_order="ZYX"):
    order = slice(None) if axes_order == "ZYX" else slice(None, None, -1)
    data = np.arange(np.prod(SHAPE_ZYX), dtype=np.uint16)
    return ZarrNii.from_darr(
        da.from_array(data.reshape((1, *SHAPE_ZYX[order]))),
        axes_order=axes_order,
        spacing=[z * per_mm for z in ZOOMS_MM_ZYX[order]],
        axes_units=None if unit is None else dict.fromkeys("zyx", unit),
    )


def _imaris_attr(path, name):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "r") as f:
        return b"".join(f["DataSetInfo/Image"].attrs[name]).decode()


def _imaris_voxel_sizes_zyx(path):
    """Voxel sizes stored in an .ims file, without going through a reader."""
    return [
        (
            float(_imaris_attr(path, f"ExtMax{i}"))
            - float(_imaris_attr(path, f"ExtMin{i}"))
        )
        / int(_imaris_attr(path, "XYZ"[i]))
        for i in (2, 1, 0)
    ]


@pytest.mark.parametrize("axes_order", ["ZYX", "XYZ"])
@pytest.mark.parametrize("unit, per_mm", SOURCE_UNITS)
@pytest.mark.parametrize("ext, writer, reader", FORMATS)
def test_voxel_size_round_trip(tmp_path, ext, writer, reader, unit, per_mm, axes_order):
    path = str(tmp_path / f"image{ext}")
    getattr(_make_image(unit, per_mm, axes_order), writer)(path)

    zooms = getattr(ZarrNii, reader)(path).get_zooms(axes_order="ZYX")

    # Within 0.001 um: the Imaris reader rounds to that
    assert_allclose(zooms, ZOOMS_MM_ZYX, rtol=0, atol=1e-6)


@pytest.mark.parametrize("axes_order", ["ZYX", "XYZ"])
@pytest.mark.parametrize("unit, per_mm", SOURCE_UNITS)
def test_imaris_file_extents_are_in_um(tmp_path, unit, per_mm, axes_order):
    """Check the file itself: a writer and a reader could be wrong in opposite ways."""
    path = str(tmp_path / "image.ims")
    _make_image(unit, per_mm, axes_order).to_imaris(path)

    assert _imaris_attr(path, "Unit") == "um"
    # Extents have 3 decimals, so voxel sizes are within 0.001 um / size
    assert_allclose(_imaris_voxel_sizes_zyx(path), [4.0, 1.8, 1.6], rtol=0, atol=1e-4)
    assert "Voxel size: 1.600 x 1.800 x 4.000 um" in _imaris_attr(path, "Description")


def test_imaris_converts_each_axis_from_its_own_unit(tmp_path):
    """Units set by hand are not converted to mm, so they can be anything."""
    znimg = _make_image(None, 1.0)
    znimg.ngff_image.scale = {"c": 1.0, "z": 4000.0, "y": 1.8, "x": 0.0016}
    znimg.ngff_image.axes_units = {"z": "nanometer", "y": "micrometer"}  # x: mm
    path = str(tmp_path / "image.ims")
    znimg.to_imaris(path)

    assert_allclose(_imaris_voxel_sizes_zyx(path), [4.0, 1.8, 1.6], rtol=0, atol=1e-4)


def _make_ngff_image(units, mm_per_unit):
    """An image at (0.01, 0.02, 0.03) mm (z, y, x), with the given unit on each axis."""
    data = np.zeros((1, *SHAPE_ZYX), dtype=np.uint16)
    data[0, 5, 6, 7] = 100
    origin_mm = (0.01, 0.02, 0.03)
    return nz.NgffImage(
        data=da.from_array(data),
        dims=["c", "z", "y", "x"],
        scale={"c": 1.0}
        | {d: s / f for d, s, f in zip("zyx", ZOOMS_MM_ZYX, mm_per_unit)},
        translation={"c": 0.0}
        | {d: t / f for d, t, f in zip("zyx", origin_mm, mm_per_unit)},
        axes_units=units,
    )


MIXED_UNITS = ({"z": "nanometer", "y": "micrometer"}, (1e-6, 1e-3, 1.0))  # x: mm
MICROMETERS = (dict.fromkeys("zyx", "micrometer"), (1e-3, 1e-3, 1e-3))
MILLIMETERS = (dict.fromkeys("zyx", "millimeter"), (1.0, 1.0, 1.0))


def test_from_ngff_image_converts_to_mm():
    ngff_image = _make_ngff_image(*MIXED_UNITS)
    ngff_image.channel_names = ["DAPI"]
    original_scale = dict(ngff_image.scale)

    znimg = ZarrNii.from_ngff_image(ngff_image)

    assert_allclose([znimg.scale[d] for d in "zyx"], ZOOMS_MM_ZYX)
    assert_allclose([znimg.translation[d] for d in "zyx"], [0.01, 0.02, 0.03])
    assert znimg.ngff_image.channel_names == ["DAPI"]
    # The image that was passed in is not changed
    assert ngff_image.scale == original_scale
    assert ngff_image.axes_units == MIXED_UNITS[0]


@pytest.mark.parametrize("ext, writer, reader", FORMATS)
def test_from_ngff_image_round_trip(tmp_path, ext, writer, reader):
    path = str(tmp_path / f"image{ext}")
    getattr(ZarrNii.from_ngff_image(_make_ngff_image(*MIXED_UNITS)), writer)(path)

    zooms = getattr(ZarrNii, reader)(path).get_zooms(axes_order="ZYX")
    assert_allclose(zooms, ZOOMS_MM_ZYX, rtol=0, atol=1e-6)


def test_density_from_points_is_the_same_for_um_and_mm():
    points = np.array([[0.03, 0.02, 0.01], [0.0412, 0.0308, 0.03]])  # x, y, z in mm
    in_um, in_mm = (
        density_from_points(points, ZarrNii.from_ngff_image(_make_ngff_image(*units)))
        for units in (MICROMETERS, MILLIMETERS)
    )

    assert in_mm.data.sum().compute() == 2
    np.testing.assert_array_equal(in_um.data.compute(), in_mm.data.compute())
    assert_allclose(in_um.get_affine_matrix(), in_mm.get_affine_matrix())


def test_create_mip_is_the_same_for_um_and_mm():
    (mips_um, slabs_um), (mips_mm, slabs_mm) = (
        ZarrNii.from_ngff_image(_make_ngff_image(*units)).create_mip(
            slab_thickness_um=20.0, slab_spacing_um=20.0, return_slabs=True
        )
        for units in (MICROMETERS, MILLIMETERS)
    )

    assert len(slabs_mm) > 1
    assert [(s["start_idx"], s["end_idx"]) for s in slabs_um] == [
        (s["start_idx"], s["end_idx"]) for s in slabs_mm
    ]
    for mip_um, mip_mm in zip(mips_um, mips_mm):
        assert_allclose(mip_um.compute(), mip_mm.compute())


@pytest.mark.parametrize("unit", sorted(VALID_AXES_UNITS))
def test_every_valid_unit_can_be_converted(unit):
    assert _convert_spatial_unit_to_mm(1.0, unit) > 0


@pytest.mark.parametrize(
    "unit, mm",
    [("centimeter", 10.0), ("angstrom", 1e-7), ("inch", 25.4), ("kilometer", 1e6)],
)
def test_from_darr_converts_other_units(unit, mm):
    znimg = ZarrNii.from_darr(
        da.zeros((1, *SHAPE_ZYX)),
        spacing=(1.0, 2.0, 3.0),
        axes_units=dict.fromkeys("zyx", unit),
    )
    assert_allclose(_scale_xyz(znimg), np.array([3.0, 2.0, 1.0]) * mm)


def test_missing_unit_means_mm():
    assert _convert_spatial_unit_to_mm(2.0, None) == 2.0

    ngff_image = nz.NgffImage(
        data=da.zeros(SHAPE_ZYX),
        dims=["z", "y", "x"],
        scale={"z": 4.0, "y": 0.0018, "x": 0.0016},
        translation={"z": 0.0, "y": 0.0, "x": 0.0},
        axes_units={"z": "micrometer", "y": None},
    )
    normalized = _normalize_ngff_image_to_mm(ngff_image)
    assert_allclose([normalized.scale[d] for d in "zyx"], ZOOMS_MM_ZYX)


@pytest.mark.parametrize("backend", ["ngff-zarr", "ome-zarr-py"])
def test_ome_zarr_writes_mm_for_none_units(tmp_path, backend):
    """ngff-zarr gives ``{"x": None, ...}`` for a file without units."""
    znimg = _make_image(None, 1.0)
    znimg.ngff_image.axes_units = dict.fromkeys("czyx")
    path = str(tmp_path / "image.ome.zarr")
    znimg.to_ome_zarr(path, backend=backend)

    units = nz.from_ngff_zarr(path).images[0].axes_units
    assert [units[d] for d in "zyx"] == ["millimeter"] * 3


def test_ome_zarr_file_without_units_is_read_as_um(tmp_path):
    ngff_image = nz.to_ngff_image(
        np.zeros(SHAPE_ZYX, dtype=np.uint16),
        dims=["z", "y", "x"],
        scale={"z": 4.0, "y": 1.8, "x": 1.6},
    )
    path = str(tmp_path / "image.ome.zarr")
    nz.to_ngff_zarr(path, nz.to_multiscales(ngff_image, scale_factors=[]))
    assert not any(nz.from_ngff_zarr(path).images[0].axes_units.values())

    zooms = ZarrNii.from_ome_zarr(path).get_zooms(axes_order="ZYX")
    assert_allclose(zooms, ZOOMS_MM_ZYX)


def _write_ome_tif(path, units):
    """Write voxel sizes of 1.6, 0.0018 and 0.004 (x, y, z) with the given units."""
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(
        path,
        np.zeros(SHAPE_ZYX, dtype=np.uint16),
        photometric="minisblack",
        ome=True,
        metadata={
            "axes": "ZYX",
            "PhysicalSizeX": 1.6,
            "PhysicalSizeY": 0.0018,
            "PhysicalSizeZ": 0.004,
            **{f"PhysicalSize{ax}Unit": unit for ax, unit in units.items()},
        },
    )


def _write_imaris(path, unit):
    """Write voxel sizes of 1.6, 1.8 and 4 (x, y, z) with the given unit."""
    h5py = pytest.importorskip("h5py")
    _make_image("micrometer", 1000.0).to_imaris(path)
    with h5py.File(path, "r+") as f:
        attrs = f["DataSetInfo/Image"].attrs
        del attrs["Unit"]
        if unit is not None:
            attrs["Unit"] = np.array([c.encode() for c in unit])


def _scale_xyz(znimg):
    assert {znimg.ngff_image.axes_units[ax] for ax in "xyz"} == {"millimeter"}
    return [znimg.scale[ax] for ax in "xyz"]


@pytest.mark.parametrize("axes_order", ["ZYX", "XYZ"])
def test_ome_tif_uses_the_unit_of_each_axis(tmp_path, axes_order):
    path = str(tmp_path / "image.ome.tif")
    _write_ome_tif(path, {"X": "µm", "Y": "mm", "Z": "mm"})

    znimg = ZarrNii.from_ome_tif(path, axes_order=axes_order)

    assert_allclose(_scale_xyz(znimg), [0.0016, 0.0018, 0.004])


@pytest.mark.parametrize(
    "units, expected",
    [
        ({}, [1.6e-3, 1.8e-6, 4e-6]),
        ({"X": "nm"}, [1.6e-6, 1.8e-6, 4e-6]),
        ({"Z": "mm"}, [1.6e-3, 1.8e-6, 4e-3]),
    ],
)
def test_ome_tif_axis_without_unit_is_um(tmp_path, units, expected):
    path = str(tmp_path / "image.ome.tif")
    _write_ome_tif(path, units)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        znimg = ZarrNii.from_ome_tif(path)

    assert_allclose(_scale_xyz(znimg), expected)


def test_ome_tif_warns_for_an_unknown_unit(tmp_path):
    path = str(tmp_path / "image.ome.tif")
    _write_ome_tif(path, {"X": "µm", "Y": "pixel", "Z": "mm"})

    with pytest.warns(UserWarning, match="'pixel' of PhysicalSizeYUnit"):
        znimg = ZarrNii.from_ome_tif(path)

    assert_allclose(_scale_xyz(znimg), [0.0016, 1.8e-6, 0.004])


@pytest.mark.parametrize(
    "unit, mm", [("um", 1e-3), ("µm", 1e-3), ("mm", 1.0), ("nm", 1e-6), (None, 1e-3)]
)
def test_imaris_uses_the_unit_in_the_file(tmp_path, unit, mm):
    path = str(tmp_path / "image.ims")
    _write_imaris(path, unit)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        znimg = ZarrNii.from_imaris(path)

    assert_allclose(_scale_xyz(znimg), np.array([1.6, 1.8, 4.0]) * mm, rtol=1e-3)


def test_imaris_warns_for_an_unknown_unit(tmp_path):
    path = str(tmp_path / "image.ims")
    _write_imaris(path, "furlong")

    with pytest.warns(UserWarning, match="'furlong' of the Imaris file"):
        znimg = ZarrNii.from_imaris(path)

    assert_allclose(_scale_xyz(znimg), [0.0016, 0.0018, 0.004], rtol=1e-3)


def test_axes_units_overrides_the_units_in_the_file(tmp_path):
    """The units in the files are not recognised, but there is no warning."""
    tif, ims = str(tmp_path / "image.ome.tif"), str(tmp_path / "image.ims")
    _write_ome_tif(tif, {"X": "pixel", "Y": "pixel", "Z": "pixel"})
    _write_imaris(ims, "furlong")
    axes_units = {"x": "millimeter", "y": "meter", "z": "nanometer"}

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        from_tif = ZarrNii.from_ome_tif(tif, axes_units=axes_units)
        from_ims = ZarrNii.from_imaris(ims, axes_units=axes_units)

    assert_allclose(_scale_xyz(from_tif), [1.6, 1.8, 4e-9])
    assert_allclose(_scale_xyz(from_ims), [1.6, 1800.0, 4e-6], rtol=1e-3)

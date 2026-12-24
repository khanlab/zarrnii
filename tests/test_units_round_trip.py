"""Voxel sizes must survive writing and reading, in every format.

ZarrNii stores spatial values in mm. Each writer has to convert from
``axes_units`` to the unit it declares in the file, and each reader back to mm.
To cover a new format, add a line to ``FORMATS``.
"""

import dask.array as da
import ngff_zarr as nz
import numpy as np
import pytest
from numpy.testing import assert_allclose

from zarrnii import ZarrNii
from zarrnii.core import _convert_spatial_unit_to_mm, _normalize_ngff_image_to_mm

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
    """from_ngff_image doesn't convert to mm, so the units can be anything."""
    ngff_image = nz.NgffImage(
        data=da.zeros((1, *SHAPE_ZYX), dtype=np.uint16),
        dims=["c", "z", "y", "x"],
        scale={"c": 1.0, "z": 4000.0, "y": 1.8, "x": 0.0016},
        translation={"c": 0.0, "z": 0.0, "y": 0.0, "x": 0.0},
        axes_units={"z": "nanometer", "y": "micrometer"},  # none for x: mm
    )
    path = str(tmp_path / "image.ims")
    ZarrNii.from_ngff_image(ngff_image).to_imaris(path)

    assert_allclose(_imaris_voxel_sizes_zyx(path), [4.0, 1.8, 1.6], rtol=0, atol=1e-4)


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

"""from_nifti warns when it can't keep the affine of the file (#306)."""

import itertools
import warnings

import nibabel as nib
import numpy as np
import pytest

from zarrnii import ZarrNii

SHAPE = (20, 30, 40)
ZOOMS = (1.0, 2.0, 3.0)
TRANSLATION = (-7.0, 11.0, 5.0)


def _rotation(degrees):
    """Rotation about the third world axis."""
    a = np.deg2rad(degrees)
    return np.array(
        [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]
    )


def _write(path, linear, units="mm", translation=TRANSLATION):
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = translation
    img = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), affine)
    img.header.set_xyzt_units(units)
    img.to_filename(path)
    return affine


def _corner_error(affine, linear_kept):
    far = np.array(SHAPE) - 1
    corners = np.array(list(itertools.product(*[(0, n) for n in far])))
    return np.linalg.norm(corners @ (affine[:3, :3] - linear_kept).T, axis=1).max()


LOADS = [
    {"axes_order": "XYZ"},
    {"axes_order": "ZYX"},
    {"axes_order": "XYZ", "as_ref": True},
    {"axes_order": "ZYX", "as_ref": True},
    {"axes_order": "XYZ", "as_ref": True, "zooms": (2.0, 2.0, 2.0)},
    {"axes_order": "ZYX", "as_ref": True, "zooms": (2.0, 2.0, 2.0)},
]


@pytest.mark.parametrize("kwargs", LOADS)
@pytest.mark.parametrize("units, mm", [("mm", 1.0), ("micron", 1e-3)])
def test_oblique_affine_warns_with_the_largest_corner_error(
    tmp_path, kwargs, units, mm
):
    path = str(tmp_path / "oblique.nii")
    affine = _write(path, _rotation(20) @ np.diag(ZOOMS), units)
    expected = _corner_error(affine, np.diag(ZOOMS)) * mm

    with pytest.warns(UserWarning, match="can't be kept") as record:
        ZarrNii.from_nifti(path, **kwargs)

    (message,) = [str(w.message) for w in record if "can't be kept" in str(w.message)]
    assert f"up to {expected:.3g} mm" in message
    assert record[0].filename == __file__


def test_voxel_size_that_does_not_match_the_header_warns(tmp_path):
    path = str(tmp_path / "zooms.nii")
    img = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), np.diag([*ZOOMS, 1.0]))
    img.header["pixdim"][1:4] = (1.0, 2.0, 2.0)  # the sform still has 3.0
    img.to_filename(path)
    assert nib.load(path).affine[2, 2] == 3.0
    assert nib.load(path).header.get_zooms()[2] == 2.0

    with pytest.warns(UserWarning, match="can't be kept"):
        ZarrNii.from_nifti(path)


@pytest.mark.parametrize("kwargs", LOADS)
def test_axis_aligned_affine_does_not_warn(tmp_path, kwargs):
    """All 48 combinations of flips and permutations."""
    path = str(tmp_path / "aligned.nii")
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            _write(path, np.eye(3)[:, perm] * signs @ np.diag(ZOOMS))
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                ZarrNii.from_nifti(path, **kwargs)


@pytest.mark.parametrize("units, scale", [("mm", 1e-3), ("micron", 1.0)])
def test_rounding_does_not_warn(tmp_path, units, scale):
    """Small voxels far from the origin, with the float32 precision of NIfTI."""
    path = str(tmp_path / "small.nii")
    linear = np.diag([1.625, 1.625, 4.0]) * scale
    _write(path, linear, units, translation=np.array([9e3, -7e3, 8e3]) * scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ZarrNii.from_nifti(path)

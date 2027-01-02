"""from_nifti(as_ref=True) must give the same grid as loading the image."""

import itertools

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose

from zarrnii import ZarrNii

SHAPE = (20, 30, 40)
ZOOMS = (1.0, 2.0, 3.0)
TRANSLATION = (-7.0, 11.0, 5.0)


def _write(path, linear=np.diag(ZOOMS), shape=SHAPE):
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = TRANSLATION
    nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine).to_filename(path)
    return affine


def _spatial(znimg, values):
    """Values per data dimension as (x, y, z)."""
    by_dim = dict(zip(znimg.dims, values))
    return [by_dim[d] for d in "xyz"]


@pytest.mark.parametrize("axes_order", ["XYZ", "ZYX"])
@pytest.mark.parametrize(
    "shape", [SHAPE, (*SHAPE, 2), (2, 1, *SHAPE)], ids=["3D", "4D", "5D"]
)
def test_as_ref_has_the_grid_of_the_image(tmp_path, axes_order, shape):
    path = str(tmp_path / "image.nii")
    _write(path, shape=shape)

    img = ZarrNii.from_nifti(path, axes_order=axes_order)
    ref = ZarrNii.from_nifti(path, axes_order=axes_order, as_ref=True)

    assert ref.dims == img.dims
    assert ref.shape == img.shape
    assert_allclose(ref.get_affine_matrix(), img.get_affine_matrix())


@pytest.mark.parametrize("axes_order", ["XYZ", "ZYX"])
@pytest.mark.parametrize("n_channels", [None, 2])
def test_zooms_keep_the_extent_of_anisotropic_images(tmp_path, axes_order, n_channels):
    path = str(tmp_path / "image.nii")
    _write(path, shape=SHAPE if n_channels is None else (*SHAPE, n_channels))

    ref = ZarrNii.from_nifti(
        path, axes_order=axes_order, as_ref=True, zooms=(2.0, 3.0, 4.0)
    )

    assert _spatial(ref, ref.shape) == [10, 20, 30]  # 20 x 60 x 120 mm
    assert [ref.scale[d] for d in "xyz"] == [2.0, 3.0, 4.0]
    assert ref.shape[0] == (n_channels or 1)


@pytest.mark.parametrize("axes_order", ["XYZ", "ZYX"])
def test_zooms_keep_origin_and_orientation(tmp_path, axes_order):
    """All 48 combinations of flips and permutations."""
    path = str(tmp_path / "image.nii")
    new_zooms = (0.5, 1.0, 4.0)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            directions = np.eye(3)[:, perm] * signs
            expected = _write(path, directions @ np.diag(ZOOMS))
            expected[:3, :3] = directions @ np.diag(new_zooms)

            ref = ZarrNii.from_nifti(
                path, axes_order=axes_order, as_ref=True, zooms=new_zooms
            )
            affine = ref.get_affine_matrix()
            if axes_order == "ZYX":
                affine = affine[:, [2, 1, 0, 3]]
            assert_allclose(affine, expected, err_msg=f"{perm} {signs}")


@pytest.mark.parametrize("zoom", [0.1, 0.3, 0.7, 0.0016])
def test_zooms_equal_to_the_voxel_size_keep_the_shape(tmp_path, zoom):
    """The header has the voxel sizes as float32, e.g. 0.7 as 0.69999999."""
    path = str(tmp_path / "image.nii")
    _write(path, np.eye(3) * zoom)
    ref = ZarrNii.from_nifti(path, as_ref=True, zooms=(zoom,) * 3)
    assert ref.shape == (1, *SHAPE)


def test_zooms_larger_than_the_image_keep_one_voxel(tmp_path):
    path = str(tmp_path / "image.nii")
    _write(path)
    ref = ZarrNii.from_nifti(path, as_ref=True, zooms=(50.0, 50.0, 50.0))
    assert ref.shape == (1, 1, 1, 2)


def test_zooms_are_refused_for_5d(tmp_path):
    path = str(tmp_path / "image.nii")
    _write(path, shape=(2, 1, *SHAPE))
    with pytest.raises(ValueError, match="3D or 4D"):
        ZarrNii.from_nifti(path, as_ref=True, zooms=(2.0, 2.0, 2.0))

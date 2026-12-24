"""to_imaris must never change voxel values silently (#296)."""

import dask.array as da
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from zarrnii import ZarrNii

h5py = pytest.importorskip("h5py", reason="h5py required for Imaris support")

SHAPE_ZYX = (4, 6, 5)


def _image(values, dtype, shape=SHAPE_ZYX):
    """A one-channel CZYX image that cycles through *values*."""
    return np.resize(np.array(values, dtype=dtype), (1, *shape))


def _write(data, path, axes_order="ZYX"):
    znimg = ZarrNii.from_darr(da.from_array(data), axes_order=axes_order)
    return znimg.to_imaris(str(path))


def _stored_channels(path):
    with h5py.File(path, "r") as f:
        time_point = f["DataSet/ResolutionLevel 0/TimePoint 0"]
        return [
            time_point[f"Channel {c}/Data"][()] for c in range(len(time_point.keys()))
        ]


def _thumbnail(path):
    with h5py.File(path, "r") as f:
        return f["Thumbnail/Data"][()]


def _check_round_trip(data, path, stored_dtype):
    _write(data, path)
    channels = _stored_channels(path)
    assert [c.dtype for c in channels] == [np.dtype(stored_dtype)] * len(data)
    assert_array_equal(np.stack(channels), data)
    assert_array_equal(ZarrNii.from_imaris(str(path)).data.compute(), data)


@pytest.mark.parametrize(
    "dtype, values, stored_dtype",
    [
        # Types that Imaris has are kept, whatever the values
        ("uint8", [0, 1, 255], "uint8"),
        ("uint16", [0, 1, 255], "uint16"),
        ("uint16", [0, 256, 4999, 65535], "uint16"),
        (">u2", [0, 256, 4999, 65535], "uint16"),
        ("float32", [-1.5, 0.1, 1e6], "float32"),
        ("float16", [-1.5, 0.1, 1000], "float32"),
        ("float64", [-1.5, 0.25, 70000], "float32"),
        ("bool", [False, True], "uint8"),
        # Other integers get the smallest type that holds the values
        ("int8", [0, 127], "uint8"),
        ("int16", [0, 255], "uint8"),
        ("int16", [0, 256, 32767], "uint16"),
        ("int32", [0, 255], "uint8"),
        ("int32", [0, 256], "uint16"),
        ("int32", [0, 299], "uint16"),
        ("int32", [0, 65535], "uint16"),
        ("uint32", [0, 255], "uint8"),
        ("uint32", [0, 256, 4999], "uint16"),
        ("uint32", [0, 65535], "uint16"),
        ("int64", [0, 255], "uint8"),
        ("int64", [0, 65535], "uint16"),
        ("uint64", [0, 65535], "uint16"),
    ],
)
def test_voxels_are_identical(tmp_path, dtype, values, stored_dtype):
    _check_round_trip(_image(values, dtype), tmp_path / "x.ims", stored_dtype)


@pytest.mark.parametrize(
    "dtype, values",
    [
        ("int8", [-1, 5]),
        ("int16", [-1, 300]),
        ("int32", [-1, 5]),
        ("int32", [0, 65536]),
        ("uint32", [0, 65536]),
        ("int64", [0, 65536]),
        ("uint64", [0, 2**64 - 1]),
    ],
)
def test_integers_that_do_not_fit_raise(tmp_path, dtype, values):
    path = tmp_path / "x.ims"
    path.write_bytes(b"existing file")

    with pytest.raises(ValueError) as excinfo:
        _write(_image(values, dtype), path)

    message = str(excinfo.value)
    for part in (dtype, str(min(values)), str(max(values)), "onvert"):
        assert part in message
    assert path.read_bytes() == b"existing file"


def test_unsupported_type_raises(tmp_path):
    with pytest.raises(ValueError, match="complex64"):
        _write(_image([0, 1j], "complex64"), tmp_path / "x.ims")


@pytest.mark.parametrize("dtype", ["int16", "int32", "uint32"])
def test_all_channels_get_the_same_type(tmp_path, dtype):
    data = np.concatenate([_image([0, 7], dtype), _image([0, 300], dtype)])
    _check_round_trip(data, tmp_path / "x.ims", "uint16")


def test_xyz_labels(tmp_path):
    data = np.arange(120, dtype=np.int32).reshape(1, 5, 6, 4) * 3
    path = _write(data, tmp_path / "x.ims", axes_order="XYZ")
    assert_array_equal(_stored_channels(path)[0], data[0].transpose(2, 1, 0))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int32", "float32"])
def test_thumbnail_is_scaled(tmp_path, dtype):
    top = 200 if dtype == "uint8" else 1024
    ramp = np.linspace(0, top, 5).astype(dtype)  # increases along x
    data = np.broadcast_to(ramp, (2, *SHAPE_ZYX)).copy()
    data[1] //= 2

    thumbnail = _thumbnail(_write(data, tmp_path / "x.ims"))

    assert thumbnail.dtype == np.uint8
    assert thumbnail.shape == (256, 512)
    for c in range(2):  # each channel is scaled by its own maximum
        row = thumbnail[0, c * 256 : c * 256 + 5].astype(int)
        assert row[0] == 0
        assert row[-1] == 255
        assert (np.diff(row) > 0).all()


def test_thumbnail_of_empty_and_negative_images(tmp_path):
    assert not _thumbnail(_write(_image([0], "uint16"), tmp_path / "a.ims")).any()

    thumbnail = _thumbnail(_write(_image([-2, 0, 2], "float32"), tmp_path / "b.ims"))
    assert thumbnail.max() == 255


def test_thumbnail_of_long_narrow_image(tmp_path):
    data = _image([0, 500], "uint16", shape=(2, 300, 10))
    assert _thumbnail(_write(data, tmp_path / "x.ims")).shape == (256, 256)

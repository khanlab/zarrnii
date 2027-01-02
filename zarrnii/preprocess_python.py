"""MATLAB-equivalent uint16 imadjust -> -90 rotation -> uint8 export.

This standalone preprocessing helper can be used without MATLAB on a cluster.
It deliberately stays outside the package until the desired input convention
for the larger dataset is settled.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image


def matlab_uint16_png(plane):
    if plane.ndim != 2 or plane.dtype != np.uint16:
        raise ValueError("Expected a 2D uint16 plane")
    hist = np.bincount(plane.ravel(), minlength=65536)
    cdf = np.cumsum(hist, dtype=np.float64) / plane.size
    lo = int(np.searchsorted(cdf, 0.01, side="right"))
    hi = int(np.searchsorted(cdf, 0.99, side="left"))
    if lo == hi:
        lo, hi = 0, 65535
    values = np.arange(65536, dtype=np.float64)
    adjusted = np.floor(np.clip((values - lo) / (hi - lo), 0, 1) * 65535 + 0.5).astype(
        np.uint16
    )
    single = adjusted.astype(np.float32) / np.float32(65535)
    lut8 = np.floor(single * np.float32(255) + np.float32(0.5)).astype(np.uint8)
    return np.rot90(lut8[plane], k=-1), (lo / 65535, hi / 65535)


if __name__ == "__main__":
    folder = Path(__file__).parent
    image = nib.load(folder / "out_original_z1100.nii.gz")
    raw = np.asanyarray(image.dataobj).squeeze()
    result, limits = matlab_uint16_png(raw)
    oracle = np.asarray(Image.open(folder / "original_1100.png"))
    different = np.count_nonzero(result != oracle)
    error = np.max(np.abs(result.astype(np.int16) - oracle.astype(np.int16)))
    report = {
        "limits": limits,
        "different_pixels": int(different),
        "max_uint8_error": int(error),
        "pixel_count": int(result.size),
    }
    (folder / "python_preprocessing_validation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    if different:
        raise RuntimeError("Python preprocessing did not match the MATLAB oracle")

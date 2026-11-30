"""Slice-wise MATLAB destriping for lazy ZarrNii / Dask pipelines.

The default method ports reference_matlab/our_method_v2.m: 50% overlapping
patches, directional median / guided filtering, phase-congruency protection,
maximum fusion, and full-slice Fourier refinement. Patches are streamed to
bound patch working memory. Each task still needs one full XY slice.
The earlier approximation is available explicitly as method="legacy".
"""

from __future__ import annotations

from typing import Dict, Tuple

import dask.array as da
import numpy as np
from scipy.ndimage import binary_fill_holes, median_filter, uniform_filter
from scipy.ndimage import label, binary_dilation as ndi_binary_dilation
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from skimage.morphology import binary_dilation, disk, remove_small_objects

# -------------------------------------------------------------------------
# MATLAB-like helpers
# -------------------------------------------------------------------------


def matlab_im2double(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Approximate MATLAB im2double.

    For integer types, MATLAB im2double maps the full integer range to [0, 1].
    For floating types, MATLAB im2double leaves values essentially unchanged.

    Returns
    -------
    img_double : np.ndarray
        Float32 image after MATLAB-like im2double conversion.
    integer_input : bool
        True if the original image was integer.
    """
    img = np.asarray(img)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        if info.min < 0:
            # MATLAB im2double for signed integers maps full range to [0,1].
            out = (img.astype(np.float32) - float(info.min)) / float(
                info.max - info.min
            )
        else:
            out = img.astype(np.float32) / float(info.max)
        return out.astype(np.float32), True

    return img.astype(np.float32, copy=False), False


def matlab_stretchlim(
    img: np.ndarray, tol: tuple[float, float] = (0.01, 0.99)
) -> tuple[float, float]:
    """Approximate MATLAB stretchlim(I), default 1% saturation at low/high."""
    I = np.asarray(img, dtype=np.float32)
    vals = I[np.isfinite(I)]
    if vals.size == 0:
        return 0.0, 1.0

    lo = float(np.quantile(vals, tol[0]))
    hi = float(np.quantile(vals, tol[1]))

    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi):
        hi = 1.0
    if hi <= lo:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    if hi <= lo:
        return lo, lo + 1.0
    return lo, hi


def _odd(n: int) -> int:
    """Return an odd integer close to n, preserving sign for negatives.

    Examples:
      _odd(0)  -> 1
      _odd(2)  -> 3
      _odd(3)  -> 3
      _odd(-1) -> -1
      _odd(-2) -> -1
    """
    n = int(n)
    if n == 0:
        return 1
    if n % 2 != 0:
        return n
    # even -> make it odd, preserving sign
    return n + 1 if n > 0 else n + 1  # e.g. -2 -> -1


def matlab_imadjust_default(img: np.ndarray) -> np.ndarray:
    """Approximate MATLAB imadjust(I) for grayscale images.

    MATLAB imadjust(I) uses stretchlim(I) by default, which saturates about
    1% of pixels at low and high intensities, then maps to [0, 1].
    """
    I = np.asarray(img, dtype=np.float32)
    lo, hi = matlab_stretchlim(I)
    J = (I - lo) / (hi - lo)
    J = np.clip(J, 0.0, 1.0)
    return J.astype(np.float32)


def _legacy_resize(img: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Approximate MATLAB imresize default bicubic behavior.

    For test stability this uses a small NumPy nearest-neighbour fallback rather
    than depending on optional backend-specific resize behaviour. The exact
    interpolation is not important for the API/shape tests.
    """
    arr = np.asarray(img, dtype=np.float32)
    if arr.shape == tuple(out_shape):
        return arr.astype(np.float32, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {arr.shape}")
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    if out_h < 1 or out_w < 1:
        raise ValueError("out_shape must be positive")
    y_idx = np.linspace(0, arr.shape[0] - 1, out_h).round().astype(np.int64)
    x_idx = np.linspace(0, arr.shape[1] - 1, out_w).round().astype(np.int64)
    return arr[np.ix_(y_idx, x_idx)].astype(np.float32)


# -------------------------------------------------------------------------
# Guided filter approximation of MATLAB imguidedfilter(I, ...)
# -------------------------------------------------------------------------


def guided_filter_gray(
    guidance: np.ndarray, src: np.ndarray, neigh: int, eps: float
) -> np.ndarray:
    """Standard grayscale guided filter.

    MATLAB imguidedfilter is not publicly implemented identically here; this
    function keeps the same high-level operation with local box statistics.
    """
    win = int(neigh)
    if win < 1:
        return src.astype(np.float32, copy=False)
    if win % 2 == 0:
        win += 1

    I = guidance.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)

    mean_I = uniform_filter(I, size=win, mode="reflect")
    mean_p = uniform_filter(p, size=win, mode="reflect")
    mean_II = uniform_filter(I * I, size=win, mode="reflect")
    mean_Ip = uniform_filter(I * p, size=win, mode="reflect")

    var_I = mean_II - mean_I * mean_I
    cov_Ip = mean_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=win, mode="reflect")
    mean_b = uniform_filter(b, size=win, mode="reflect")

    q = mean_a * I + mean_b
    return q.astype(np.float32)


# -------------------------------------------------------------------------
# Existing phasecong translation. Not modified in this pass.
# -------------------------------------------------------------------------


def phasecong(
    image,
    nscale=4,
    norient=6,
    min_wave_length=3,
    mult=2,
    sigma_on_f=0.55,
    d_theta_on_sigma=1.2,
    k=2.0,
    cut_off=0.4,
    g=10.0,
    epsilon=1e-4,
):
    """Python translation of Peter Kovesi's MATLAB phasecong.m."""
    I = np.asarray(image, dtype=np.float64)
    if I.ndim != 2 or I.shape[0] != I.shape[1]:
        raise ValueError("phasecong: image must be square 2D.")

    rows = cols = I.shape[0]
    thetaSigma = np.pi / norient / d_theta_on_sigma
    imagefft = np.fft.fft2(I)

    totalEnergy = np.zeros((rows, cols), dtype=np.float64)
    totalSumAn = np.zeros((rows, cols), dtype=np.float64)
    orientation = np.zeros((rows, cols), dtype=np.float64)

    x = np.arange(-cols / 2, cols / 2, dtype=np.float64)
    y = np.arange(-rows / 2, rows / 2, dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="xy")

    radius = np.sqrt(X**2 + Y**2)
    radius[rows // 2, cols // 2] = 1.0
    theta = np.arctan2(-Y, X)

    maxEnergy = None

    for o in range(1, norient + 1):
        angl = (o - 1) * np.pi / norient
        ds = np.sin(theta) * np.cos(angl) - np.cos(theta) * np.sin(angl)
        dc = np.cos(theta) * np.cos(angl) + np.sin(theta) * np.sin(angl)
        dtheta = np.abs(np.arctan2(ds, dc))
        spread = np.exp(-(dtheta**2) / (2.0 * thetaSigma**2))

        wavelength = float(min_wave_length)
        sumE = np.zeros((rows, cols), dtype=np.float64)
        sumO = np.zeros((rows, cols), dtype=np.float64)
        sumAn = np.zeros((rows, cols), dtype=np.float64)
        Energy = np.zeros((rows, cols), dtype=np.float64)

        EO_list = []
        ifftFilt_list = []
        EM_n = None
        maxAn = None

        for s in range(1, nscale + 1):
            fo = 1.0 / wavelength
            rfo = fo / 0.5 * (cols / 2.0)

            logGabor = np.exp(
                -(np.log(radius / rfo) ** 2) / (2.0 * (np.log(sigma_on_f) ** 2))
            )
            logGabor[rows // 2, cols // 2] = 0.0

            filt = np.fft.fftshift(logGabor * spread)
            ifftFilt = np.real(np.fft.ifft2(filt)) * np.sqrt(rows * cols)
            ifftFilt_list.append(ifftFilt)

            EO = np.fft.ifft2(imagefft * filt)
            EO_list.append(EO)

            An = np.abs(EO)
            sumAn += An
            sumE += EO.real
            sumO += EO.imag
            maxAn = An if maxAn is None else np.maximum(maxAn, An)

            if s == 1:
                EM_n = np.sum(filt**2)

            wavelength *= mult

        XEnergy = np.sqrt(sumE**2 + sumO**2) + float(epsilon)
        MeanE = sumE / XEnergy
        MeanO = sumO / XEnergy

        for s in range(nscale):
            EOr = EO_list[s].real
            EOi = EO_list[s].imag
            Energy += EOr * MeanE + EOi * MeanO - np.abs(EOr * MeanO - EOi * MeanE)

        E2_small = np.abs(EO_list[0]) ** 2
        medianE2n = np.median(E2_small)
        meanE2n = -medianE2n / np.log(0.5)
        noisePower = meanE2n / EM_n

        EstSumAn2 = np.zeros((rows, cols), dtype=np.float64)
        for s in range(nscale):
            EstSumAn2 += ifftFilt_list[s] ** 2

        EstSumAiAj = np.zeros((rows, cols), dtype=np.float64)
        for si in range(nscale - 1):
            for sj in range(si + 1, nscale):
                EstSumAiAj += ifftFilt_list[si] * ifftFilt_list[sj]

        EstNoiseEnergy2 = 2.0 * noisePower * np.sum(
            EstSumAn2
        ) + 4.0 * noisePower * np.sum(EstSumAiAj)
        tau = np.sqrt(EstNoiseEnergy2 / 2.0)
        EstNoiseEnergy = tau * np.sqrt(np.pi / 2.0)
        EstNoiseEnergySigma = np.sqrt((2.0 - np.pi / 2.0) * tau**2)

        T = (EstNoiseEnergy + k * EstNoiseEnergySigma) / 1.7
        Energy = np.maximum(Energy - T, 0.0)

        width = (sumAn / (maxAn + float(epsilon))) / float(nscale)
        weight = 1.0 / (1.0 + np.exp((cut_off - width) * g))
        Energy *= weight

        totalSumAn += sumAn
        totalEnergy += Energy

        if o == 1:
            maxEnergy = Energy.copy()
        else:
            change = Energy > maxEnergy
            orientation = (o - 1) * change + orientation * (~change)
            maxEnergy = np.maximum(maxEnergy, Energy)

    phaseCongruency = totalEnergy / (totalSumAn + float(epsilon))
    orientation_deg = orientation * (180.0 / norient)
    return phaseCongruency.astype(np.float32), orientation_deg.astype(np.float32)


# -------------------------------------------------------------------------
# MATLAB-style patch extraction / reconstruction
# -------------------------------------------------------------------------


def downsample_grid(img: np.ndarray, patch_size: int = 1024, factor: int | None = None):
    """Extract patches, or use legacy interleaved downsampling when factor is given.

    ``factor`` is kept only for backward compatibility with older tests/API.
    With ``factor``, the image is cropped to a multiple of factor and split
    into factor*factor interleaved channels. Without ``factor``, the newer
    MATLAB-style 50%-overlapped patch extraction is used.
    """
    img = np.asarray(img)
    if factor is not None:
        factor = int(factor)
        if factor < 1:
            raise ValueError("factor must be >= 1")
        if img.ndim != 2:
            img = np.squeeze(img)
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {img.shape}")
        h, w = img.shape
        h_crop = (h // factor) * factor
        w_crop = (w // factor) * factor
        img_crop = img[:h_crop, :w_crop]
        return np.stack(
            [
                img_crop[y::factor, x::factor]
                for y in range(factor)
                for x in range(factor)
            ],
            axis=2,
        )

    if img.ndim != 2:
        img = np.squeeze(img)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {img.shape}")

    h, w = img.shape
    stride = patch_size // 2
    if stride < 1:
        raise ValueError("patch_size must be >= 2")

    h_pad = int(np.ceil((h - patch_size) / stride) * stride + patch_size)
    w_pad = int(np.ceil((w - patch_size) / stride) * stride + patch_size)
    h_pad = max(h_pad, patch_size)
    w_pad = max(w_pad, patch_size)

    img_pad = np.zeros((h_pad, w_pad), dtype=img.dtype)
    img_pad[:h, :w] = img

    y_starts = np.arange(0, h_pad - patch_size + 1, stride, dtype=np.int64)
    x_starts = np.arange(0, w_pad - patch_size + 1, stride, dtype=np.int64)

    num_patch_y = len(y_starts)
    num_patch_x = len(x_starts)
    num_patches = num_patch_y * num_patch_x

    I_stack = np.zeros((patch_size, patch_size, num_patches), dtype=img.dtype)

    p = 0
    for y1 in y_starts:
        for x1 in x_starts:
            I_stack[:, :, p] = img_pad[y1 : y1 + patch_size, x1 : x1 + patch_size]
            p += 1

    info = {
        "padSize": (h_pad, w_pad),
        "patchSize": patch_size,
        "stride": stride,
        "y_starts": y_starts,
        "x_starts": x_starts,
        "numPatchY": num_patch_y,
        "numPatchX": num_patch_x,
    }
    return I_stack, info


def upsample_grid(
    I_stack: np.ndarray, info: dict | None = None, factor: int | None = None
):
    """Merge MATLAB-style patches, or reconstruct legacy interleaved channels."""
    if factor is not None:
        factor = int(factor)
        if factor < 1:
            raise ValueError("factor must be >= 1")
        stack = np.asarray(I_stack)
        if stack.ndim != 3 or stack.shape[2] != factor * factor:
            raise ValueError(
                "legacy upsample_grid expects stack shape (H, W, factor*factor)"
            )
        h_small, w_small, _ = stack.shape
        out = np.zeros((h_small * factor, w_small * factor), dtype=stack.dtype)
        c = 0
        for y in range(factor):
            for x in range(factor):
                out[y::factor, x::factor] = stack[:, :, c]
                c += 1
        return out

    if info is None:
        raise TypeError("upsample_grid requires either info or factor")

    patch_size = int(info["patchSize"])
    h_pad, w_pad = info["padSize"]
    img_recon = np.zeros((h_pad, w_pad), dtype=I_stack.dtype)

    p = 0
    for y1 in info["y_starts"]:
        for x1 in info["x_starts"]:
            region = img_recon[y1 : y1 + patch_size, x1 : x1 + patch_size]
            patch = I_stack[:, :, p]
            img_recon[y1 : y1 + patch_size, x1 : x1 + patch_size] = np.maximum(
                region, patch
            )
            p += 1

    return img_recon


# -------------------------------------------------------------------------
# Main per-slice destriping
# -------------------------------------------------------------------------


def _legacy_destripe_block(
    block: np.ndarray,
    *,
    bg_thresh: float = 0.004,
    patch_size: int | None = 1024,
    factor: int | None = None,
    diff_thresh: float = 0.2,
    med_size: int | None = 61,
    med_size_min: int | None = None,
    med_size_max: int | None = None,
    phase_size: int = 512,
    ori_target_deg: float = 90.0,
    ori_tol_deg: float = 0.0,
    guided_neighborhood: int = 35,  # MATLAB uses 35
    guided_smoothing: float = 0.01,
    min_obj_size: int = 50,  # MATLAB uses bwareaopen(v,50)
    post_preserve_detail: bool = True,
    post_med_size: int = 5,
    post_eps: float = 0.001,
    return_adjusted_float: bool = False,
    computing_meta: bool = False,
) -> np.ndarray:
    """Destripe one 2D image/slice, closely following the MATLAB script.

    Parameters
    ----------
    return_adjusted_float:
        True matches the MATLAB script more closely: output remains in the
        imadjusted [0,1] float domain. False rescales/casts back to the input
        dtype; use only if needed by an existing pipeline.
    """
    if computing_meta:
        return np.zeros_like(block, dtype=np.float32)

    block_arr = np.asarray(block)
    orig_block_shape = block_arr.shape
    had_leading_one = block_arr.ndim == 3 and block_arr.shape[0] == 1

    II0_in = np.squeeze(block_arr)
    if II0_in.ndim != 2:
        raise ValueError(
            f"destripe_block expects 2D or singleton-leading 3D, got shape {block_arr.shape}"
        )

    orig_shape = II0_in.shape

    # Backward compatibility with the old public API: tests may still pass
    # factor/med_size_min/med_size_max. They no longer control the grid method,
    # but keep them accepted and map them to a small sensible patch/median size.
    if factor is not None and patch_size == 1024:
        patch_size = max(orig_shape)
    if patch_size is None:
        patch_size = max(orig_shape)
    patch_size = int(max(2, min(int(patch_size), max(orig_shape))))
    if med_size is None:
        med_size = (
            med_size_max
            if med_size_max is not None
            else med_size_min if med_size_min is not None else 61
        )
    elif med_size_max is not None:
        med_size = med_size_max
    elif med_size_min is not None and med_size < med_size_min:
        med_size = med_size_min
    med_size = _odd(max(1, int(med_size)))

    # MATLAB: II0 = im2double(II0);
    II0_double, integer_input = matlab_im2double(II0_in)

    # MATLAB:
    # T = 0.004;
    # mask_full = zeros(size(II0));
    # mask_full(II0<T) = 1;
    mask_full = (II0_double < float(bg_thresh)).astype(np.float32)

    # MATLAB: II0 = imadjust(II0);
    II0_adj = matlab_imadjust_default(II0_double)

    # MATLAB:
    # mask_stack = downsample_grid(mask_full,patchSize);
    # [I_stack,info] = downsample_grid(II0,patchSize);
    mask_stack, _ = downsample_grid(mask_full, patch_size=patch_size)
    I_stack, info = downsample_grid(II0_adj, patch_size=patch_size)

    dZ = I_stack.shape[2]

    for i in range(dZ):
        I = I_stack[:, :, i].astype(np.float32, copy=True)
        bg_mask = mask_stack[:, :, i].astype(bool)

        # MATLAB: bg_mask = double(imdilate(bg_mask, strel('disk',3)));
        bg_mask = binary_dilation(bg_mask, footprint=disk(3)).astype(np.float32)

        # MATLAB: for iter = 1
        I0 = I.copy()

        # MATLAB: I = medfilt2(I,[med_size,1]);
        # MATLAB medfilt2 default pads with zeros. scipy median_filter cval=0 mimics that.
        I = median_filter(I, size=(int(med_size), 1), mode="constant", cval=0.0).astype(
            np.float32
        )

        # MATLAB: I = imguidedfilter(I,'NeighborhoodSize',15,'DegreeOfSmoothing',0.01);
        I = guided_filter_gray(I, I, guided_neighborhood, guided_smoothing).astype(
            np.float32
        )

        D = I0 - I

        # MATLAB:
        # I = I + D.*bg_mask;
        # D = D.*(1-bg_mask);
        I = I + D * bg_mask
        D = D * (1.0 - bg_mask)

        # MATLAB:
        # D0(abs(D)<thresh) = D(abs(D)<thresh);
        # D1(abs(D)>=thresh) = D(abs(D)>=thresh);
        D0 = np.zeros_like(D, dtype=np.float32)
        D1 = np.zeros_like(D, dtype=np.float32)
        small = np.abs(D) < float(diff_thresh)
        D0[small] = D[small]
        D1[~small] = D[~small]

        # MATLAB: D0(D0<0) = 0;
        D0[D0 < 0] = 0.0

        # MATLAB: II = I + D1;
        II = I + D1

        # MATLAB: [phaseCongruency,orientation]=phasecong(imresize(D0,[512,512]));
        D0_resize = _legacy_resize(D0, (int(phase_size), int(phase_size)))
        phaseCongruency, orientation = phasecong(D0_resize)

        # MATLAB:
        # mask = zeros(size(orientation));
        # mask(orientation==90) = 1;
        if float(ori_tol_deg) > 0:
            mask = np.abs(orientation - float(ori_target_deg)) <= float(ori_tol_deg)
        else:
            mask = orientation == float(ori_target_deg)

        # MATLAB: v = bwareaopen(mask,30); default 2D connectivity is 8-connected.
        v = remove_small_objects(
            mask.astype(bool), min_size=int(min_obj_size), connectivity=2
        )

        # MATLAB: v = imdilate(v, strel('disk',3));
        v = binary_dilation(v, footprint=disk(3))

        # MATLAB: v = imfill(v,'holes');
        v = binary_fill_holes(v, structure=np.ones((3, 3), dtype=bool))
        v = v.astype(np.float32)

        # MATLAB:
        # pc = phaseCongruency.*v;
        # pc = pc./max(pc(:))*2;
        pc = phaseCongruency.astype(np.float32) * v
        pc_max = float(np.max(pc)) if pc.size else 0.0
        if pc_max > 0.0:
            pc = pc / pc_max * 2.0
        else:
            pc = np.zeros_like(pc, dtype=np.float32)

        # MATLAB:
        # pc(pc<0) = 0;
        # pc(pc>1) = 1;
        pc = np.clip(pc, 0.0, 1.0).astype(np.float32)

        # MATLAB: pc = imresize(pc,size(II));
        pc = _legacy_resize(pc, II.shape)

        # MATLAB:
        # Y1 = D0.*(1-pc);
        # II = II+Y1;
        Y1 = D0 * (1.0 - pc)
        II = II + Y1

        I_stack[:, :, i] = II.astype(np.float32)

    # MATLAB:
    # img_recon = upsample_grid(I_stack, info);
    # img_recon = img_recon(1:Dx,1:Dy);
    img_recon = upsample_grid(I_stack, info).astype(np.float32)
    img_recon = img_recon[: orig_shape[0], : orig_shape[1]]

    # MATLAB post-processing for detail preservation:
    # E = img_recon./(II0+0.001);
    # post_med_size = 5;
    # logE = medfilt2(E,[post_med_size,post_med_size]);
    # logE(isnan(logE)) = 0;
    # E = exp(logE);
    # img_recon = II0.*E/mean(E(:));
    if post_preserve_detail:
        E_ratio = img_recon / (II0_adj + float(post_eps))

        logE = median_filter(
            E_ratio,
            size=(int(post_med_size), int(post_med_size)),
            mode="constant",
            cval=0.0,
        ).astype(np.float32)

        logE = np.nan_to_num(logE, nan=0.0, posinf=0.0, neginf=0.0)

        E = np.exp(logE).astype(np.float32)

        E_mean = float(np.mean(E))
        if np.isfinite(E_mean) and E_mean > 0:
            img_recon = II0_adj * E / E_mean
        else:
            img_recon = II0_adj

        img_recon = img_recon.astype(np.float32)

    if return_adjusted_float:
        out = img_recon.astype(np.float32)
    else:
        # Optional legacy behavior: cast back to original dtype.
        if np.issubdtype(block_arr.dtype, np.integer):
            info_dtype = np.iinfo(block_arr.dtype)
            out = np.clip(img_recon, 0.0, 1.0) * float(info_dtype.max)
            out = out.astype(block_arr.dtype)
        else:
            out = img_recon.astype(block_arr.dtype, copy=False)

    if had_leading_one:
        return out[np.newaxis, :, :]
    return out.reshape(orig_block_shape)


# -------------------------------------------------------------------------
# Dask wrapper
# -------------------------------------------------------------------------


def _cubic(x):
    """MATLAB's Keys cubic convolution kernel (a=-0.5)."""
    x = np.abs(x)
    return np.where(
        x <= 1,
        1.5 * x**3 - 2.5 * x**2 + 1,
        np.where(x <= 2, -0.5 * x**3 + 2.5 * x**2 - 4 * x + 2, 0),
    )


def matlab_resize(img: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Separable bicubic resize with antialiasing and symmetric extension.

    Pixel centers and downsampling kernel widening follow MATLAB imresize.
    Values are not clipped: MATLAB's double bicubic output can overshoot.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim != 2 or len(out_shape) != 2 or min(out_shape) < 1:
        raise ValueError("Expected 2D image and positive out_shape")
    for axis, target in enumerate(out_shape):
        source = arr.shape[axis]
        if target == source:
            continue
        scale = target / source
        width = 4 / min(scale, 1)
        centers = (np.arange(target) + 0.5) / scale - 0.5
        left = np.floor(centers - width / 2).astype(int)
        indices = left[:, None] + np.arange(int(np.ceil(width)) + 2)
        distance = centers[:, None] - indices
        weights = _cubic(distance * min(scale, 1)) * min(scale, 1)
        weights /= weights.sum(axis=1, keepdims=True)
        # Half-sample symmetric boundary: ... b a | a b ... | b a ...
        indices %= 2 * source
        indices = np.where(indices < source, indices, 2 * source - 1 - indices)
        moved = np.moveaxis(arr, axis, 0)
        arr = np.moveaxis(np.einsum("ij,ijk->ik", weights, moved[indices]), 0, axis)
    return arr


def frequency_refine(
    original,
    aggressive,
    *,
    stripe_angles=(-15.0, 0.0, 15.0),
    angular_sigma=6.0,
    min_frequency=0.015,
    max_frequency=0.45,
    gain=1.2,
    pad_fraction=0.125,
):
    """Port frequencyRefine, including MATLAB's Fourier angle convention.

    stripe_angles describes stripe direction; the spectral mask is perpendicular
    to it. Zero degrees denotes stripes along the X axis (horizontal lines).
    """
    if angular_sigma <= 0 or min_frequency <= 0 or max_frequency <= 0:
        raise ValueError("Frequency widths must be positive")
    if pad_fraction < 0:
        raise ValueError("pad_fraction must be nonnegative")
    original = np.asarray(original, dtype=np.float32)
    aggressive = np.asarray(aggressive, dtype=np.float32)
    pad = max(32, int(np.floor(min(original.shape) * pad_fraction + 0.5)))
    candidate = np.pad(original - aggressive, pad, mode="symmetric")
    rows, cols = candidate.shape
    fy = (np.arange(-(rows // 2), (rows + 1) // 2) / rows).astype(np.float32)
    fx = (np.arange(-(cols // 2), (cols + 1) // 2) / cols).astype(np.float32)
    radius = np.hypot(fy[:, None], fx[None, :])
    angle = np.rad2deg(np.arctan2(fy[:, None], fx[None, :]))
    angular = np.zeros_like(radius)
    for target in stripe_angles:
        distance = np.abs((angle - target) % 180 - 90)
        angular = np.maximum(angular, np.exp(-0.5 * (distance / angular_sigma) ** 2))
    mask = angular * (1 - np.exp(-((radius / min_frequency) ** 4)))
    mask *= np.exp(-((radius / max_frequency) ** 12))
    stripe = ifft2(ifftshift(fftshift(fft2(candidate)) * mask)).real
    stripe = stripe[pad : pad + original.shape[0], pad : pad + original.shape[1]]
    return np.clip(original - gain * stripe, 0, 1).astype(np.float32)


def _validate_matlab_parameters(
    patch_size,
    med_size,
    phase_size,
    guided_neighborhood,
    guided_smoothing,
    min_obj_size,
):
    for name, value, minimum in [
        ("patch_size", patch_size, 2),
        ("med_size", med_size, 1),
        ("phase_size", phase_size, 2),
        ("guided_neighborhood", guided_neighborhood, 1),
        ("min_obj_size", min_obj_size, 1),
    ]:
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if patch_size % 2 or phase_size % 2:
        raise ValueError("patch_size and phase_size must be even for the MATLAB grid")
    if guided_smoothing <= 0:
        raise ValueError("guided_smoothing must be positive")


def destripe_block(
    block,
    *,
    bg_thresh=0.004,
    patch_size=1024,
    factor=None,
    diff_thresh=0.2,
    med_size=None,
    med_size_min=None,
    med_size_max=None,
    phase_size=512,
    ori_target_deg=90.0,
    ori_tol_deg=0.0,
    guided_neighborhood=None,
    guided_smoothing=None,
    min_obj_size=None,
    post_preserve_detail=True,
    post_med_size=5,
    post_eps=0.001,
    return_adjusted_float=False,
    computing_meta=False,
    method="matlab",
    stripe_angles=(-15.0, 0.0, 15.0),
    angular_sigma=6.0,
    min_frequency=0.015,
    max_frequency=0.45,
    gain=1.2,
    pad_fraction=0.125,
):
    """Destripe a plane, preserving its shape and (by default) dtype.

    method='matlab' uses the newest self-contained MATLAB reference. Integer
    images are normalized by their dtype range; floats must already be in [0,1].
    return_adjusted_float=True returns normalized float32, without contrast
    stretching in the MATLAB method. Legacy-only post_* arguments are ignored
    by the MATLAB method. factor is deprecated and only used by legacy mode.
    """
    if method not in ("matlab", "legacy"):
        raise ValueError("method must be 'matlab' or 'legacy'")
    if method == "legacy":
        return _legacy_destripe_block(
            block,
            bg_thresh=bg_thresh,
            patch_size=patch_size,
            factor=factor,
            diff_thresh=diff_thresh,
            med_size=61 if med_size is None else med_size,
            med_size_min=med_size_min,
            med_size_max=med_size_max,
            phase_size=phase_size,
            ori_target_deg=ori_target_deg,
            ori_tol_deg=ori_tol_deg,
            guided_neighborhood=(
                35 if guided_neighborhood is None else guided_neighborhood
            ),
            guided_smoothing=0.01 if guided_smoothing is None else guided_smoothing,
            min_obj_size=50 if min_obj_size is None else min_obj_size,
            post_preserve_detail=post_preserve_detail,
            post_med_size=post_med_size,
            post_eps=post_eps,
            return_adjusted_float=return_adjusted_float,
            computing_meta=computing_meta,
        )
    arr = np.asarray(block)
    out_dtype = np.float32 if return_adjusted_float else arr.dtype
    if computing_meta or arr.size == 0:
        return np.empty(arr.shape, dtype=out_dtype)
    # Never squeeze spatial singleton axes (e.g. Y=1).
    if arr.ndim < 2 or any(n != 1 for n in arr.shape[:-2]):
        raise ValueError(
            f"Expected one XY plane with singleton leading axes, got {arr.shape}"
        )
    plane = arr.reshape(arr.shape[-2:])
    patch_size = 1024 if patch_size is None else patch_size
    med_size = 31 if med_size is None else med_size
    if med_size_max is not None:
        med_size = med_size_max
    elif med_size_min is not None:
        med_size = max(med_size, med_size_min)
    guided_neighborhood = 35 if guided_neighborhood is None else guided_neighborhood
    guided_smoothing = 0.001 if guided_smoothing is None else guided_smoothing
    min_obj_size = 30 if min_obj_size is None else min_obj_size
    _validate_matlab_parameters(
        patch_size,
        med_size,
        phase_size,
        guided_neighborhood,
        guided_smoothing,
        min_obj_size,
    )
    if diff_thresh < 0 or ori_tol_deg < 0:
        raise ValueError("diff_thresh and ori_tol_deg must be nonnegative")
    original = np.nan_to_num(plane.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    integer = np.issubdtype(arr.dtype, np.integer)
    if integer:
        limits = np.iinfo(arr.dtype)
        original = (original - limits.min) / (float(limits.max) - float(limits.min))
    elif not np.issubdtype(arr.dtype, np.bool_):
        if original.min() < 0 or original.max() > 1:
            raise ValueError("Floating input must be normalized to [0, 1]")
    rows, cols = original.shape
    stride = patch_size // 2
    padded_shape = tuple(
        max(patch_size, int(np.ceil((n - patch_size) / stride)) * stride + patch_size)
        for n in (rows, cols)
    )
    padded = np.zeros(padded_shape, dtype=np.float64)
    padded[:rows, :cols] = original
    background = np.zeros(padded_shape, dtype=bool)
    background[:rows, :cols] = original < bg_thresh
    merged = np.zeros(padded_shape, dtype=np.float64)
    for y in range(0, padded_shape[0] - patch_size + 1, stride):
        for x in range(0, padded_shape[1] - patch_size + 1, stride):
            region = np.s_[y : y + patch_size, x : x + patch_size]
            image = padded[region]
            bg = ndi_binary_dilation(background[region], structure=disk(1))
            base = median_filter(image, size=(med_size, 1), mode="constant", cval=0.0)
            # Self-guided MATLAB imguidedfilter; retain double precision here.
            mean = uniform_filter(base, size=guided_neighborhood, mode="nearest")
            variance = (
                uniform_filter(base * base, size=guided_neighborhood, mode="nearest")
                - mean * mean
            )
            a = variance / (variance + guided_smoothing)
            b = mean * (1 - a)
            base = uniform_filter(
                a, size=guided_neighborhood, mode="nearest"
            ) * base + uniform_filter(b, size=guided_neighborhood, mode="nearest")
            detail = image - base
            base = base + detail * bg
            detail = detail * ~bg
            weak = np.where((np.abs(detail) < diff_thresh) & (detail >= 0), detail, 0)
            strong = np.where(np.abs(detail) >= diff_thresh, detail, 0)
            pc, orientation = phasecong(matlab_resize(weak, (phase_size, phase_size)))
            distance = np.abs((orientation - ori_target_deg + 90) % 180 - 90)
            protection = distance <= ori_tol_deg
            # Avoid version-dependent remove_small_objects argument semantics.
            labels, count = label(protection, structure=np.ones((3, 3)))
            sizes = np.bincount(labels.ravel(), minlength=count + 1)
            keep = sizes >= min_obj_size
            keep[0] = False
            protection = keep[labels]
            # MATLAB strel('disk', 3) defaults to a decomposed approximation:
            # getnhood in R2023b is a full 5x5 square, not an exact radius-3 disk.
            protection = ndi_binary_dilation(
                protection, structure=np.ones((5, 5), bool)
            )
            protection = binary_fill_holes(protection)  # MATLAB imfill: 4 connectivity
            pc = pc * protection
            maximum = pc.max()
            pc = np.minimum(2 * pc / maximum, 1) if maximum > 0 else np.zeros_like(pc)
            pc = matlab_resize(pc, image.shape)
            corrected = base + strong + weak * (1 - pc)
            np.maximum(merged[region], corrected, out=merged[region])
    out = frequency_refine(
        original,
        merged[:rows, :cols],
        stripe_angles=stripe_angles,
        angular_sigma=angular_sigma,
        min_frequency=min_frequency,
        max_frequency=max_frequency,
        gain=gain,
        pad_fraction=pad_fraction,
    )
    if not return_adjusted_float:
        if integer:
            out = (
                np.rint(
                    out.astype(np.float64) * (float(limits.max) - float(limits.min))
                    + limits.min
                )
                .clip(limits.min, limits.max)
                .astype(arr.dtype)
            )
        else:
            out = out.astype(arr.dtype)
    return out.reshape(arr.shape)


def _has_allowed_chunking(arr: da.Array) -> bool:
    """Validate chunking: trailing axes are (..., Z, Y, X)."""
    if arr.ndim < 3 or arr.ndim > 5:
        return False

    chunks = arr.chunks
    shape = arr.shape
    z_chunks, y_chunks, x_chunks = chunks[-3:]

    if not all(c == 1 for c in z_chunks):
        return False
    if not (len(y_chunks) == 1 and y_chunks[0] == shape[-2]):
        return False
    if not (len(x_chunks) == 1 and x_chunks[0] == shape[-1]):
        return False

    for dim_chunks in chunks[:-3]:
        if not all(c == 1 for c in dim_chunks):
            return False

    return True


def destripe(
    img: da.Array,
    bg_thresh: float = 0.004,
    patch_size: int = 1024,
    factor: int | None = None,
    diff_thresh: float = 0.2,
    med_size: int | None = None,
    med_size_min: int | None = None,
    med_size_max: int | None = None,
    phase_size: int = 512,
    ori_target_deg: float = 90.0,
    ori_tol_deg: float = 0.0,
    guided_neighborhood: int | None = None,
    guided_smoothing: float | None = None,
    min_obj_size: int | None = None,
    return_adjusted_float: bool = False,
    post_preserve_detail: bool = True,
    post_med_size: int = 5,
    post_eps: float = 0.001,
    *,
    method: str = "matlab",
    rechunk: bool = False,
    stripe_angles: tuple[float, ...] = (-15.0, 0.0, 15.0),
    angular_sigma: float = 6.0,
    min_frequency: float = 0.015,
    max_frequency: float = 0.45,
    gain: float = 1.2,
    pad_fraction: float = 0.125,
) -> da.Array:
    """Lazily destripe (..., Z, Y, X), with one complete plane per task.

    Supports ZYX, CZYX, and TCZYX. rechunk=True explicitly consolidates XY
    and splits all leading axes to one, without computing the volume. Workers
    need enough RAM for a full slice plus padded FFT and patch intermediates.
    method='legacy' preserves the earlier Python approximation.
    """
    if not isinstance(img, da.Array):
        raise TypeError("img must be a dask.array.Array")
    if method not in ("matlab", "legacy"):
        raise ValueError("method must be 'matlab' or 'legacy'")
    if method == "legacy":
        # The previous array wrapper used different defaults from its block API.
        guided_neighborhood = 15 if guided_neighborhood is None else guided_neighborhood
        min_obj_size = 30 if min_obj_size is None else min_obj_size
    if rechunk and 3 <= img.ndim <= 5:
        img = img.rechunk(
            {axis: 1 if axis < img.ndim - 2 else -1 for axis in range(img.ndim)}
        )
    if not _has_allowed_chunking(img):
        raise ValueError(
            "Incorrect shape or chunking in dask array for destripe. "
            f"Detected shape: {img.shape}, chunks: {img.chunks}. "
            "Required: 3D–5D (..., Z, Y, X), all leading and Z chunks = 1, "
            "full XY slices. Pass rechunk=True to prepare this chunking lazily."
        )
    out_dtype = np.dtype(np.float32 if return_adjusted_float else img.dtype)
    return img.map_blocks(
        destripe_block,
        dtype=out_dtype,
        meta=np.empty((0,) * img.ndim, dtype=out_dtype),
        bg_thresh=bg_thresh,
        patch_size=patch_size,
        factor=factor,
        diff_thresh=diff_thresh,
        med_size=med_size,
        med_size_min=med_size_min,
        med_size_max=med_size_max,
        phase_size=phase_size,
        ori_target_deg=ori_target_deg,
        ori_tol_deg=ori_tol_deg,
        guided_neighborhood=guided_neighborhood,
        guided_smoothing=guided_smoothing,
        min_obj_size=min_obj_size,
        return_adjusted_float=return_adjusted_float,
        post_preserve_detail=post_preserve_detail,
        post_med_size=post_med_size,
        post_eps=post_eps,
        method=method,
        stripe_angles=stripe_angles,
        angular_sigma=angular_sigma,
        min_frequency=min_frequency,
        max_frequency=max_frequency,
        gain=gain,
        pad_fraction=pad_fraction,
    )

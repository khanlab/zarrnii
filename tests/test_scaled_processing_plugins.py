"""
Tests for scaled processing plugins functionality.

This module tests the multi-resolution plugin architecture and the bias field
correction implementation to ensure they work correctly with ZarrNii images.
"""

import dask.array as da
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from zarrnii import ZarrNii
from zarrnii.plugins import GaussianBiasFieldCorrection, hookimpl

# Import HAS_ANTSPYX for conditional tests
try:
    from zarrnii.plugins.scaled_processing.n4_biasfield import HAS_ANTSPYX
except ImportError:
    HAS_ANTSPYX = False


class TestScaledProcessingPlugin:
    """Test the pluggy-based scaled processing plugin interface."""

    def test_plugin_interface(self):
        """Test that plain pluggy-style plugins implement the required interface."""

        # Create a minimal implementation using @hookimpl only (no inheritance)
        class TestPlugin:
            @hookimpl
            def lowres_func(self, lowres_array):
                # Simple identity operation
                return lowres_array

            @hookimpl
            def highres_func(self, fullres_array, upsampled_output):
                # Simple multiplication by 2
                return fullres_array * 2

            @hookimpl
            def scaled_processing_plugin_name(self):
                return "Test Plugin"

            @hookimpl
            def scaled_processing_plugin_description(self):
                return "A test plugin"

        plugin = TestPlugin()

        # Test methods directly (no properties required)
        assert plugin.scaled_processing_plugin_name() == "Test Plugin"
        assert plugin.scaled_processing_plugin_description() == "A test plugin"

        # Test lowres function
        test_lowres = np.random.rand(10, 10).astype(np.float32)
        lowres_result = plugin.lowres_func(test_lowres)
        assert lowres_result.shape == test_lowres.shape
        np.testing.assert_array_equal(lowres_result, test_lowres)

        # Test highres function - now both arrays should be same size
        test_fullres = da.from_array(
            np.random.rand(20, 20).astype(np.float32), chunks=(10, 10)
        )
        # Create upsampled version (same size as fullres for new interface)
        upsampled_result = da.from_array(lowres_result, chunks=(10, 10))
        highres_result = plugin.highres_func(test_fullres, upsampled_result)
        assert highres_result.shape == test_fullres.shape
        # Result should be double the original
        np.testing.assert_array_almost_equal(
            highres_result.compute(), test_fullres.compute() * 2
        )


class TestGaussianBiasFieldCorrection:
    """Test the GaussianBiasFieldCorrection plugin."""

    def test_bias_field_plugin_initialization(self):
        """Test GaussianBiasFieldCorrection plugin initialization."""
        plugin = GaussianBiasFieldCorrection(sigma=3.0, mode="constant")

        assert (
            plugin.scaled_processing_plugin_name() == "Gaussian Bias Field Correction"
        )
        assert (
            "Multi-resolution bias field correction"
            in plugin.scaled_processing_plugin_description()
        )
        assert plugin.sigma == 3.0
        assert plugin.mode == "constant"

    def test_lowres_func_basic(self):
        """Test the lowres_func with basic input."""
        plugin = GaussianBiasFieldCorrection(sigma=1.0)

        # Create test data with a simple gradient (simulating bias field)
        test_data = np.ones((20, 20), dtype=np.float32)
        test_data[:, :10] = 0.5  # Create intensity variation

        result = plugin.lowres_func(test_data)

        # Result should have the same shape
        assert result.shape == test_data.shape
        # Result should be smoothed version
        assert np.all(result > 0)  # No zeros due to smoothing

    def test_lowres_func_3d(self):
        """Test the lowres_func with 3D input."""
        plugin = GaussianBiasFieldCorrection(sigma=1.0)

        # Create 3D test data
        test_data = np.ones((10, 20, 20), dtype=np.float32)
        test_data[:, :, :10] = 0.5

        result = plugin.lowres_func(test_data)

        assert result.shape == test_data.shape
        assert np.all(result > 0)

    def test_lowres_func_edge_cases(self):
        """Test lowres_func with edge cases."""
        plugin = GaussianBiasFieldCorrection()

        # Test empty array
        with pytest.raises(ValueError, match="Input array is empty"):
            plugin.lowres_func(np.array([]))

        # Test 1D array
        with pytest.raises(ValueError, match="Input array must be at least 2D"):
            plugin.lowres_func(np.array([1, 2, 3]))

    def test_highres_func_application(self):
        """Test the highres_func with upsampled bias field."""
        plugin = GaussianBiasFieldCorrection()

        # Create test data - both arrays same size now
        fullres_data = (
            da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 100
        )  # Original image
        upsampled_bias = (
            da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 2
        )  # Upsampled bias field (same size as fullres)

        result = plugin.highres_func(fullres_data, upsampled_bias)

        # Result should have same shape as full-res data
        assert result.shape == fullres_data.shape

        # Result should be approximately original divided by bias (100/2 = 50)
        result_computed = result.compute()
        expected = 50.0
        assert_array_almost_equal(
            result_computed, np.full_like(result_computed, expected), decimal=1
        )

    def test_highres_func_division_by_zero_protection(self):
        """Test highres_func protects against division by zero."""
        plugin = GaussianBiasFieldCorrection()

        # Test with some zero values in bias field
        fullres_data = da.ones((20, 20), chunks=(10, 10), dtype=np.float32) * 100
        upsampled_bias = da.zeros(
            (20, 20), chunks=(10, 10), dtype=np.float32
        )  # All zeros

        result = plugin.highres_func(fullres_data, upsampled_bias)

        assert result.shape == fullres_data.shape
        # Should not result in inf values
        result_computed = result.compute()
        assert np.all(np.isfinite(result_computed))


class TestZarrNiiScaledProcessingIntegration:
    """Test integration of scaled processing with ZarrNii."""

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_method_plugin_instance(self, nifti_nib):
        """Test apply_scaled_processing method with plugin instance."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=2.0)
        result = znimg.apply_scaled_processing(plugin, downsample_factor=2)

        # Check that we get a new ZarrNii instance
        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_method_plugin_class(self, nifti_nib):
        """Test apply_scaled_processing method with plugin class."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        result = znimg.apply_scaled_processing(
            GaussianBiasFieldCorrection, sigma=1.0, downsample_factor=2
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_n4_plugin_instance(self, nifti_nib):
        """Test apply_scaled_processing method with N4 plugin instance."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = N4BiasFieldCorrection(
            convergence={"iters": [10], "tol": 0.01},
            shrink_factor=2,
        )
        result = znimg.apply_scaled_processing(plugin, downsample_factor=2)

        # Check that we get a new ZarrNii instance
        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_n4_plugin_class(self, nifti_nib):
        """Test apply_scaled_processing method with N4 plugin class."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        result = znimg.apply_scaled_processing(
            N4BiasFieldCorrection,
            convergence={"iters": [5], "tol": 0.01},
            downsample_factor=2,
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_invalid_plugin(self, nifti_nib):
        """Test apply_scaled_processing with invalid plugin."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        with pytest.raises(
            TypeError,
            match="Plugin must have callable 'lowres_func' and 'highres_func' methods",
        ):
            znimg.apply_scaled_processing("not_a_plugin")

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_with_custom_chunks(self, nifti_nib):
        """Test apply_scaled_processing with custom chunk size (spatial dimensions only)."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=1.0)
        # chunk_size now only specifies spatial dimensions (Z, Y, X)
        result = znimg.apply_scaled_processing(
            plugin, downsample_factor=2, chunk_size=(32, 32, 32)
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_custom_zarr_path(self, nifti_nib):
        """Test apply_scaled_processing with a custom upsampled_ome_zarr_path."""
        import os
        import tempfile

        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=1.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = os.path.join(temp_dir, "custom_upsampled.ome.zarr")
            result = znimg.apply_scaled_processing(
                plugin,
                downsample_factor=2,
                upsampled_ome_zarr_path=custom_path,
            )
            assert isinstance(result, ZarrNii)
            assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_method_invalid(self, nifti_nib):
        """Test that an invalid method raises ValueError."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=1.0)
        with pytest.raises(ValueError, match="Unsupported method"):
            znimg.apply_scaled_processing(plugin, method="unknown")

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_map_blocks_plugin_instance(self, nifti_nib):
        """Test apply_scaled_processing with method='map_blocks' and a plugin instance."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=2.0)
        result = znimg.apply_scaled_processing(
            plugin, downsample_factor=2, method="map_blocks"
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_map_blocks_plugin_class(self, nifti_nib):
        """Test apply_scaled_processing with method='map_blocks' and a plugin class."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        result = znimg.apply_scaled_processing(
            GaussianBiasFieldCorrection,
            sigma=1.0,
            downsample_factor=2,
            method="map_blocks",
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_map_blocks_precomputed_lowres(self, nifti_nib):
        """Test apply_scaled_processing map_blocks with a pre-computed lowres ZarrNii."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        # Pre-compute downsampled image
        precomputed_lowres = znimg.downsample(level=1)

        plugin = GaussianBiasFieldCorrection(sigma=2.0)
        result = znimg.apply_scaled_processing(
            plugin,
            method="map_blocks",
            lowres_znimg=precomputed_lowres,
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg.shape

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_map_blocks_5d_data(self):
        """Test apply_scaled_processing map_blocks with 5D data (T, C, Z, Y, X)."""
        data_5d = np.random.rand(1, 1, 20, 20, 20).astype(np.float32) * 100
        dask_data = da.from_array(data_5d, chunks=(1, 1, 10, 10, 10))

        znimg_5d = ZarrNii.from_darr(
            dask_data, spacing=(1.0, 1.0, 1.0), dims=["t", "c", "z", "y", "x"]
        )

        plugin = GaussianBiasFieldCorrection(sigma=1.0)
        result = znimg_5d.apply_scaled_processing(
            plugin, downsample_factor=2, method="map_blocks"
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg_5d.shape
        assert len(result.dims) == 5

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_map_blocks_matches_default(self, nifti_nib):
        """Test that map_blocks and default methods produce consistent results."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        plugin = GaussianBiasFieldCorrection(sigma=2.0)

        result_default = znimg.apply_scaled_processing(
            plugin, downsample_factor=2, method="default"
        )
        result_map_blocks = znimg.apply_scaled_processing(
            plugin, downsample_factor=2, method="map_blocks"
        )

        # Both methods should produce the same shape and numerically close values.
        assert result_default.shape == result_map_blocks.shape
        default_arr = result_default.data.compute()
        map_blocks_arr = result_map_blocks.data.compute()
        assert default_arr.shape == map_blocks_arr.shape
        assert np.all(np.isfinite(map_blocks_arr))
        # The two interpolation approaches use different strategies (dask upsample
        # vs per-block map_coordinates), so results won't be bit-identical, but
        # should agree within a reasonable relative tolerance.
        assert np.allclose(default_arr, map_blocks_arr, rtol=0.1, atol=1e-3)

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_5d_data(self):
        """Test apply_scaled_processing with 5D data (T, C, Z, Y, X)."""
        # Create 5D test data with singleton time and channel dimensions
        data_5d = np.random.rand(1, 1, 20, 20, 20).astype(np.float32) * 100
        dask_data = da.from_array(data_5d, chunks=(1, 1, 10, 10, 10))

        znimg_5d = ZarrNii.from_darr(
            dask_data, spacing=(1.0, 1.0, 1.0), dims=["t", "c", "z", "y", "x"]
        )

        plugin = GaussianBiasFieldCorrection(sigma=1.0)

        # Test with default chunk size (should be spatial only)
        result = znimg_5d.apply_scaled_processing(plugin, downsample_factor=2)

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg_5d.shape
        assert len(result.dims) == 5

    @pytest.mark.usefixtures("cleandir")
    def test_apply_scaled_processing_5d_data_custom_chunks(self):
        """Test apply_scaled_processing with 5D data and custom spatial chunks."""
        # Create 5D test data with singleton time and channel dimensions
        data_5d = np.random.rand(1, 1, 20, 20, 20).astype(np.float32) * 100
        dask_data = da.from_array(data_5d, chunks=(1, 1, 10, 10, 10))

        znimg_5d = ZarrNii.from_darr(
            dask_data, spacing=(1.0, 1.0, 1.0), dims=["t", "c", "z", "y", "x"]
        )

        plugin = GaussianBiasFieldCorrection(sigma=1.0)

        # Test with custom spatial chunk size (only Z, Y, X)
        result = znimg_5d.apply_scaled_processing(
            plugin, downsample_factor=2, chunk_size=(16, 16, 16)
        )

        assert isinstance(result, ZarrNii)
        assert result.shape == znimg_5d.shape
        assert len(result.dims) == 5


class TestInterpLinearSeparable:
    """The map_blocks back-end interpolates one axis at a time; it must match
    scipy.ndimage.map_coordinates(order=1, mode="nearest") on the full grid."""

    @staticmethod
    def _map_coordinates(lowres, axis_coords):
        from scipy.ndimage import map_coordinates

        grids = np.meshgrid(*axis_coords, indexing="ij")
        coords = np.array([g.ravel() for g in grids])
        return map_coordinates(lowres, coords, order=1, mode="nearest").reshape(
            tuple(len(c) for c in axis_coords)
        )

    @pytest.mark.parametrize("factor", [0.5, 1.0, 2.0, 3.7, 32.0])
    def test_matches_map_coordinates(self, factor):
        from zarrnii.core import _interp_linear_separable

        rng = np.random.default_rng(0)
        for _ in range(50):
            lowres_shape = tuple(int(n) for n in rng.integers(1, 10, 3))
            lowres = rng.normal(size=lowres_shape).astype(np.float32)
            axis_coords = []
            for n in lowres_shape:
                # a block anywhere in the fullres image, including past the edge
                fullres = max(1, int(round(n * factor)))
                start = int(rng.integers(0, fullres))
                stop = int(rng.integers(start + 1, fullres + 1))
                axis_coords.append(np.arange(start, stop) / factor)

            result = _interp_linear_separable(lowres, axis_coords)

            assert result.dtype == np.float32
            np.testing.assert_allclose(
                result, self._map_coordinates(lowres, axis_coords), atol=1e-5
            )


class TestScaledProcessingWorkflow:
    """Test complete scaled processing workflows."""

    @pytest.mark.usefixtures("cleandir")
    def test_bias_correction_workflow(self, nifti_nib):
        """Test complete bias field correction workflow."""
        nifti_nib.to_filename("test.nii")
        znimg = ZarrNii.from_nifti("test.nii", axes_order="ZYX")

        # Apply bias field correction
        corrected = znimg.apply_scaled_processing(
            GaussianBiasFieldCorrection(sigma=2.0), downsample_factor=4
        )

        # Check properties are preserved
        assert corrected.axes_order == znimg.axes_order
        assert corrected.orientation == znimg.orientation
        assert corrected.shape == znimg.shape

        # Check that data values are reasonable (not all zeros or infinities)
        corrected_data = corrected.data.compute()
        assert not np.all(corrected_data == 0)
        assert np.all(np.isfinite(corrected_data))

    def test_plugin_repr(self):
        """Test plugin string representation."""
        plugin = GaussianBiasFieldCorrection(sigma=3.0, mode="reflect")
        repr_str = repr(plugin)

        assert "GaussianBiasFieldCorrection" in repr_str
        assert "sigma=3.0" in repr_str
        assert "mode=reflect" in repr_str


class TestN4BiasFieldCorrection:
    """Test the N4BiasFieldCorrection plugin."""

    def test_n4_plugin_import_without_antspyx(self):
        """Test N4BiasFieldCorrection import behavior without antspyx."""
        # This test would need a way to mock the import failure
        # For now, we'll test that the plugin can be imported when antspyx is available
        from zarrnii.plugins.scaled_processing.n4_biasfield import HAS_ANTSPYX

        if HAS_ANTSPYX:
            from zarrnii.plugins.scaled_processing.n4_biasfield import (
                N4BiasFieldCorrection,
            )

            plugin = N4BiasFieldCorrection()
            assert plugin.scaled_processing_plugin_name() == "N4 Bias Field Correction"

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_plugin_initialization(self):
        """Test N4BiasFieldCorrection plugin initialization."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection(
            convergence={"iters": [25], "tol": 0.002},
            shrink_factor=2,
        )

        assert plugin.scaled_processing_plugin_name() == "N4 Bias Field Correction"
        assert (
            "Multi-resolution N4 bias field correction"
            in plugin.scaled_processing_plugin_description()
        )
        assert plugin.convergence == {"iters": [25], "tol": 0.002}
        assert plugin.shrink_factor == 2

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_lowres_func_basic(self):
        """Test the N4 lowres_func with basic input."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection(convergence={"iters": [10], "tol": 0.01})

        # Create test data with intensity variation (simulating bias field)
        test_data = np.ones((20, 20), dtype=np.float32) * 100
        test_data[:, :10] = 50  # Create intensity variation

        result = plugin.lowres_func(test_data)

        # Result should have the same shape
        assert result.shape == test_data.shape
        # Result should be positive (bias field)
        assert np.all(result > 0)
        # Result should be finite
        assert np.all(np.isfinite(result))

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_lowres_func_3d(self):
        """Test the N4 lowres_func with 3D input."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection(convergence={"iters": [5], "tol": 0.01})

        # Create 3D test data
        test_data = np.ones((10, 20, 20), dtype=np.float32) * 100
        test_data[:, :, :10] = 50

        result = plugin.lowres_func(test_data)

        assert result.shape == test_data.shape
        assert np.all(result > 0)
        assert np.all(np.isfinite(result))

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_lowres_func_edge_cases(self):
        """Test N4 lowres_func with edge cases."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection()

        # Test empty array
        with pytest.raises(ValueError, match="Input array is empty"):
            plugin.lowres_func(np.array([]))

        # Test 1D array
        with pytest.raises(ValueError, match="Input array must be at least 2D"):
            plugin.lowres_func(np.array([1, 2, 3]))

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_highres_func_application(self):
        """Test the N4 highres_func with upsampled bias field."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection()

        # Create test data - both arrays same size
        fullres_data = da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 100
        upsampled_bias = da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 2

        result = plugin.highres_func(fullres_data, upsampled_bias)

        # Result should have same shape as full-res data
        assert result.shape == fullres_data.shape

        # Result should be approximately original divided by bias (100/2 = 50)
        result_computed = result.compute()
        expected = 50.0
        assert_array_almost_equal(
            result_computed, np.full_like(result_computed, expected), decimal=1
        )

    @pytest.mark.skipif(not HAS_ANTSPYX, reason="antspyx not available")
    def test_n4_highres_func_division_by_zero_protection(self):
        """Test N4 highres_func protects against division by zero."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import N4BiasFieldCorrection

        plugin = N4BiasFieldCorrection()

        # Test with some zero values in bias field
        fullres_data = da.ones((20, 20), chunks=(10, 10), dtype=np.float32) * 100
        upsampled_bias = da.zeros((20, 20), chunks=(10, 10), dtype=np.float32)

        result = plugin.highres_func(fullres_data, upsampled_bias)

        assert result.shape == fullres_data.shape
        # Should not result in inf values
        result_computed = result.compute()
        assert np.all(np.isfinite(result_computed))

    def test_n4_plugin_repr(self):
        """Test N4 plugin string representation."""
        from zarrnii.plugins.scaled_processing.n4_biasfield import HAS_ANTSPYX

        if HAS_ANTSPYX:
            from zarrnii.plugins.scaled_processing.n4_biasfield import (
                N4BiasFieldCorrection,
            )

            plugin = N4BiasFieldCorrection(
                convergence={"iters": [30], "tol": 0.005},
                shrink_factor=3,
            )
            repr_str = repr(plugin)

            assert "N4BiasFieldCorrection" in repr_str
            assert "shrink_factor=3" in repr_str


class TestSegmentationCleaner:
    """Test the SegmentationCleaner plugin."""

    def test_segmentation_cleaner_plugin_initialization(self):
        """Test SegmentationCleaner plugin initialization."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(
            mask_threshold=60, max_extent=0.2, exclusion_threshold=40
        )

        assert plugin.scaled_processing_plugin_name() == "Segmentation Cleaner"
        assert (
            "Multi-resolution segmentation cleaning"
            in plugin.scaled_processing_plugin_description()
        )
        assert plugin.mask_threshold == 60
        assert plugin.max_extent == 0.2
        assert plugin.exclusion_threshold == 40

    def test_lowres_func_basic(self):
        """Test the lowres_func with basic segmentation input."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(mask_threshold=50, max_extent=0.15)

        # Create test data: one LARGE object with low extent (sparse coverage)
        # and one compact object with high extent
        test_data = np.zeros((100, 100), dtype=np.float32)

        # Create a large sparse object with low extent
        # Draw a thin boundary box - bounding box 40x40=1600, but only ~160 pixels
        # extent ~ 0.1
        for i in range(20, 60):
            test_data[i, 20] = 100  # Left edge
            test_data[i, 59] = 100  # Right edge
        for j in range(20, 60):
            test_data[20, j] = 100  # Top edge
            test_data[59, j] = 100  # Bottom edge

        # Create a compact object (extent = 1.0, should NOT be excluded)
        test_data[70:80, 70:80] = 100  # 10x10 solid block

        result = plugin.lowres_func(test_data)

        # Result should have the same shape
        assert result.shape == test_data.shape
        # Result should be uint8
        assert result.dtype == np.uint8
        # Result should only contain 0 or 100
        assert np.all(np.isin(result, [0, 100]))
        # The sparse object should be marked for exclusion
        assert np.any(result > 0)

    def test_lowres_func_3d(self):
        """Test the lowres_func with 3D segmentation input."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(mask_threshold=50, max_extent=0.15)

        # Create 3D test data with a large sparse object
        test_data = np.zeros((30, 40, 40), dtype=np.float32)

        # Draw hollow 3D box
        for i in range(10, 25):
            test_data[i, 10, 10] = 100
            test_data[i, 10, 30] = 100
            test_data[i, 30, 10] = 100
            test_data[i, 30, 30] = 100
        for j in range(10, 31):
            test_data[10, j, 10] = 100
            test_data[10, j, 30] = 100
            test_data[25, j, 10] = 100
            test_data[25, j, 30] = 100
        for k in range(10, 31):
            test_data[10, 10, k] = 100
            test_data[10, 30, k] = 100
            test_data[25, 10, k] = 100
            test_data[25, 30, k] = 100

        result = plugin.lowres_func(test_data)

        assert result.shape == test_data.shape
        assert result.dtype == np.uint8
        assert np.all(np.isin(result, [0, 100]))

    def test_lowres_func_4d(self):
        """Test the lowres_func with 4D (batched) segmentation input."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(mask_threshold=50, max_extent=0.15)

        # Create 4D test data (e.g., channel dimension + 3D spatial)
        test_data = np.zeros((2, 30, 40, 40), dtype=np.float32)

        # Add sparse object to first channel - hollow box with many edges
        # Large bounding box but sparse coverage (low extent)
        for i in range(10, 25):
            for j in [10, 30]:
                for k in [10, 30]:
                    test_data[0, i, j, k] = 100
        for j in range(10, 31):
            for i in [10, 25]:
                for k in [10, 30]:
                    test_data[0, i, j, k] = 100
        for k in range(10, 31):
            for i in [10, 25]:
                for j in [10, 30]:
                    test_data[0, i, j, k] = 100

        # Add compact object to second channel
        test_data[1, 15:20, 15:20, 15:20] = 100

        result = plugin.lowres_func(test_data)

        assert result.shape == test_data.shape
        assert result.dtype == np.uint8
        assert np.all(np.isin(result, [0, 100]))
        # Second channel should have no exclusions (compact object)
        assert np.all(result[1] == 0)

    def test_lowres_func_edge_cases(self):
        """Test lowres_func with edge cases."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner()

        # Test empty array
        with pytest.raises(ValueError, match="Input array is empty"):
            plugin.lowres_func(np.array([]))

        # Test 1D array
        with pytest.raises(ValueError, match="Input array must be at least 2D"):
            plugin.lowres_func(np.array([1, 2, 3]))

    def test_highres_func_application(self):
        """Test the highres_func with upsampled exclusion mask."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(exclusion_threshold=50)

        # Create full-resolution segmentation data
        fullres_data = da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 100

        # Create upsampled exclusion mask
        # Mark some regions for exclusion (value 100)
        upsampled_mask = da.zeros((40, 40), chunks=(20, 20), dtype=np.uint8)
        upsampled_mask = da.where(
            (da.arange(40).reshape(-1, 1) < 20) & (da.arange(40).reshape(1, -1) < 20),
            100,
            0,
        )

        result = plugin.highres_func(fullres_data, upsampled_mask)

        # Result should have same shape as full-res data
        assert result.shape == fullres_data.shape

        # Check that excluded regions are zeroed
        result_computed = result.compute()
        # Top-left quadrant should be zero (excluded)
        assert np.all(result_computed[:20, :20] == 0)
        # Other regions should remain at 100
        assert np.all(result_computed[20:, :] == 100)
        assert np.all(result_computed[:, 20:] == 100)

    def test_highres_func_threshold_boundary(self):
        """Test highres_func threshold behavior."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(exclusion_threshold=50)

        # Create full-resolution data
        fullres_data = da.ones((20, 20), chunks=(10, 10), dtype=np.float32) * 100

        # Create exclusion mask with values at threshold boundary
        upsampled_mask = da.full((20, 20), 49, chunks=(10, 10), dtype=np.uint8)
        upsampled_mask = da.where(
            da.arange(20).reshape(-1, 1) < 10, 50, upsampled_mask
        )  # Set half to exactly 50

        result = plugin.highres_func(fullres_data, upsampled_mask)
        result_computed = result.compute()

        # Values >= 50 should be excluded (zeroed)
        assert np.all(result_computed[:10, :] == 0)
        # Values < 50 should be preserved
        assert np.all(result_computed[10:, :] == 100)

    def test_segmentation_cleaner_integration(self):
        """Test complete segmentation cleaning workflow."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        # Create synthetic segmentation with large sparse artifact
        test_data = np.zeros((100, 100), dtype=np.float32)

        # Add compact objects (high extent, should be kept)
        test_data[10:20, 10:20] = 100  # Solid 10x10 block
        test_data[30:40, 30:40] = 100  # Another solid block

        # Add large sparse artifact (low extent ~0.1, should be removed)
        # Draw hollow rectangle - large bounding box but sparse coverage
        for i in range(50, 90):
            test_data[i, 50] = 100  # Left edge
            test_data[i, 89] = 100  # Right edge
        for j in range(50, 90):
            test_data[50, j] = 100  # Top edge
            test_data[89, j] = 100  # Bottom edge

        plugin = SegmentationCleaner(mask_threshold=50, max_extent=0.15)

        # Test lowres function
        lowres_result = plugin.lowres_func(test_data)
        assert lowres_result.shape == test_data.shape
        # Should have some exclusion mask
        assert np.any(lowres_result > 0)

        # Test highres function
        fullres_data = da.from_array(test_data, chunks=(50, 50))
        upsampled_mask = da.from_array(lowres_result, chunks=(50, 50))

        highres_result = plugin.highres_func(fullres_data, upsampled_mask)
        cleaned = highres_result.compute()

        # Verify that data was cleaned
        assert cleaned.shape == test_data.shape
        # Some regions should have been zeroed out
        assert np.sum(cleaned == 0) > np.sum(test_data == 0)

    def test_plugin_repr(self):
        """Test plugin string representation."""
        from zarrnii.plugins.scaled_processing.segmentation_cleaner import (
            SegmentationCleaner,
        )

        plugin = SegmentationCleaner(
            mask_threshold=60, max_extent=0.2, exclusion_threshold=40
        )
        repr_str = repr(plugin)

        assert "SegmentationCleaner" in repr_str
        assert "mask_threshold=60" in repr_str
        assert "max_extent=0.2" in repr_str
        assert "exclusion_threshold=40" in repr_str


class TestN4BiasFieldApply:
    """Test the N4BiasFieldApply plugin."""

    def test_plugin_import(self):
        """Test that N4BiasFieldApply can be imported without antspyx."""
        from zarrnii.plugins.scaled_processing.n4_biasfield_apply import (
            N4BiasFieldApply,
        )

        plugin = N4BiasFieldApply()
        assert plugin.scaled_processing_plugin_name() == "N4 Bias Field Apply"

    def test_plugin_available_in_plugins_namespace(self):
        """Test that N4BiasFieldApply is available from zarrnii.plugins."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()
        assert plugin.scaled_processing_plugin_name() == "N4 Bias Field Apply"

    def test_plugin_description(self):
        """Test that the plugin description mentions key concepts."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()
        desc = plugin.scaled_processing_plugin_description()
        assert "pre-computed" in desc.lower()
        assert "ANTsPy" in desc or "antspy" in desc.lower()

    def test_repr(self):
        """Test string representation."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()
        assert "N4BiasFieldApply" in repr(plugin)
        assert "log_space=False" in repr(plugin)

    def test_repr_log_space(self):
        """Test string representation with log_space enabled."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply(log_space=True, log_offset=1e-4)
        r = repr(plugin)
        assert "log_space=True" in r
        assert "log_offset=0.0001" in r

    def test_lowres_func_passthrough(self):
        """Test that lowres_func returns the input unchanged (float cast)."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        test_data = np.ones((10, 20, 20), dtype=np.float32) * 2.5
        result = plugin.lowres_func(test_data)

        assert result.shape == test_data.shape
        assert_array_almost_equal(result, test_data)

    def test_lowres_func_integer_cast(self):
        """Test that lowres_func casts integer arrays to float32."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        test_data = np.ones((10, 20, 20), dtype=np.uint16) * 100
        result = plugin.lowres_func(test_data)

        assert result.dtype.kind == "f"
        assert result.shape == test_data.shape

    def test_lowres_func_clamps_zero(self):
        """Test that lowres_func clamps zero values to avoid later division by zero."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        test_data = np.zeros((5, 5, 5), dtype=np.float32)
        result = plugin.lowres_func(test_data)

        assert np.all(result > 0)
        assert np.all(np.isfinite(result))

    def test_lowres_func_empty_array_raises(self):
        """Test that lowres_func raises on empty input."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        with pytest.raises(ValueError, match="Input array is empty"):
            plugin.lowres_func(np.array([]))

    def test_lowres_func_1d_raises(self):
        """Test that lowres_func raises on 1-D input."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        with pytest.raises(ValueError, match="at least 2D"):
            plugin.lowres_func(np.array([1.0, 2.0, 3.0]))

    def test_highres_func_divides(self):
        """Test that highres_func divides fullres by the bias field."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        fullres = da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 100
        bias = da.ones((40, 40), chunks=(20, 20), dtype=np.float32) * 2

        result = plugin.highres_func(fullres, bias).compute()

        assert_array_almost_equal(result, np.full_like(result, 50.0), decimal=1)

    def test_highres_func_zero_bias_field(self):
        """Test that highres_func handles a zero bias field without inf values."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        fullres = da.ones((20, 20), chunks=(10, 10), dtype=np.float32) * 100
        bias = da.zeros((20, 20), chunks=(10, 10), dtype=np.float32)

        result = plugin.highres_func(fullres, bias).compute()

        assert result.shape == fullres.shape
        assert np.all(np.isfinite(result))

    def test_highres_func_numpy_arrays(self):
        """Test that highres_func works with plain NumPy arrays (map_blocks path)."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()

        fullres = np.ones((20, 20, 20), dtype=np.float32) * 60
        bias = np.ones((20, 20, 20), dtype=np.float32) * 3

        result = plugin.highres_func(fullres, bias)

        assert_array_almost_equal(result, np.full_like(result, 20.0), decimal=1)

    # ------------------------------------------------------------------
    # log-space tests
    # ------------------------------------------------------------------

    def test_log_offset_must_be_positive(self):
        """Test that a non-positive log_offset raises ValueError."""
        from zarrnii.plugins import N4BiasFieldApply

        # Validation fires regardless of log_space
        for log_space in (True, False):
            with pytest.raises(
                ValueError, match="log_offset must be strictly positive"
            ):
                N4BiasFieldApply(log_space=log_space, log_offset=0.0)

            with pytest.raises(
                ValueError, match="log_offset must be strictly positive"
            ):
                N4BiasFieldApply(log_space=log_space, log_offset=-1e-6)

    def test_lowres_func_log_space_transforms(self):
        """Test that lowres_func log-transforms the field when log_space=True."""
        from zarrnii.plugins import N4BiasFieldApply

        log_offset = 1e-6
        plugin = N4BiasFieldApply(log_space=True, log_offset=log_offset)

        bias = np.array([[2.0, 4.0], [8.0, 16.0]], dtype=np.float32)
        result = plugin.lowres_func(bias)

        expected = np.log(bias + log_offset)
        assert_array_almost_equal(result, expected, decimal=5)

    def test_lowres_func_log_space_zero_input(self):
        """Test that lowres_func with log_space handles zero values safely."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply(log_space=True, log_offset=1e-6)

        bias = np.zeros((5, 5), dtype=np.float32)
        result = plugin.lowres_func(bias)

        assert np.all(np.isfinite(result))

    def test_highres_func_log_space_roundtrip(self):
        """Test that log_space lowres→highres is a roundtrip through exp."""
        from zarrnii.plugins import N4BiasFieldApply

        log_offset = 1e-6
        plugin = N4BiasFieldApply(log_space=True, log_offset=log_offset)

        # Bias field value of 2.0 → lowres_func produces log(2+offset)
        # highres_func should divide fullres by exp(log(2+offset)) ≈ 2
        bias_value = 2.0
        log_bias = np.log(np.array([[bias_value]], dtype=np.float32) + log_offset)

        fullres = np.ones((1, 1), dtype=np.float32) * 100.0
        result = plugin.highres_func(fullres, log_bias)

        # exp(log(2 + offset)) ≈ 2, so result ≈ 100/2 = 50
        assert_array_almost_equal(result, np.full_like(result, 50.0), decimal=1)

    def test_highres_func_log_space_dask(self):
        """Test that log_space highres_func works with dask arrays."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply(log_space=True)

        # Simulate upsampled log-bias with value log(4) everywhere
        log_bias = da.full((20, 20), np.log(4.0), chunks=(10, 10), dtype=np.float32)
        fullres = da.ones((20, 20), chunks=(10, 10), dtype=np.float32) * 100

        result = plugin.highres_func(fullres, log_bias).compute()

        # fullres / exp(log(4)) = 100 / 4 = 25
        assert_array_almost_equal(result, np.full_like(result, 25.0), decimal=1)

    def test_lowres_func_log_space_integer_cast(self):
        """Test that lowres_func casts integer arrays before log-transforming."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply(log_space=True)

        bias = np.ones((5, 5), dtype=np.uint16) * 10
        result = plugin.lowres_func(bias)

        assert result.dtype.kind == "f"
        assert np.all(np.isfinite(result))

    def test_description_mentions_log_space(self):
        """Test that description notes log-space mode when enabled."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply(log_space=True)
        desc = plugin.scaled_processing_plugin_description()
        assert "log" in desc.lower()

    def test_highres_func_mask_zeros_outside_mask(self):
        """Test that optional mask constrains correction to masked regions."""
        from zarrnii.plugins import N4BiasFieldApply

        plugin = N4BiasFieldApply()
        fullres = np.full((8, 8), 100.0, dtype=np.float32)
        bias = np.full((8, 8), 2.0, dtype=np.float32)
        mask = np.zeros((8, 8), dtype=np.float32)
        mask[:, :4] = 1.0

        result = plugin.highres_func(fullres, bias, upsampled_lowres_mask=mask)

        assert np.allclose(result[:, :4], 50.0)
        assert np.allclose(result[:, 4:], 0.0)

    def test_apply_scaled_processing_map_blocks_n4_apply_with_lowres_mask(self):
        """Test that map_blocks path respects lowres_mask for N4BiasFieldApply."""
        from zarrnii.plugins import N4BiasFieldApply

        fullres_data = np.full((1, 16, 16, 16), 100.0, dtype=np.float32)
        lowres_bias = np.full((1, 8, 8, 8), 2.0, dtype=np.float32)
        lowres_mask = np.zeros((1, 8, 8, 8), dtype=np.float32)
        lowres_mask[:, :, :, :4] = 1.0

        znimg = ZarrNii.from_darr(
            da.from_array(fullres_data, chunks=(1, 8, 8, 8)),
            spacing=(1.0, 1.0, 1.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_znimg = ZarrNii.from_darr(
            da.from_array(lowres_bias, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_mask_znimg = ZarrNii.from_darr(
            da.from_array(lowres_mask, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )

        corrected = znimg.apply_scaled_processing(
            N4BiasFieldApply(),
            method="map_blocks",
            lowres_znimg=lowres_znimg,
            lowres_mask=lowres_mask_znimg,
        )
        corrected_data = corrected.data.compute()

        assert np.all(np.isfinite(corrected_data))
        # Left side should be corrected toward 100/2=50 (allowing interpolation blend).
        assert np.all(corrected_data[:, :, :, :6] < 60.0)
        # Right side should be zeroed outside the mask.
        assert np.allclose(corrected_data[:, :, :, 10:], 0.0)

    def test_apply_scaled_processing_map_blocks_lowres_mask_shape_mismatch(self):
        """Test that lowres_mask shape mismatch raises ValueError."""
        from zarrnii.plugins import N4BiasFieldApply

        fullres_data = np.full((1, 16, 16, 16), 100.0, dtype=np.float32)
        lowres_bias = np.full((1, 8, 8, 8), 2.0, dtype=np.float32)
        bad_lowres_mask = np.ones((1, 7, 8, 8), dtype=np.float32)

        znimg = ZarrNii.from_darr(
            da.from_array(fullres_data, chunks=(1, 8, 8, 8)),
            spacing=(1.0, 1.0, 1.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_znimg = ZarrNii.from_darr(
            da.from_array(lowres_bias, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_mask_znimg = ZarrNii.from_darr(
            da.from_array(bad_lowres_mask, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )

        with pytest.raises(ValueError, match="lowres_mask shape must match"):
            znimg.apply_scaled_processing(
                N4BiasFieldApply(),
                method="map_blocks",
                lowres_znimg=lowres_znimg,
                lowres_mask=lowres_mask_znimg,
            )

    def test_apply_scaled_processing_default_n4_apply_with_lowres_mask(self):
        """Test that default path respects lowres_mask for N4BiasFieldApply."""
        from zarrnii.plugins import N4BiasFieldApply

        fullres_data = np.full((1, 16, 16, 16), 100.0, dtype=np.float32)
        lowres_mask = np.zeros((1, 8, 8, 8), dtype=np.float32)
        lowres_mask[:, :, :, :4] = 1.0

        znimg = ZarrNii.from_darr(
            da.from_array(fullres_data, chunks=(1, 8, 8, 8)),
            spacing=(1.0, 1.0, 1.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_mask_znimg = ZarrNii.from_darr(
            da.from_array(lowres_mask, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )

        corrected = znimg.apply_scaled_processing(
            N4BiasFieldApply(),
            method="default",
            downsample_factor=2,
            lowres_mask=lowres_mask_znimg,
        )
        corrected_data = corrected.data.compute()

        # Masked side should be corrected near 100/100=1, unmasked side is zero.
        assert np.all(corrected_data[:, :, :, :6] < 5.0)
        assert np.allclose(corrected_data[:, :, :, 10:], 0.0)

    def test_map_blocks_dtype_probe_with_mask_aware_highres_func(self):
        """Test dtype probing when plugin highres_func requires mask argument."""

        class MaskAwareDtypePlugin:
            @hookimpl
            def lowres_func(self, lowres_array):
                return np.ones_like(lowres_array, dtype=np.float32)

            @hookimpl
            def highres_func(
                self, fullres_array, upsampled_output, upsampled_lowres_mask
            ):
                return (np.zeros_like(fullres_array) + upsampled_lowres_mask).astype(
                    np.float64
                )

            @hookimpl
            def scaled_processing_plugin_name(self):
                return "MaskAwareDtypePlugin"

            @hookimpl
            def scaled_processing_plugin_description(self):
                return "Test plugin for mask-aware dtype probing"

        fullres_data = np.full((1, 16, 16, 16), 7.0, dtype=np.float32)
        lowres_data = np.ones((1, 8, 8, 8), dtype=np.float32)
        lowres_mask = np.ones((1, 8, 8, 8), dtype=np.float32)

        znimg = ZarrNii.from_darr(
            da.from_array(fullres_data, chunks=(1, 8, 8, 8)),
            spacing=(1.0, 1.0, 1.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_znimg = ZarrNii.from_darr(
            da.from_array(lowres_data, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )
        lowres_mask_znimg = ZarrNii.from_darr(
            da.from_array(lowres_mask, chunks=(1, 4, 4, 4)),
            spacing=(2.0, 2.0, 2.0),
            dims=["c", "z", "y", "x"],
        )

        result = znimg.apply_scaled_processing(
            MaskAwareDtypePlugin(),
            method="map_blocks",
            lowres_znimg=lowres_znimg,
            lowres_mask=lowres_mask_znimg,
        )

        assert result.data.dtype == np.float64
        assert np.all(np.isfinite(result.data.compute()))


class _ReturnField:
    """Returns the upsampled lowres image itself, to test where it lands."""

    @hookimpl
    def lowres_func(self, lowres_array):
        return lowres_array

    @hookimpl
    def highres_func(self, fullres_array, upsampled_output):
        return upsampled_output


class _ReturnMask(_ReturnField):
    """Returns the upsampled lowres mask."""

    @hookimpl
    def highres_func(self, fullres_array, upsampled_output, upsampled_lowres_mask):
        return upsampled_lowres_mask


class TestMapBlocksAlignment:
    """The lowres field must land where its voxels came from (issue #292).

    Linear interpolation of the block means of a linear ramp gives back the
    ramp, except within half a lowres voxel of the ends.
    """

    @staticmethod
    def _ramp(shape, chunks=(16, 16, 16), spacing=(1.0, 1.0, 1.0)):
        z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
        data = (100 + 1.0 * z + 2.0 * y + 3.0 * x).astype(np.float32)[None]
        return ZarrNii.from_darr(
            da.from_array(data, chunks=(1, *chunks)),
            axes_order="ZYX",
            spacing=spacing,
        )

    @staticmethod
    def _assert_recovers_ramp(znimg, field, factors):
        """Check *field* wherever it is interpolated, not extrapolated."""
        inner = [slice(None)]
        for n, f in zip(znimg.shape[1:], factors):
            inner.append(slice(f // 2, (n // f) * f - f // 2))
        inner = tuple(inner)
        assert field[inner].size > 0
        np.testing.assert_allclose(field[inner], znimg.data.compute()[inner], rtol=1e-5)

    @pytest.mark.parametrize("precomputed", [True, False])
    def test_recovers_ramp(self, precomputed):
        znimg = self._ramp((64, 48, 32))
        lowres = {"lowres_znimg": znimg.downsample(factors=8)} if precomputed else {}
        result = znimg.apply_scaled_processing(
            _ReturnField(), downsample_factor=8, method="map_blocks", **lowres
        )
        self._assert_recovers_ramp(znimg, result.data.compute(), (8, 8, 8))

    @pytest.mark.parametrize(
        "shape, factors",
        [
            ((71, 53, 39), (8, 8, 8)),  # partial blocks dropped: 8.9, 8.8, 9.75
            ((32, 48, 64), (2, 4, 8)),  # different per axis
            ((33, 51, 71), (1, 4, 8)),  # both, one axis not downsampled
        ],
    )
    def test_recovers_ramp_per_axis_factors(self, shape, factors):
        znimg = self._ramp(shape, spacing=(0.00275, 0.001625, 0.001625))
        result = znimg.apply_scaled_processing(
            _ReturnField(),
            method="map_blocks",
            lowres_znimg=znimg.downsample(factors=list(factors)),
        )
        self._assert_recovers_ramp(znimg, result.data.compute(), factors)

    def test_factor_from_spacing(self):
        from zarrnii.core import _lowres_axis_factor

        # sizes and spacings of real level 1 and level 6 images; a NIfTI
        # lowres image has float32 spacings
        for size, lowres_size, spacing in [
            (1290, 40, 0.0055),
            (1206, 37, 0.0055),
            (4999, 156, 0.00325),
        ]:
            factor = _lowres_axis_factor(
                "z", size, lowres_size, spacing, float(np.float32(spacing * 32))
            )
            assert factor == pytest.approx(32, rel=1e-6)

    @pytest.mark.parametrize("lowres_spacing", [None, 1.0])
    def test_factor_falls_back_to_sizes(self, lowres_spacing):
        from zarrnii.core import _lowres_axis_factor

        with pytest.warns(UserWarning, match="do not match the image sizes"):
            assert _lowres_axis_factor("z", 64, 8, 1.0, lowres_spacing) == 8

    def test_independent_of_chunking(self):
        results = []
        for chunks in [(64, 48, 32), (16, 16, 16), (7, 11, 5)]:
            znimg = self._ramp((64, 48, 32), chunks=chunks)
            result = znimg.apply_scaled_processing(
                _ReturnField(),
                method="map_blocks",
                lowres_znimg=znimg.downsample(factors=8),
            )
            results.append(result.data.compute())
        np.testing.assert_allclose(results[1], results[0], rtol=1e-6)
        np.testing.assert_allclose(results[2], results[0], rtol=1e-6)

    def test_mask_edge(self):
        """The upsampled mask crosses 0.5 at the edge of the masked blocks."""
        znimg = self._ramp((16, 16, 32))
        lowres = znimg.downsample(factors=4)
        mask = np.zeros(lowres.shape, dtype=np.float32)
        mask[..., :4] = 1.0  # fullres x < 16
        lowres_mask = lowres.copy()
        lowres_mask.data = da.from_array(mask)

        result = znimg.apply_scaled_processing(
            _ReturnMask(),
            method="map_blocks",
            lowres_znimg=lowres,
            lowres_mask=lowres_mask,
        ).data.compute()

        profile = np.ones(32, dtype=np.float32)
        profile[14:18] = [0.875, 0.625, 0.375, 0.125]
        profile[18:] = 0.0
        np.testing.assert_allclose(
            result, np.broadcast_to(profile, result.shape), atol=1e-6
        )

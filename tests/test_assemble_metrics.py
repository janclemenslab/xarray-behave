import numpy as np
import xarray as xr

from xarray_behave import assemble_metrics


def test_tracking_metrics_preserve_distance_between_two_moving_flies():
    time = np.arange(20)
    positions = np.zeros((len(time), 2, 2, 2))
    positions[..., 1] = time[:, None, None]
    positions[:, 1, :, 0] = 3
    positions[:, :, 1, 1] += 1
    ds = xr.Dataset(
        {"body_positions": (("time", "flies", "bodyparts", "coords"), positions,
                            {"sampling_rate_Hz": 25, "video_fps": 25})},
        coords={"bodyparts": ["center", "head"], "time": time / 25, "nearest_frame": ("time", time)},
    )
    features = assemble_metrics(ds, smooth_positions=False)
    np.testing.assert_allclose(features.rel_features.sel(relative_features="distance")[:, 0, 1], 3)
    np.testing.assert_allclose(features.abs_features.sel(absolute_features="velocity_magnitude"), 1)

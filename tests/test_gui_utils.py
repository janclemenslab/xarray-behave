import numpy as np
import pytest

from xarray_behave.gui import utils


def test_make_colors_returns_rgb_uint8_rows():
    colors = utils.make_colors(3)

    assert colors.shape == (3, 3)
    assert colors.dtype == np.uint8


def test_fast_image_widget_displays_rgb_frames_with_row_padding(qtbot):
    widget = utils.FastImageWidget(useOpenGL=False)
    qtbot.addWidget(widget)
    frame = np.zeros((2, 4, 3), dtype=np.uint8)[:, :3]
    frame[1, 0] = (17, 81, 233)

    widget.setImage(frame)

    image = widget.pixmapItem.pixmap().toImage()
    assert (image.width(), image.height()) == (3, 2)
    assert image.pixelColor(0, 1).getRgb()[:3] == (17, 81, 233)


def test_old_colormap_setting_uses_bundled_default():
    from types import SimpleNamespace
    from xarray_behave.gui.app import PSV

    window = SimpleNamespace()
    PSV.spec_colormap.fset(window, "bone")
    assert PSV.spec_colormap.fget(window) == "turbo"


@pytest.mark.parametrize("sample_index, expected", [(0, 0), (1, 0), (2, 1), (3, 2)])
def test_tracking_index_is_a_scalar_for_the_nearest_time(sample_index, expected):
    from types import SimpleNamespace
    import xarray as xr
    from xarray_behave.gui.app import PSV

    ds = xr.Dataset(coords={"sampletime": [0.0, 0.2, 0.7, 1.1], "time": [0.0, 0.5, 1.0]})
    window = SimpleNamespace(ds=ds, t0=sample_index, _sample_seconds=lambda sample: float(ds.sampletime.data[int(sample)]))

    index = PSV.index_other.fget(window)

    assert isinstance(index, int)
    assert index == expected


@pytest.mark.parametrize("times", [[10.0], [10.0, 10.001, 10.002], [10.0, 10.002, 10.009, 10.012], [10.0, 10.002, 10.002, 10.01]])
def test_audio_timestamp_conversion_matches_interpolation(times):
    from types import SimpleNamespace
    from xarray_behave.gui.app import PSV

    times = np.asarray(times)
    window = SimpleNamespace(_audio_time_values=lambda: times, fs_song=1000)
    indices = np.arange(len(times))
    for sample in [-1, 0, 0.25, 1, 1.5, len(times) - 1, len(times) + 1]:
        assert PSV._sample_seconds(window, sample) == pytest.approx(np.interp(sample, indices, times))
    for seconds in [9.0, 10.0, 10.001, 10.002, 10.005, times[-1], 11.0]:
        assert PSV._seconds_sample(window, seconds) == pytest.approx(np.interp(seconds, times, indices))


def test_audio_timestamp_conversion_without_coordinates():
    from types import SimpleNamespace
    from xarray_behave.gui.app import PSV

    window = SimpleNamespace(_audio_time_values=lambda: np.array([]), fs_song=1000)
    assert PSV._sample_seconds(window, 1.5) == 0.0015
    assert PSV._seconds_sample(window, 0.0015) == 1.5

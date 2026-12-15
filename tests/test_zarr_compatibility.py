from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import xarray as xr
import xarray_behave as xb
from xarray_behave import _dataset_service
from xarray_behave.io.poses import DeepPoseKit


FIXTURES = Path(__file__).parent / "fixtures" / "zarr2"


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "recording.zarr"
    ds = xr.Dataset(
        {"song_raw": (("sampletime", "channels"), np.arange(12, dtype=np.float32).reshape(6, 2)),
         "song_events": (("time", "event_types"), [[1, 0], [0, 0], [0, 1]])},
        coords={"event_types": ["pulse", "sine"], "channels": [0, 1]},
    )
    ds.song_events.attrs["event_times"] = {"pulse": [0.0]}
    xb.save(path, ds)
    assert "event_times" in ds.song_events.attrs
    return path


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("use_temp", [False, True])
def test_load_recording(recording, lazy, use_temp):
    with xb.load(recording, lazy=lazy, use_temp=use_temp) as ds:
        assert list(ds.event_types.values) == ["pulse", "sine"]
        assert (ds.song_raw.chunks is not None) == lazy
        np.testing.assert_array_equal(ds.song_raw.values, np.arange(12, dtype=np.float32).reshape(6, 2))
        np.testing.assert_array_equal(ds.song_events.values, [[1, 0], [0, 0], [0, 1]])


def test_gui_can_read_and_overwrite_an_open_archive(recording):
    samples = np.arange(12, dtype=np.float32).reshape(6, 2)
    with _dataset_service.load_from_zarr(str(recording), {"lazy": True}) as opened:
        assert opened.song_raw.chunks is not None
        np.testing.assert_array_equal(opened.song_raw.values, samples)
        updated = opened.isel(channels=[0])
        updated = updated.assign(song_raw=updated.song_raw + 100)
        xb.save(recording, updated)
        with xb.load(recording) as saved:
            np.testing.assert_array_equal(saved.song_raw.values, samples[:, :1] + 100)
        np.testing.assert_array_equal(opened.song_raw.values, samples)

    with ZipFile(recording) as archive:
        names = archive.namelist()
        assert "zarr.json" in names
        assert len(names) == len(set(names))


def test_import_deepposekit_from_zarr2_archive():
    ego, allo, body_parts, first, last = DeepPoseKit(str(FIXTURES / "recording_poses_dpk.zarr")).load()
    assert (first, last) == (0, 3)
    assert list(body_parts.values) == ["head", "thorax"]
    np.testing.assert_array_equal(ego.sel(poseparts="thorax").values, np.zeros((3, 1, 2)))
    np.testing.assert_array_equal(allo.values[0, 0], [[29, 40], [30, 40]])

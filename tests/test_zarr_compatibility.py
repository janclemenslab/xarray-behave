from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import numpy as np
import pytest
import xarray as xr
import xarray_behave as xb
from xarray_behave import _dataset_service
from xarray_behave.io.poses import DeepPoseKit


FIXTURES = Path(__file__).parent / "fixtures" / "zarr2"


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("use_temp", [False, True])
def test_load_zarr2_recording(lazy, use_temp):
    with xb.load(FIXTURES / "recording.zarr", lazy=lazy, use_temp=use_temp) as ds:
        assert ds.attrs["datename"] == "legacy_recording"
        assert list(ds.event_types.values) == ["pulse", "sine"]
        assert (ds.song_raw.chunks is not None) == lazy
        np.testing.assert_array_equal(ds.song_raw.values, np.arange(12, dtype=np.float32).reshape(6, 2))
        np.testing.assert_array_equal(ds.song_events.values, [[1, 0], [0, 0], [0, 1]])


def test_gui_can_read_and_overwrite_an_open_zarr2_archive(tmp_path):
    recording = tmp_path / "recording.zarr"
    copyfile(FIXTURES / "recording.zarr", recording)

    with _dataset_service.load_from_zarr(str(recording), {"lazy": True}) as opened:
        assert opened.song_raw.chunks is not None
        updated = opened.isel(channels=[0])
        updated = updated.assign(song_raw=updated.song_raw + 100)
        xb.save(recording, updated)
        with xb.load(recording) as saved:
            xr.testing.assert_equal(saved.song_raw, updated.song_raw)
        assert opened.song_raw.isel(sampletime=0, channels=0).compute().item() == 0

    with ZipFile(recording) as archive:
        names = archive.namelist()
        assert ".zgroup" in names
        assert "channels/0" in names
        assert len(names) == len(set(names))


def test_import_deepposekit_from_zarr2_archive():
    ego, allo, body_parts, first, last = DeepPoseKit(str(FIXTURES / "recording_poses_dpk.zarr")).load()
    assert (first, last) == (0, 3)
    assert list(body_parts.values) == ["head", "thorax"]
    np.testing.assert_array_equal(ego.sel(poseparts="thorax").values, np.zeros((3, 1, 2)))
    np.testing.assert_array_equal(allo.values[0, 0], [[29, 40], [30, 40]])

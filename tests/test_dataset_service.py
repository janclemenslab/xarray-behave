import av
import dask.array as da
import h5py
import numpy as np
import pytest
import scipy.signal as signal
import xarray as xr

from xarray_behave import _dataset_service as dataset_service, annot
from xarray_behave._audio_filter import bandpass_audio, filtered_blocks
from xarray_behave.gui import project


@pytest.mark.parametrize("open_folder", [True, False])
def test_daq_bandpass_reads_only_requested_blocks_and_reuses_channels(tmp_path, monkeypatch, open_folder):
    folder = tmp_path / "dat" / "recording"
    folder.mkdir(parents=True)
    path = folder / "recording_daq.h5"
    rate = 1000
    raw = np.random.default_rng(17).normal(size=(100_007, 4))
    with h5py.File(path, "w") as file:
        file["samples"] = raw
        file["song_channels"] = [1, 3]
        file.attrs["rate"] = rate

    sos = signal.butter(5, [10, 200], "bandpass", fs=rate, output="sos")
    expected = signal.sosfiltfilt(sos, raw[:, [1, 3]], axis=0)
    reads = []
    original_get = h5py.Dataset.__getitem__

    def record_read(dataset, key, *args, **kwargs):
        result = original_get(dataset, key, *args, **kwargs)
        if dataset.name == "/samples" and np.size(result):
            reads.append(key[0])
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)
    form = dict(annotation_path="", target_samplingrate=200)
    if open_folder:
        form.update(ignore_tracks=True, ignore_song=False, video_filename="", daq_filename="",
                    fix_fly_indices=False, init_annotations=False)
        ds = dataset_service.assemble_from_dir(str(folder), form)
    else:
        form.update(definition_path="", samplerate=rate, data_set="samples")
        ds = dataset_service.assemble_from_file(str(path), form)

    assert isinstance(ds.song_raw.data, da.Array)
    filtered = bandpass_audio(ds.song_raw.data, rate, (10, 200))
    assert not reads
    # A jump near the end must skip the intervening audio.
    np.testing.assert_allclose(filtered[80_100:80_200, 0], expected[80_100:80_200, 0], atol=1e-9)
    assert reads and all(key.start >= 70_000 for key in reads)
    reads.clear()
    np.testing.assert_allclose(filtered[80_150:80_250, 1], expected[80_150:80_250, 1], atol=1e-9)
    assert not reads
    np.testing.assert_allclose(filtered[:5030], expected[:5030], atol=1e-9)
    np.testing.assert_allclose(filtered[-10:], expected[-10:], atol=1e-9)
    np.testing.assert_array_equal(ds.non_song_raw[:50], raw[:50, [0, 2]])


def test_filtered_blocks_evicts_old_blocks_and_matches_full_low_frequency_filter(monkeypatch):
    rate = 1000
    raw = np.random.default_rng(3).normal(size=(50_001, 2))
    sos = signal.butter(5, [1, 499], "bandpass", fs=rate, output="sos")
    original_filter = signal.sosfiltfilt
    expected = original_filter(sos, raw, axis=0)
    calls = []

    def count_filter(sos, data, **kwargs):
        calls.append(len(data))
        return original_filter(sos, data, **kwargs)

    monkeypatch.setattr(signal, "sosfiltfilt", count_filter)
    audio = filtered_blocks(raw, sos, rate, cache_bytes=2 * 5000 * 2 * 8)
    for start in [0, 5000, 0, 10000, 0, 5000]:
        np.testing.assert_allclose(audio[start].compute(), expected[start], atol=1e-9)
    assert len(calls) == 4
    np.testing.assert_allclose(audio.compute(), expected, atol=1e-9)


def test_assemble_from_media_builds_unique_audio_splits(monkeypatch):
    calls = {}

    def fake_assemble(files, **kwargs):
        calls["files"] = files
        calls["kwargs"] = kwargs
        return xr.Dataset()

    monkeypatch.setattr(dataset_service.api, "assemble", fake_assemble)
    result = dataset_service.assemble_from_media(
        {
            "audio": [
                {"name": "left", "path": "/tmp/left.wav", "offset_seconds": 0.0},
                {"name": "right", "path": "/tmp/right.wav", "offset_seconds": 0.2},
            ],
            "video": [{"name": "camera", "path": "/tmp/camera.mp4", "offset_seconds": 0.0}],
        }
    )

    assert result.identical(xr.Dataset())
    assert calls["kwargs"] == {"lazy_load_audio": True}
    assert calls["files"] == {
        "audio": {
            "left": {"path": "/tmp/left.wav", "offset_seconds": 0.0, "splits": {"left": ":"}},
            "right": {"path": "/tmp/right.wav", "offset_seconds": 0.2, "splits": {"right": ":"}},
        },
        "video": {"camera": {"path": "/tmp/camera.mp4", "offset_seconds": 0.0}},
    }


def test_assemble_project_recording_uses_song_raw_and_embedded_annotations(monkeypatch, tmp_path):
    calls = {}

    def fake_assemble(files, **kwargs):
        calls["files"] = files
        calls["kwargs"] = kwargs
        return xr.Dataset()

    monkeypatch.setattr(dataset_service.api, "assemble", fake_assemble)
    recording = project.Recording(
        "clip",
        {"path": str(tmp_path / "clip.wav")},
        videos=[{"name": "camera", "path": str(tmp_path / "clip.mp4")}],
        annotations=annot.Events({"pulse": [[0.1, 0.1, -1]]}),
    )

    result = dataset_service.assemble_project_recording(recording)

    assert calls["files"]["audio"]["main"]["splits"] == {"song_raw": ":"}
    assert calls["files"]["video"] == {"camera": {"path": str(tmp_path / "clip.mp4")}}
    assert calls["kwargs"] == {"lazy_load_audio": True}
    assert result.event_names.item() == "pulse"
    assert result.attrs["filename"] == str(tmp_path / "clip.wav")


def test_assemble_from_file_maps_form_data(monkeypatch):
    calls = {}
    ds = xr.Dataset()

    def fake_assemble(**kwargs):
        calls["kwargs"] = kwargs
        return ds

    monkeypatch.setattr(dataset_service.xb, "assemble", fake_assemble)

    form_data = {
        "annotation_path": "/tmp/audio_annotations.csv",
        "definition_path": "/tmp/audio_definitions.csv",
        "samplerate": 10_000,
        "target_samplingrate": 1_000,
        "data_set": "audio",
        "filter_song": "no",
        "f_low": None,
        "f_high": None,
    }

    result = dataset_service.assemble_from_file("/tmp/audio.wav", form_data)

    assert calls["kwargs"] == {
        "filepath_daq": "/tmp/audio.wav",
        "filepath_annotations": "/tmp/audio_annotations.csv",
        "filepath_definitions": "/tmp/audio_definitions.csv",
        "audio_sampling_rate": 10_000,
        "target_sampling_rate": 1_000,
        "audio_dataset": "audio",
        "lazy_load_song": True,
        "make_song_events": False,
    }
    assert result.attrs["filename"] == "/tmp/audio.wav"
    assert result.attrs["filebase"] == "/tmp/audio"
    assert result.attrs["datename"] == ""


def test_assemble_from_dir_maps_form_data(monkeypatch, tmp_path):
    calls = {}
    ds = xr.Dataset()

    def fake_assemble(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return ds

    monkeypatch.setattr(dataset_service.xb, "assemble", fake_assemble)

    form_data = {
        "target_samplingrate": 500,
        "filter_song": "no",
        "ignore_tracks": False,
        "ignore_song": False,
        "annotation_path": "",
        "video_filename": "/tmp/custom.mp4",
        "daq_filename": "",
        "fix_fly_indices": True,
        "init_annotations": False,
        "events_string": "",
        "f_low": None,
        "f_high": None,
    }

    dataset_service.assemble_from_dir(str(tmp_path / "dat" / "session"), form_data, pixel_size_mm=0.05)

    assert calls["args"] == ("session", str(tmp_path), "dat")
    assert calls["kwargs"] == {
        "res_path": "res",
        "filepath_annotations": None,
        "filepath_video": "/tmp/custom.mp4",
        "filepath_daq": None,
        "fix_fly_indices": True,
        "include_song": -1,
        "target_sampling_rate": 500,
        "resample_video_data": True,
        "pixel_size_mm": 0.05,
        "lazy_load_song": True,
        "include_tracks": True,
        "include_poses": True,
        "make_song_events": False,
    }


def test_assemble_from_dir_uses_manifest_discovery(monkeypatch, tmp_path):
    calls = {}
    ds = xr.Dataset()

    def fake_discover(datename, root, dat_path, res_path, manifest):
        calls["discover"] = {
            "datename": datename,
            "root": root,
            "dat_path": dat_path,
            "res_path": res_path,
            "manifest": manifest,
        }
        return {
            "audio": {"main": {"path": "/data/custom/audio.wav"}},
            "video": {"camera": {"path": "/data/custom/video.avi"}},
            "timestamps": {"camera": {"path": "/data/custom/timestamps.csv"}},
            "tracks": {"main": {"path": "/data/custom/tracks.csv"}},
            "poses": {"main": {"path": "/data/custom/poses.h5"}},
            "annotations": {"manual": {"paths": ["/data/custom/annotations.csv"]}},
        }

    def fake_assemble(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return ds

    monkeypatch.setattr(dataset_service.api, "discover", fake_discover)
    monkeypatch.setattr(dataset_service.xb, "assemble", fake_assemble)

    form_data = {
        "target_samplingrate": 500,
        "filter_song": "no",
        "ignore_tracks": False,
        "ignore_song": False,
        "annotation_path": "",
        "video_filename": "",
        "daq_filename": "",
        "fix_fly_indices": True,
        "init_annotations": False,
        "events_string": "",
        "f_low": None,
        "f_high": None,
    }

    dataset_service.assemble_from_dir(str(tmp_path / "dat" / "session"), form_data, manifest="/tmp/files.yaml")

    assert calls["discover"] == {
        "datename": "session",
        "root": str(tmp_path),
        "dat_path": "dat",
        "res_path": "res",
        "manifest": "/tmp/files.yaml",
    }
    assert calls["args"] == ("session", str(tmp_path), "dat")
    assert calls["kwargs"]["filepath_daq"] == "/data/custom/audio.wav"
    assert calls["kwargs"]["filepath_video"] == "/data/custom/video.avi"
    assert calls["kwargs"]["filepath_timestamps"] == "/data/custom/timestamps.csv"
    assert calls["kwargs"]["filepath_tracks"] == "/data/custom/tracks.csv"
    assert calls["kwargs"]["filepath_poses"] == "/data/custom/poses.h5"
    assert calls["kwargs"]["filepath_annotations"] == "/data/custom/annotations.csv"


def test_etho_folder_uses_bare_daq_when_no_prefixed_file_exists(tmp_path):
    folder = tmp_path / "session"
    folder.mkdir()
    bare = folder / "daq.h5"
    bare.touch()
    assert dataset_service.etho_recording_prefixes(str(folder)) == ["session"]
    assert dataset_service.etho_recording_file_defaults(str(folder), "session")["daq_filename"] == str(bare)
    assert dataset_service.etho_recording_file_defaults(str(folder), "session_2")["daq_filename"] == ""
    standard = folder / "session_daq.h5"
    standard.touch()
    assert dataset_service.etho_recording_file_defaults(str(folder), "session")["daq_filename"] == str(standard)


def test_etho_recording_prefixes_discovers_audio_or_camera_video(tmp_path):
    folder = tmp_path / "localhost-20261112_132833"
    folder.mkdir()
    stem = folder.name
    for suffix in ("_daq.h5", ".mp4", "_2.mp4", "_10.avi", "_3_ball.mp4", "_4_timestamps.h5"):
        (folder / f"{stem}{suffix}").touch()

    assert dataset_service.etho_recording_prefixes(str(folder)) == [stem, f"{stem}_2", f"{stem}_10"]


def test_assemble_from_dir_loads_video_only_recording_and_its_annotations(tmp_path, caplog):
    folder = tmp_path / "dat" / "session"
    results = tmp_path / "res" / "session"
    folder.mkdir(parents=True)
    results.mkdir(parents=True)
    video = folder / "session_2.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
        for _ in range(12):
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    (results / "session_annotations.csv").write_text("name,start_seconds,stop_seconds\nwrong,0.1,0.2\n")
    (results / "session_2_annotations.csv").write_text("name,start_seconds,stop_seconds\nright,0.1,0.2\n")

    form_data = {
        "recording_prefix": "session_2",
        "target_samplingrate": 1000,
        "filter_song": "no",
        "ignore_tracks": True,
        "ignore_song": False,
        "annotation_path": "",
        "video_filename": "",
        "daq_filename": "",
        "fix_fly_indices": False,
        "init_annotations": False,
    }
    with caplog.at_level("INFO"):
        ds = dataset_service.assemble_from_dir(str(folder), form_data)

    assert dataset_service.etho_recording_prefixes(str(folder)) == ["session_2"]
    assert ds.attrs["datename"] == "session"
    assert ds.attrs["recording_prefix"] == "session_2"
    assert ds.attrs["video_filename"] == str(video)
    assert ds.attrs["annotation_filename"] == str(results / "session_2_annotations.csv")
    assert ds.sizes["time"] > 0
    assert ds.event_names.values.tolist() == ["right"]
    assert f"Video: {video}" in caplog.text
    assert str(results / "session_2_annotations.csv") in caplog.text
    assert str(results / "session_annotations.csv") not in caplog.text


def test_load_from_zarr_skips_song_events_load_when_event_table_exists(monkeypatch):
    ds = xr.Dataset(
        {
            "song_events": xr.DataArray(
                np.zeros((2, 1)),
                dims=["time", "event_types"],
                coords={"time": [0.0, 1.0], "event_types": ["pulse"]},
            ),
            "event_times": xr.DataArray(np.zeros((1, 3)), dims=["index", "event_time"]),
            "event_names": xr.DataArray(["pulse"], dims=["index"]),
        }
    )
    calls = []

    def fake_load(*args, **kwargs):
        return ds

    def fake_dataarray_load(data_array, **kwargs):
        calls.append(data_array.name)
        return data_array

    monkeypatch.setattr(dataset_service.xb, "load", fake_load)
    monkeypatch.setattr(xr.DataArray, "load", fake_dataarray_load)

    dataset_service.load_from_zarr("/tmp/data.zarr", {"lazy": True, "filter_song": "no"})

    assert calls == []


def test_load_from_zarr_can_load_song_events_when_requested(monkeypatch):
    ds = xr.Dataset(
        {
            "song_events": xr.DataArray(
                np.zeros((2, 1)),
                dims=["time", "event_types"],
                coords={"time": [0.0, 1.0], "event_types": ["pulse"]},
            ),
            "event_times": xr.DataArray(np.zeros((1, 3)), dims=["index", "event_time"]),
            "event_names": xr.DataArray(["pulse"], dims=["index"]),
        }
    )
    calls = []

    def fake_load(*args, **kwargs):
        return ds

    def fake_dataarray_load(data_array, **kwargs):
        calls.append(data_array.name)
        return data_array

    monkeypatch.setattr(dataset_service.xb, "load", fake_load)
    monkeypatch.setattr(xr.DataArray, "load", fake_dataarray_load)

    dataset_service.load_from_zarr(
        "/tmp/data.zarr",
        {"lazy": True, "filter_song": "no", "load_event_traces": True},
    )

    assert calls == ["song_events"]


def test_load_annotation_file_uses_registered_manual_loader(tmp_path):
    filename = tmp_path / "audio_annotations.csv"
    filename.write_text(
        "name,start_seconds,stop_seconds,channel\n"
        "pulse,0.1,0.1,1\n",
        encoding="utf-8",
    )

    result = dataset_service.load_annotation_file(str(filename))

    assert result.names == ["pulse"]
    np.testing.assert_allclose(result["pulse"], [[0.1, 0.1, 1]])


def test_merge_event_times_replaces_exact_duplicates_and_keeps_other_rows():
    existing = annot.Events(
        {
            "pulse": np.array([[0.1, 0.1, 0], [0.2, 0.2, 0], [0.3, 0.3, 1]]),
            "song": np.array([[1.0, 1.2, -1]]),
        }
    )
    imported = annot.Events(
        {
            "pulse": np.array([[0.2, 0.2, 0], [0.3, 0.3, 0]]),
            "sine": np.array([[2.0, 2.1, -1]]),
        },
        categories={"pulse": "segment", "sine": "segment"},
    )

    result = dataset_service.merge_event_times(existing, imported)

    assert result.names == ["pulse", "song", "sine"]
    assert sorted(map(tuple, result["pulse"])) == [
        (0.1, 0.1, 0.0),
        (0.2, 0.2, 0.0),
        (0.3, 0.3, 0.0),
        (0.3, 0.3, 1.0),
    ]
    np.testing.assert_allclose(result["song"], [[1.0, 1.2, -1]])
    np.testing.assert_allclose(result["sine"], [[2.0, 2.1, -1]])
    assert set(result.categories.values()) == {"event"}


def test_prepare_for_save_skips_traces_by_default(monkeypatch):
    calls = []
    ds = xr.Dataset(
        {
            "song_events": xr.DataArray(
                np.zeros((2, 1)),
                dims=["time", "event_types"],
                coords={"time": [0.0, 1.0], "event_types": ["pulse"], "event_categories": ("event_types", ["event"])},
            ),
            "event_times": xr.DataArray(np.zeros((1, 3)), dims=["index", "event_time"]),
            "event_names": xr.DataArray(["old"], dims=["index"]),
        }
    )
    event_times = annot.Events({"pulse": np.array([[0.0, 0.0]])}, categories={"pulse": "event"})

    def fake_eventtimes_to_traces(dataset, updated_event_times):
        calls.append(("traces", updated_event_times))
        return dataset

    def fake_convert_spatial_units(dataset, to_units):
        calls.append(("units", to_units))
        return dataset

    monkeypatch.setattr(dataset_service.event_utils, "eventtimes_to_traces", fake_eventtimes_to_traces)
    monkeypatch.setattr(dataset_service.xb, "convert_spatial_units", fake_convert_spatial_units)

    result = dataset_service.prepare_for_save(ds, event_times, original_spatial_units="mm")

    assert calls == [("units", "mm")]
    assert result.event_names.values.tolist() == ["pulse"]
    np.testing.assert_allclose(result.event_times.values[:, :2], [[0.0, 0.0]])


def test_prepare_for_save_can_update_traces_when_requested(monkeypatch):
    calls = []
    ds = xr.Dataset(
        {
            "song_events": xr.DataArray(
                np.zeros((2, 1)),
                dims=["time", "event_types"],
                coords={"time": [0.0, 1.0], "event_types": ["pulse"], "event_categories": ("event_types", ["event"])},
            ),
            "event_times": xr.DataArray(np.zeros((1, 3)), dims=["index", "event_time"]),
            "event_names": xr.DataArray(["old"], dims=["index"]),
        }
    )
    event_times = annot.Events({"pulse": np.array([[0.0, 0.0]])}, categories={"pulse": "event"})

    def fake_eventtimes_to_traces(dataset, updated_event_times):
        calls.append(("traces", updated_event_times))
        return dataset

    def fake_convert_spatial_units(dataset, to_units):
        calls.append(("units", to_units))
        return dataset

    monkeypatch.setattr(dataset_service.event_utils, "eventtimes_to_traces", fake_eventtimes_to_traces)
    monkeypatch.setattr(dataset_service.xb, "convert_spatial_units", fake_convert_spatial_units)

    result = dataset_service.prepare_for_save(
        ds,
        event_times,
        original_spatial_units="mm",
        generate_event_traces=True,
    )

    assert calls == [("traces", event_times), ("units", "mm")]
    assert result.event_names.values.tolist() == ["pulse"]
    np.testing.assert_allclose(result.event_times.values[:, :2], [[0.0, 0.0]])


def test_prepare_for_save_converts_only_exported_positions():
    ds = xr.Dataset({"body_positions": ("time", [10.0, 20.0])})
    ds.body_positions.attrs.update(spatial_units="pixels", pixel_size_mm=0.1)
    exported = dataset_service.prepare_for_save(ds, annot.Events({"pulse": [[0.1, 0.1]]}), original_spatial_units="mm")

    np.testing.assert_allclose(exported.body_positions, [1.0, 2.0])
    assert exported.body_positions.attrs["spatial_units"] == "mm"
    np.testing.assert_allclose(ds.body_positions, [10.0, 20.0])
    assert ds.body_positions.attrs["spatial_units"] == "pixels"


def test_prepare_for_save_adds_event_table_to_new_dataset():
    result = dataset_service.prepare_for_save(
        xr.Dataset({"audio": xr.DataArray(np.zeros((2, 1)), dims=["audio_time", "audio_channels"])}),
        annot.Events({"pulse": np.array([[0.1, 0.2, 0]])}),
    )

    assert result.event_names.values.tolist() == ["pulse"]
    np.testing.assert_allclose(result.event_times.values, [[0.1, 0.2, 0.0]])

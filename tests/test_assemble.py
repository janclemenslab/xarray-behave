from xarray_behave import xarray_behave as xb
import numpy as np
import pandas as pd
import soundfile as sf


def test_video_only_assembly_uses_pyav_reader(monkeypatch, tmp_path):
    from xarray_behave.gui import modern_video

    calls = []

    class FakeVideoReader:
        def __init__(self, filename):
            calls.append(str(filename))
            self.number_of_frames = 100
            self.frame_rate = 20.0
            self.frame_times = np.arange(100) / 20
            self.frame_times[10:] += 0.1

    monkeypatch.setattr(modern_video, "PyAVVideoReader", FakeVideoReader)

    datename = "video_only"
    data_dir = tmp_path / "dat" / datename
    data_dir.mkdir(parents=True)
    video_path = data_dir / f"{datename}.mp4"
    video_path.write_bytes(b"")

    ds = xb.assemble(
        datename,
        root=str(tmp_path),
        target_sampling_rate=0,
        include_song=False,
        include_tracks=False,
        include_poses=False,
        include_balltracker=False,
        include_movieparams=False,
    )

    assert calls == [str(video_path)]
    assert np.isclose(ds.attrs["target_sampling_rate_Hz"], 20.0)
    assert np.isclose(ds.attrs["sampling_rate_Hz"], 200.0)
    assert "nearest_frame" in ds.coords
    assert np.isclose(ds.time[10], 0.6)


def test_video_assembly_keeps_camera_times_relative_to_daq_start(monkeypatch, tmp_path):
    datename = "offset"
    folder = tmp_path / "dat" / datename
    folder.mkdir(parents=True)
    for suffix in (".mp4", "_daq.h5", "_timestamps.h5"):
        (folder / (datename + suffix)).touch()
    frames = np.array([4.91, 5.0123, 5.0358, 5.0879, 5.109])
    stamps = xb.SampStamp(np.array([5.0, 6.0]), frames, sample_numbers=[0, 1000])
    monkeypatch.setattr(xb.ld, "load_times", lambda *_: (stamps, 1000, 1000))
    ds = xb.assemble(datename, root=str(tmp_path), target_sampling_rate=100, include_song=False)
    np.testing.assert_allclose(ds.camera_frame_time, frames - 5.0)


def test_assemble_loads_custom_raven_annotation_column(tmp_path):
    audio = tmp_path / "Dmel_male.wav"
    sf.write(audio, np.zeros(1000), 1000)
    annotation_path = tmp_path / "Dmel_male.Table.1.selections.txt"
    pd.DataFrame(
        {
            "Selection": [1],
            "Channel": [1],
            "Begin Time (s)": [0.1],
            "End Time (s)": [0.2],
            "Species": ["Dmel"],
        }
    ).to_csv(annotation_path, sep="\t", index=False)

    ds = xb.assemble(
        "Dmel_male",
        filepath_daq=str(audio),
        filepath_annotations=str(annotation_path),
        annotation_column="Species",
        target_sampling_rate=100,
        include_tracks=False,
        include_poses=False,
        include_balltracker=False,
        include_movieparams=False,
    )

    assert ds.event_names.data.tolist() == ["Dmel"]
    np.testing.assert_allclose(ds.event_times.data, np.array([[0.1, 0.2, 0]]))

import h5py
import numpy as np
import pandas as pd
import pytest
from xarray_behave import io, loaders


@pytest.mark.parametrize("group_name", ["/", "/data"])
def test_ethotracker_reads_gzip_tracks_in_frame_coordinates(tmp_path, group_name):
    filename = tmp_path / "session_tracks.h5"
    with h5py.File(filename, "w") as file:
        group = file.require_group(group_name)
        group.attrs.update(start_frame=1, frame_count=3)
        boxes = np.zeros((3, 2, 2), dtype=int)
        boxes[1:, 0] = [(10, 20), (30, 40)]
        group["chambers_bounding_box"] = boxes
        lines = np.arange(4 * 2 * 4).reshape(4, 2, 1, 2, 2)
        group.create_dataset("lines", data=lines, compression="gzip")
        group["centers"] = np.zeros((4, 2, 1, 2))
        group["background"] = [[1]]

    positions = io.tracks.Ethotracker(str(filename)).make()
    np.testing.assert_array_equal(positions.frame_number, [1, 2])
    np.testing.assert_array_equal(positions.chambers, [0, 1])
    np.testing.assert_array_equal(positions.sel(frame_number=1, flies=1), [[43, 52], [30, 40], [45, 54]])
    np.testing.assert_array_equal(positions.attrs["background"], [[1]])


def test_fix_keys_renames_legacy_keys_without_mutating_iteration():
    fixed = loaders.fix_keys({"aggression_manu": [1], "vibration_manua": [2]})

    assert fixed == {"aggression_manual": [1], "vibration_manual": [2]}


def test_csv_loader_converts_integer_names_to_strings(tmp_path):
    filename = tmp_path / "annotations.csv"
    pd.DataFrame(
        {"name": [1, 1, 2], "start_seconds": [0.1, 0.3, 0.5], "stop_seconds": [0.2, 0.4, 0.6]}
    ).to_csv(filename, index=False)

    loader = io.get_loader("annotations_manual", str(filename), basename_is_full_name=True)
    events, categories = loader.load(str(filename))

    assert events.names == ["1", "2"]
    assert categories == {"1": "event", "2": "event"}
    np.testing.assert_allclose(events["1"], [[0.1, 0.2, -1], [0.3, 0.4, -1]])
    np.testing.assert_allclose(events["2"], [[0.5, 0.6, -1]])


def test_audiofile_lazy_loads_multichannel_wav_slices(tmp_path):
    import dask.array as daskarray
    import soundfile as sf

    filename = tmp_path / "multi.wav"
    data = np.arange(30, dtype=np.float32).reshape(10, 3)
    sf.write(filename, data, samplerate=10_000, subtype="FLOAT")

    song, non_song, sampling_rate = io.audio.AudioFile(str(filename)).load(str(filename), lazy=True)

    assert sampling_rate == 10_000
    assert non_song is None
    assert isinstance(song, daskarray.Array)
    assert song.shape == data.shape
    np.testing.assert_allclose(song[2:5, :].compute(), data[2:5, :])


def test_raven_pro_loader_discovers_selection_table_and_deduplicates_views(tmp_path):
    filename = tmp_path / "recording.Table.1.selections.txt"
    pd.DataFrame(
        {
            "Selection": [1, 1, 2, 3],
            "View": ["Spectrogram 1", "Waveform 1", "Spectrogram 1", "Spectrogram 1"],
            "Channel": [1, 1, 2, 2],
            "Begin Time (s)": [0.1, 0.1, 0.3, 0.3],
            "End Time (s)": [0.2, 0.2, 0.3, 0.3],
            "Annotation": [" call ", "call", "pulse", "pulse"],
        }
    ).to_csv(filename, sep="\t", index=False)

    loader = io.get_loader(kind="annotations_manual", basename=str(tmp_path / "recording"))
    events, categories = loader.load()

    assert isinstance(loader, io.annotations_manual.RavenPro)
    np.testing.assert_allclose(events["call"], np.array([[0.1, 0.2, 0]]))
    np.testing.assert_allclose(events["pulse"], np.array([[0.3, 0.3, 1], [0.3, 0.3, 1]]))
    assert categories == {"call": "event", "pulse": "event"}


def test_raven_pro_loader_supports_custom_annotation_column_without_channels(tmp_path):
    filename = tmp_path / "recording_raven.txt"
    pd.DataFrame(
        {
            "Begin Time (s)": [1.0],
            "End Time (s)": [1.5],
            "Species": ["Dmel"],
        }
    ).to_csv(filename, sep="\t", index=False)

    loader = io.get_loader(kind="annotations_manual", basename=str(tmp_path / "recording"))
    events, _ = loader.load(annotation_column="Species")

    assert isinstance(loader, io.annotations_manual.RavenPro)
    np.testing.assert_allclose(events["Dmel"], np.array([[1.0, 1.5, -1]]))


def test_raven_pro_loader_supports_empty_tables(tmp_path):
    filename = tmp_path / "empty_raven.txt"
    pd.DataFrame(columns=["Begin Time (s)", "End Time (s)", "Annotation"]).to_csv(filename, sep="\t", index=False)

    events, categories = io.annotations_manual.RavenPro(str(filename)).load()

    assert not events
    assert categories == {}


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ({"Begin Time (s)": [0.1], "End Time (s)": [0.2]}, "missing required columns"),
        ({"Begin Time (s)": [0.1], "End Time (s)": [0.2], "Annotation": [" "]}, "blank 'Annotation'"),
        ({"Begin Time (s)": ["bad"], "End Time (s)": [0.2], "Annotation": ["call"]}, "finite numeric"),
        (
            {"Begin Time (s)": [0.2], "End Time (s)": [0.1], "Annotation": ["call"]},
            "0 <= begin <= end",
        ),
        (
            {"Begin Time (s)": [0.1], "End Time (s)": [0.2], "Annotation": ["call"], "Channel": [0]},
            "positive integers",
        ),
        (
            {"Selection": ["bad"], "Begin Time (s)": [0.1], "End Time (s)": [0.2], "Annotation": ["call"]},
            "'Selection' must contain finite numeric values",
        ),
    ],
)
def test_raven_pro_loader_rejects_malformed_tables(tmp_path, data, error):
    filename = tmp_path / "bad_raven.txt"
    pd.DataFrame(data).to_csv(filename, sep="\t", index=False)

    with pytest.raises(ValueError, match=error):
        io.annotations_manual.RavenPro(str(filename)).load()

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import xarray as xr

from xarray_behave import annot
from xarray_behave.gui import app as gui_app, gui_config, project


class _FakeForm:
    def __init__(self):
        self.data = {
            "target_samplingrate": 1000,
            "ignore_tracks": False,
            "fix_fly_indices": True,
            "video_filename": "",
            "frame_fliplr": False,
            "frame_flipud": False,
            "box_size_px": 200,
            "pixel_size_mm": None,
            "daq_filename": "",
            "ignore_song": False,
            "spec_freq_min": None,
            "spec_freq_max": None,
            "spec_type": "Linear",
            "annotation_path": "",
            "init_annotations": False,
            "events_string": "",
            "filter_song": "no",
        }

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def get_form_data(self):
        return dict(self.data)

    def set_form_data(self, data):
        self.data.update(data)


class _FakeDialog:
    def __init__(self, *args, **kwargs):
        self.form = _FakeForm()


def test_main_das_missing_source_exits_before_starting_qt(tmp_path, monkeypatch):
    missing = tmp_path / "missing.wav"

    def unexpected_qapp():
        pytest.fail("A missing source should be rejected before starting Qt")

    monkeypatch.setattr(gui_app.pg, "mkQApp", unexpected_qapp)

    with pytest.raises(SystemExit) as exc:
        gui_app.main_das(str(missing), skip_dialog=True)

    assert exc.value.code == f"File or directory not found: {missing}"


def test_main_das_opens_single_audio_file(tmp_path, monkeypatch):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")
    captured = {}
    fake_app = SimpleNamespace(
        exec_=lambda: captured.setdefault("event_loop", True),
        processEvents=lambda: None,
    )
    replacement = object()

    def fake_from_file(cls, **kwargs):
        captured.update(kwargs)
        return replacement

    monkeypatch.setattr(gui_app.pg, "mkQApp", lambda: fake_app)
    monkeypatch.setattr(gui_app.QtWidgets.QApplication, "instance", staticmethod(lambda: fake_app))
    monkeypatch.setattr(gui_app.MainWindow, "from_file", classmethod(fake_from_file))
    monkeypatch.setattr(gui_app.MainWindow, "from_dir", classmethod(lambda cls, **kwargs: (_ for _ in ()).throw(AssertionError())))

    gui_app.main(str(audio), is_das=True)

    assert captured["filename"] == str(audio)
    assert captured["is_das"] is True
    assert fake_app._xarray_behave_mainwin is replacement
    assert captured["event_loop"] is True


def test_new_audio_file_creates_ephemeral_project_with_cli_settings(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    (tmp_path / "clip_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\npulse,0.1,0.1,-1\n", encoding="utf-8"
    )
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")
    captured = {}

    def fake_from_project(cls, document, **kwargs):
        captured["document"] = document
        captured.update(kwargs)
        return "window"

    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: manager)
    monkeypatch.setattr(gui_app.MainWindow, "from_project", classmethod(fake_from_project))

    result = gui_app.MainWindow.new_project_from_file(
        filename=str(audio), events_string="pulse;noise", spec_freq_min=50, spec_freq_max=1_000
    )

    document = captured["document"]
    assert result == "window"
    assert document.path is None
    assert not document.document_changed
    assert document.recordings[0].annotations.names == ["pulse"]
    assert document.settings["viewer"]["spectrogram"] == {"fmin": 50, "fmax": 1_000}
    assert [item["name"] for item in document.settings["event_types"]] == ["pulse", "noise"]


def test_from_project_assembles_selected_recording(monkeypatch, tmp_path):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    document = project.project_from_audio_files([audio], {"version": 1})
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")

    monkeypatch.setattr(gui_app.dataset_service, "assemble_project_recording", lambda recording: xr.Dataset())
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: SimpleNamespace(ds=ds, kwargs=kwargs))

    result = gui_app.MainWindow.from_project(document, "clip", manager)

    assert result.kwargs["project_document"] is document
    assert result.kwargs["recording_name"] == "clip"
    assert result.kwargs["data_source"].type == "project"


def test_capture_project_state_keeps_recording_annotations_in_memory(tmp_path):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    document = project.project_from_audio_files([audio], {"version": 1})
    window = SimpleNamespace(
        project=document,
        current_recording_name="clip",
        event_times=annot.Events({"pulse": np.array([[0.2, 0.2, -1]])}),
        _config_snapshot=lambda: {"version": 1},
        _refresh_project_panel=lambda: None,
    )

    gui_app.MainWindow._capture_project_state(window)

    assert document.recording("clip").annotations["pulse"].tolist() == [[0.2, 0.2, -1.0]]
    assert document.recording("clip").annotations_changed


def test_from_dir_cli_spec_bounds_enable_bandpass_when_skipping_dialog(monkeypatch):
    captured = {}

    def fake_assemble_from_dir(dirname, form_data, pixel_size_mm=None):
        captured["dirname"] = dirname
        captured["form_data"] = form_data
        captured["pixel_size_mm"] = pixel_size_mm
        return xr.Dataset()

    def fake_psv(ds, **kwargs):
        captured["psv"] = SimpleNamespace(ds=ds, kwargs=kwargs)
        return captured["psv"]

    def fake_video_reader(filename):
        raise FileNotFoundError(filename)

    monkeypatch.setattr(gui_app, "YamlDialog", _FakeDialog)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_dir", fake_assemble_from_dir)
    monkeypatch.setattr(gui_app.modern_video, "PyAVVideoReader", fake_video_reader)
    monkeypatch.setattr(gui_app, "PSV", fake_psv)

    result = gui_app.MainWindow.from_dir(
        "/data/root/dat/session",
        spec_freq_min=50,
        spec_freq_max=1000,
        skip_dialog=True,
    )

    assert result is captured["psv"]
    assert captured["dirname"] == "/data/root/dat/session"
    assert captured["form_data"]["filter_song"] == "yes"
    assert captured["form_data"]["f_low"] == 50
    assert captured["form_data"]["f_high"] == 1000
    assert captured["psv"].kwargs["fmin"] == 50
    assert captured["psv"].kwargs["fmax"] == 1000
    assert captured["psv"].kwargs["bandpass_cutoffs"] == (50, 1000)


@pytest.mark.parametrize("filename, prefix", [
    ("session_2_daq.h5", "session_2"),
    ("daq.h5", "session"),
    ("other_daq.h5", "other"),
])
def test_open_daq_selects_its_recording_and_annotations(qtbot, tmp_path, monkeypatch, filename, prefix):
    folder = tmp_path / "dat" / "session"
    results = tmp_path / "res" / "session"
    folder.mkdir(parents=True)
    results.mkdir(parents=True)
    (folder / "session_daq.h5").touch()
    selected = folder / filename
    with h5py.File(selected, "w") as file:
        file["samples"] = np.ones((10000, 1))
        file.attrs["rate"] = 10000
    annotations = results / f"{prefix}_annotations.csv"
    annotations.write_text("name,start_seconds,stop_seconds\nright,0.1,0.2\n")

    def check_dialog(dialog):
        picker = dialog.findChild(gui_app.QtWidgets.QComboBox, "recording_prefix")
        assert picker.currentText() == prefix
        assert dialog.form["daq_filename"] == str(selected)
        assert dialog.form["annotation_path"] == str(annotations)
        return gui_app.QtWidgets.QDialog.Accepted

    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: gui_config.GuiConfigManager(home=tmp_path / "home"))
    monkeypatch.setattr(gui_app.YamlDialog, "exec_", check_dialog)
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: ds)
    ds = gui_app.MainWindow.from_recording(str(selected), is_das=True)
    assert ds.attrs["datename"] == "session"
    assert ds.attrs["recording_prefix"] == prefix
    assert ds.song_raw.shape == (10000, 1)
    assert ds.event_names.values.tolist() == ["right"]


def test_from_dir_selects_recording_by_daq_or_video(qtbot, tmp_path, monkeypatch):
    folder = tmp_path / "dat" / "session"
    results = tmp_path / "res" / "session"
    folder.mkdir(parents=True)
    results.mkdir(parents=True)
    daq = folder / "session_daq.h5"
    first_video = folder / "session.mp4"
    video = folder / "session_2.mp4"
    alternate_video = folder / "session_2.avi"
    first_annotations = results / "session_annotations.csv"
    annotations = results / "session_2_annotations.csv"
    for path in (daq, first_video, video, alternate_video, first_annotations, annotations):
        path.touch()
    selected_files = iter([daq, alternate_video])

    def choose_file(*args, dir, **kwargs):
        assert dir == str(folder)
        return str(next(selected_files)), ""

    def use_picker(dialog):
        picker = dialog.findChild(gui_app.QtWidgets.QComboBox, "recording_prefix")
        assert [picker.itemText(i) for i in range(picker.count())] == ["session", "session_2"]
        assert picker.currentText() == "session"
        assert dialog.form["daq_filename"] == str(daq)
        assert dialog.form["video_filename"] == str(first_video)
        assert dialog.form["annotation_path"] == str(first_annotations)
        picker.setCurrentText("session_2")
        assert dialog.form["daq_filename"] == ""
        assert dialog.form["video_filename"] == str(video)
        assert dialog.form["annotation_path"] == str(annotations)
        buttons = {button.text(): button for button in dialog.findChildren(gui_app.QtWidgets.QPushButton)}
        buttons["Select DAQ file"].click()
        assert picker.currentText() == "session"
        assert dialog.form["video_filename"] == str(first_video)
        assert dialog.form["annotation_path"] == str(first_annotations)
        buttons["Select Video file"].click()
        assert picker.currentText() == "session_2"
        assert dialog.form["daq_filename"] == ""
        assert dialog.form["video_filename"] == str(alternate_video)
        assert dialog.form["annotation_path"] == str(annotations)
        return gui_app.QtWidgets.QDialog.Accepted

    def assemble(dirname, form_data, **kwargs):
        assert form_data["recording_prefix"] == "session_2"
        assert form_data["video_filename"] == str(alternate_video)
        assert form_data["annotation_path"] == ""
        return xr.Dataset(attrs={"video_filename": str(alternate_video)})

    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: gui_config.GuiConfigManager(home=tmp_path / "home"))
    monkeypatch.setattr(gui_app.QtWidgets.QFileDialog, "getOpenFileName", choose_file)
    monkeypatch.setattr(gui_app.YamlDialog, "exec_", use_picker)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_dir", assemble)
    monkeypatch.setattr(gui_app.modern_video, "PyAVVideoReader", lambda filename: filename)
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: kwargs)

    assert gui_app.MainWindow.from_dir(str(folder))["vr"] == str(alternate_video)


def test_from_dir_applies_local_config_before_cli_overrides(monkeypatch, tmp_path):
    captured = {}
    source = tmp_path / "recording"
    source.mkdir()
    gui_config.write_config(
        source / ".das.yaml",
        {
            "version": 1,
            "load_dialogs": {
                "from_dir": {
                    "target_samplingrate": 500,
                    "frame_fliplr": True,
                    "spec_freq_min": 25,
                    "spec_type": "Mel",
                }
            },
        },
    )
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")

    def fake_assemble_from_dir(dirname, form_data, pixel_size_mm=None):
        captured["form_data"] = form_data
        captured["pixel_size_mm"] = pixel_size_mm
        return xr.Dataset()

    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: manager)
    monkeypatch.setattr(gui_app, "YamlDialog", _FakeDialog)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_dir", fake_assemble_from_dir)
    monkeypatch.setattr(gui_app.modern_video, "PyAVVideoReader", lambda filename: (_ for _ in ()).throw(FileNotFoundError(filename)))
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: SimpleNamespace(ds=ds, kwargs=kwargs))

    result = gui_app.MainWindow.from_dir(
        str(source),
        target_samplingrate=2_000,
        spec_freq_max=900,
        skip_dialog=True,
    )

    assert captured["form_data"]["target_samplingrate"] == 2_000
    assert captured["form_data"]["frame_fliplr"] is True
    assert captured["form_data"]["spec_freq_min"] == 25
    assert captured["form_data"]["spec_freq_max"] == 900
    assert captured["pixel_size_mm"] is None
    assert result.kwargs["config_manager"] is manager
    assert result.kwargs["spec_mel"] is True


def test_from_dir_passes_manifest_to_dataset_service(monkeypatch):
    captured = {}

    def fake_assemble_from_dir(dirname, form_data, pixel_size_mm=None, manifest=None):
        captured["dirname"] = dirname
        captured["manifest"] = manifest
        return xr.Dataset()

    monkeypatch.setattr(gui_app, "YamlDialog", _FakeDialog)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_dir", fake_assemble_from_dir)
    monkeypatch.setattr(gui_app.modern_video, "PyAVVideoReader", lambda filename: (_ for _ in ()).throw(FileNotFoundError(filename)))
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: SimpleNamespace(ds=ds, kwargs=kwargs))

    gui_app.MainWindow.from_dir(
        "/data/root/dat/session",
        manifest="/tmp/files.yaml",
        skip_dialog=True,
    )

    assert captured["dirname"] == "/data/root/dat/session"
    assert captured["manifest"] == "/tmp/files.yaml"


def test_from_media_opens_dataset_from_dialog(monkeypatch, tmp_path):
    captured = {}
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")

    class FakeMediaDialog:
        def __init__(self, files=None):
            captured["files"] = files

        def exec_(self):
            return gui_app.QtWidgets.QDialog.Accepted

        def media_data(self):
            return {"audio": [{"name": "audio", "path": str(audio), "offset_seconds": 0.0}], "video": []}

    manager = gui_config.GuiConfigManager(home=tmp_path / "home")

    def fake_assemble(media):
        captured["media"] = media
        return xr.Dataset()

    monkeypatch.setattr(gui_app, "MediaFilesDialog", FakeMediaDialog)
    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: manager)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_media", fake_assemble)
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: SimpleNamespace(ds=ds, kwargs=kwargs))

    result = gui_app.MainWindow.from_media()

    assert captured["files"] is None
    assert captured["media"]["audio"][0]["path"] == str(audio)
    assert result.kwargs["data_source"].type == "media"
    assert result.kwargs["data_source"].name == str(audio)


def test_from_media_prefills_manifest(monkeypatch, tmp_path):
    captured = {}
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")
    discovered = {"audio": {"main": {"path": str(audio)}}}

    class FakeMediaDialog:
        def __init__(self, files=None):
            captured["files"] = files

        def exec_(self):
            return gui_app.QtWidgets.QDialog.Accepted

        def media_data(self):
            return {"audio": [{"name": "main", "path": str(audio), "offset_seconds": 0.0}], "video": []}

    def fake_discover(datename, root="", dat_path="dat", res_path="res", manifest=None):
        captured["discover"] = (datename, root, dat_path, res_path, manifest)
        return discovered

    manager = gui_config.GuiConfigManager(home=tmp_path / "home")
    monkeypatch.setattr(gui_app, "MediaFilesDialog", FakeMediaDialog)
    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: manager)
    monkeypatch.setattr(gui_app.v2_api, "discover", fake_discover)
    monkeypatch.setattr(gui_app.dataset_service, "assemble_from_media", lambda media: xr.Dataset())
    monkeypatch.setattr(gui_app, "PSV", lambda ds, **kwargs: SimpleNamespace(ds=ds, kwargs=kwargs))

    gui_app.MainWindow.from_media(manifest="/tmp/files.yaml", datename="session", root="/data")

    assert captured["discover"] == ("session", "/data", "dat", "res", "/tmp/files.yaml")
    assert captured["files"] is discovered

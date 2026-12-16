import sys
import tempfile
import weakref

import numpy as np
import pytest
import xarray as xr

import xarray_behave  # noqa: F401 - sets QT_API before qtpy imports
from qtpy import QtCore, QtGui, QtWidgets
from xarray_behave.annot import Events
from xarray_behave.gui import app as gui_app, gui_config, project, view_dialog, views
from xarray_behave.gui.app import DataSource, PSV
from xarray_behave.gui.event_widgets import (
    AudioChannelSettings,
    EventBarsView,
    EventPresetPanel,
    EventRecord,
    EventTimelineWidget,
    EventTypePreset,
    EventsTableWidget,
    ThresholdingPanel,
    WaveformPane,
    WaveformSettingsDialog,
    records_from_events,
)
from xarray_behave.gui.style_profile import TIMELINE_BACKGROUND


def _app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _drawn_inside_y_tick_labels(axis):
    picture = QtGui.QPicture()
    painter = QtGui.QPainter(picture)
    try:
        _, marks, labels = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    assert marks and labels
    view = axis.linkedView()
    plot_bounds = view.mapRectToItem(axis, view.boundingRect())
    assert all(plot_bounds.contains(rect) for rect, _, _ in labels)
    return [label for _, _, label in labels]


def _table_row_count(widget):
    return widget.table.model().rowCount()


def _table_text(widget, row, column):
    model = widget.table.model()
    return model.data(model.index(row, column), QtCore.Qt.DisplayRole)


def _audio_dataset(event_times=None):
    sampletime = np.arange(1_000) / 1_000
    ds = xr.Dataset(
        {"song_raw": (("sampletime", "channels"), np.zeros((len(sampletime), 2)))},
        coords={"sampletime": sampletime},
        attrs={"target_sampling_rate_Hz": 1_000},
    )
    ds.song_raw.attrs["sampling_rate_Hz"] = 1_000
    if event_times is not None:
        ds.attrs["event_times"] = event_times
    return ds


def test_gui_zarr_save_keeps_lazy_audio_until_close(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    path = tmp_path / "recording.zarr"
    ds = _audio_dataset()
    samples = np.arange(ds.song_raw.size, dtype=float).reshape(ds.song_raw.shape)
    ds.song_raw.data = samples
    xarray_behave.save(path, ds)
    window = PSV(
        gui_app.dataset_service.load_from_zarr(str(path), {"lazy": True}),
        data_source=DataSource("zarr", str(path)),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path), ""))
    monkeypatch.setattr(gui_app.ZarrOverwriteWarning, "exec_", lambda self: QtWidgets.QMessageBox.Ignore)
    try:
        window.event_times.add_time("pulse", 0.25, 0.25)
        window.save_dataset()
        assert window.ds.song_raw.chunks is not None
        np.testing.assert_array_equal(window.ds.song_raw.values, samples)
        with xarray_behave.load(path) as saved:
            np.testing.assert_array_equal(saved.song_raw.values, samples)
            assert saved.event_names.values.tolist() == ["pulse"]
        assert list(tmp_path.glob("xb-load-*"))
    finally:
        window.close()
    assert not list(tmp_path.glob("xb-load-*"))


def _v2_audio_dataset():
    ds = xr.Dataset(
        {
            "audio": (
                ("audio_time", "audio_channels"),
                np.column_stack([np.arange(6, dtype=float), np.arange(10, 16, dtype=float)]),
            ),
            "other": (("other_time", "other_channels"), np.arange(100, 104, dtype=float)[:, np.newaxis]),
        },
        coords={
            "audio_time": np.arange(6) / 1_000,
            "audio_channels": [0, 1],
            "other_time": np.arange(4) / 500,
            "other_channels": [2],
        },
        attrs={"target_sampling_rate_Hz": 1_000},
    )
    ds.audio.attrs["sampling_rate_Hz"] = 1_000
    ds.other.attrs["sampling_rate_Hz"] = 500
    return ds


def test_closing_viewer_keeps_widgets_alive_until_qt_deletes_window(tmp_path, qtbot):
    manager = gui_config.GuiConfigManager(home=tmp_path)
    window = PSV(_audio_dataset(), config_manager=manager)
    data_ref = weakref.ref(window.ds)
    central_widget = window.centralWidget()
    destroyed = []
    window.destroyed.connect(lambda: destroyed.append(True))

    assert window.close()

    # Qt can still deliver events before WA_DeleteOnClose takes effect.
    assert not destroyed
    assert window.centralWidget() is central_widget
    assert window._config_snapshot()["window"]["geometry"]["width"] == window.width()
    assert manager.global_path.exists()
    QtCore.QCoreApplication.sendPostedEvents(window, QtCore.QEvent.DeferredDelete)
    assert destroyed == [True]
    assert data_ref() is None


def test_compact_dark_style_is_default_even_with_saved_light_theme(tmp_path, qtbot, monkeypatch):
    settings = QtCore.QSettings(str(tmp_path / "appearance.ini"), QtCore.QSettings.IniFormat)
    settings.setValue("theme", "white")
    monkeypatch.setattr(QtCore, "QSettings", lambda *_args: settings)
    monkeypatch.delenv("XB_COMPACT_UI", raising=False)
    _app()
    window = PSV(
        _audio_dataset({"song": [[0.25, 0.5, 0]]}),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )
    qtbot.addWidget(window)
    window.resize(1200, 700)
    assert window.centralWidget().objectName() == "compactWorkspace"
    assert window.outer_splitter.count() == 2
    assert window.left_sidebar.isAncestorOf(window.events_table)
    window._viewer_actions["show_sidebar"].trigger()
    assert not window.events_table.isVisible()
    window._viewer_actions["show_event_table"].trigger()
    assert window.events_table.isVisible()

    header = window.events_table.table.horizontalHeader()
    assert header.isSortIndicatorShown()
    header.setSortIndicatorShown(False)
    arrow_option = QtWidgets.QStyleOptionHeader()
    header.initStyleOption(arrow_option)
    arrow_width = header.style().subElementRect(QtWidgets.QStyle.SE_HeaderArrow, arrow_option, header).width()
    for column in (EventsTableWidget._COL_START, EventsTableWidget._COL_STOP):
        assert header.sectionSize(column) == header.sectionSizeHint(column) + arrow_width
    header.setSortIndicatorShown(True)
    width = header.sectionSize(0)
    edge = QtCore.QPoint(header.sectionViewportPosition(1) - 1, header.height() // 2)
    target = edge + QtCore.QPoint(25, 0)
    qtbot.mousePress(header.viewport(), QtCore.Qt.LeftButton, pos=edge)
    qtbot.mouseMove(header.viewport(), pos=target)
    qtbot.mouseRelease(header.viewport(), QtCore.Qt.LeftButton, pos=target)
    assert header.sectionSize(0) == width + 25

    assert "Theme" not in {menu.title() for menu in window.bar.findChildren(QtWidgets.QMenu)}
    dark = QtGui.QColor(TIMELINE_BACKGROUND)
    assert window.slice_view.backgroundBrush().color() == dark
    assert window.event_timeline.events.backgroundBrush().color() == dark
    assert window.spec_view.ui.graphicsView.backgroundBrush().color() == dark


def test_psv_project_panel_is_flat_and_selects_current_recording(tmp_path):
    _app()
    current = tmp_path / "a.wav"
    current.write_bytes(b"")
    nested = tmp_path / "nested"
    nested.mkdir()
    other = nested / "b.WAV"
    other.write_bytes(b"")
    document = project.project_from_audio_files([current, other], {"version": 1})
    window = PSV(
        _audio_dataset(),
        data_source=DataSource("project", str(current)),
        config_manager=gui_config.GuiConfigManager(home=tmp_path / "home"),
        project_document=document,
        recording_name="a",
    )

    assert window.project_panel.recordings.count() == 2
    assert [window.project_panel.recordings.item(index).data(QtCore.Qt.UserRole) for index in range(2)] == ["a", "b"]
    assert window.project_panel.recordings.currentItem().data(QtCore.Qt.UserRole) == "a"
    window._switching_project = True
    window.close()


def test_project_switch_keeps_annotations_and_settings_in_memory(tmp_path, monkeypatch):
    _app()
    current = tmp_path / "a.wav"
    target = tmp_path / "b.wav"
    current.write_bytes(b"")
    target.write_bytes(b"")
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")
    document = project.project_from_audio_files([current, target], {"version": 1})
    window = PSV(
        _audio_dataset(Events({"song": []})),
        data_source=DataSource("project", str(current)),
        config_manager=manager,
        project_document=document,
        recording_name="a",
    )
    window.spec_compression_ratio = 7
    window.event_times.add_time("song", 0.1, 0.2)
    project_panel = window.project_panel
    preset_panel = window.preset_panel
    table_updates = []
    monkeypatch.setattr(
        gui_app.dataset_service,
        "assemble_project_recording",
        lambda recording: _audio_dataset(Events({"song": np.array([[0.3, 0.4, -1]])})),
    )
    monkeypatch.setattr(project_panel, "set_project", lambda *_args: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(preset_panel, "set_presets", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(window.events_table, "set_events", lambda *args, **kwargs: table_updates.append(args[0]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))

    window._open_project_recording("b")

    assert document.recording("a").annotations["song"].tolist() == [[0.1, 0.2, -1.0]]
    assert document.settings["viewer"]["spectrogram"]["compression"] == 7
    assert [item["name"] for item in document.settings["event_types"]] == ["song"]
    assert window.current_recording_name == "b"
    assert window.data_source.name == str(target)
    assert window.project_panel is project_panel
    assert window.preset_panel is preset_panel
    assert window.event_times["song"].tolist() == [[0.3, 0.4, -1.0]]
    assert table_updates


def test_failed_project_switch_keeps_current_window(tmp_path, monkeypatch):
    _app()
    current = tmp_path / "a.wav"
    target = tmp_path / "b.wav"
    current.write_bytes(b"")
    target.write_bytes(b"")
    document = project.project_from_audio_files([current, target], {"version": 1})
    window = PSV(
        _audio_dataset(),
        data_source=DataSource("project", str(current)),
        config_manager=gui_config.GuiConfigManager(home=tmp_path / "home"),
        project_document=document,
        recording_name="a",
    )
    monkeypatch.setattr(gui_app.dataset_service, "assemble_project_recording", lambda recording: (_ for _ in ()).throw(ValueError()))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args, **kwargs: None)

    window._open_project_recording("b")

    assert window.data_source.name == str(current)
    assert window.isVisible()
    window._switching_project = True
    window.close()


def test_psv_restores_and_captures_persistent_gui_state(tmp_path):
    _app()
    manager = gui_config.GuiConfigManager(home=tmp_path)
    manager.config = {
        "version": 1,
        "window": {
            "panels": {"timeline": False, "event_table": True, "sidebar": False},
            "splitter_sizes": {"waveform": 150, "spectrogram": 350},
        },
        "viewer": {
            "waveform": {"color": "#ff6a74", "y_limits": [-2.0, 3.0]},
            "spectrogram": {"compression": 3, "resolution": 128, "colormap": "magma", "mel": True},
            "audio": {"waveform_all": False, "events_all": False, "playback_all": True, "scale_y_all": False},
            "annotations": {"table_audio_link": False, "table_audio_filter": True, "show_labels": False},
            "thresholding": {"enabled": True, "value": 0.4, "min_distance": 0.05},
        },
        "selection": {"event_type": "pulse", "audio_channel": "Channel 1"},
        "event_types": [
            {
                "name": "pulse",
                "fixed_duration": True,
                "duration_seconds": 0.01,
                "duration_editable": False,
                "color_hex": "#ffd166",
                "visible": True,
                "editable": False,
            }
        ],
    }
    window = PSV(
        _audio_dataset(Events({"song": np.array([[0.1, 0.2, 0]])})),
        config_manager=manager,
    )

    assert window.event_times.names == ["pulse", "song"]
    assert window.current_event_name == "pulse"
    assert window.preset_panel.current_name() == "pulse"
    assert window._event_preset("pulse").duration_seconds == 0.01
    assert window._event_preset("pulse").editable is False
    assert window.current_channel_name == "Channel 0"
    assert window.slice_view.waveform_color == "#ff6a74"
    assert window.slice_view.waveform_y_limits == (-2.0, 3.0)
    assert window.spec_compression_ratio == 3
    assert window.spec_win == 128
    assert window.spec_colormap == "magma"
    assert window.spec_mel is True
    assert window._config_snapshot()["viewer"]["spectrogram"]["mel"] is True
    assert window.events_table.sync_enabled is True
    assert window.events_table.window_filter_enabled is True
    assert window.threshold_mode is True
    assert window.thres_value == 0.4
    assert window.show_timeline is False
    assert window.show_sidebar is False
    assert window.transport_panel.isVisible() is True
    assert not hasattr(window, "annot_view")

    view_menu = next(menu for menu in window.bar.findChildren(QtWidgets.QMenu) if menu.title() == "View")
    view_labels = {action.text() for action in view_menu.actions()}
    assert "Show transport" not in view_labels
    assert "Show ethogram" not in view_labels
    assert "Video, waveform, and spectrogram display parameters" not in view_labels

    snapshot = window._config_snapshot()
    assert "selection" not in snapshot
    assert snapshot["window"]["panels"]["timeline"] is False
    assert "transport" not in snapshot["window"]["panels"]
    assert "ethogram" not in snapshot["window"]["panels"]
    assert snapshot["viewer"]["audio"]["playback_all"] is True
    assert snapshot["viewer"]["annotations"]["table_audio_link"] is True
    assert snapshot["viewer"]["annotations"]["table_audio_filter"] is True
    assert "event_types" not in snapshot

    window.close()
    assert "selection" not in gui_config.read_config(tmp_path / ".das.yaml")


def _toolbar_action(window, tooltip: str):
    for action in window.annotation_toolbar.actions():
        if action.toolTip() == tooltip:
            return action
    raise AssertionError(f"Missing toolbar action {tooltip!r}")


@pytest.mark.parametrize("compact, lane_count", [(False, 1), (True, 3)])
def test_event_timeline_defaults_to_narrow_lanes_on_open_and_enable(tmp_path, qtbot, monkeypatch, compact, lane_count):
    monkeypatch.setenv("XB_COMPACT_UI", "1" if compact else "0")
    manager = gui_config.GuiConfigManager(home=tmp_path)
    manager.config = {"window": {"splitter_sizes": {"timeline": 240}}}
    events = Events({f"type {index}": [[0.1, 0.2, 0]] for index in range(lane_count)})
    window = PSV(_audio_dataset(events), config_manager=manager)
    qtbot.addWidget(window)
    view = window.event_timeline.events.getViewBox()

    def lane_height():
        low, high = view.viewRange()[1]
        return view.height() / (high - low)

    assert lane_height() == pytest.approx(20, abs=1)

    splitter = window.center_splitter
    splitter.setSizes([200] * splitter.count())
    assert lane_height() > 25
    action = _toolbar_action(window, "Show event timeline")
    action.trigger()
    assert window.event_timeline.isHidden()
    action.trigger()
    assert window.event_timeline.isVisible()
    assert lane_height() == pytest.approx(20, abs=1)


def test_event_timeline_resizes_and_scrolls_through_annotation_types(tmp_path, qtbot, monkeypatch):
    monkeypatch.setenv("XB_COMPACT_UI", "1")
    events = Events({f"type {index:02d}": [[0.1, 0.2, 0]] for index in range(20)})
    window = PSV(_audio_dataset(events), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    timeline = window.event_timeline
    plot = timeline.events
    view = plot.getViewBox()
    scrollbar = plot.lane_scrollbar

    assert scrollbar.isVisible()
    assert scrollbar.maximum() == 15
    assert view.viewRange()[1] == pytest.approx([-0.6, 4.6])
    assert plot._items[5].dataBounds(1)[0] > view.viewRange()[1][1]
    height = timeline.height()
    assert view.height() == pytest.approx(104, abs=1)
    splitter = window.center_splitter
    index = splitter.indexOf(timeline)
    splitter.moveSplitter(splitter.handle(index).y() + height - timeline.minimumHeight(), index)
    assert scrollbar.maximum() == 19
    assert view.viewRange()[1] == pytest.approx([-0.6, 0.6])
    splitter.moveSplitter(splitter.handle(index).y() + timeline.height() - height - 80, index)
    assert timeline.height() > height
    assert scrollbar.maximum() == 11
    assert view.viewRange()[1] == pytest.approx([-0.6, 8.6])

    splitter.moveSplitter(splitter.handle(index).y() + timeline.height() - height, index)
    assert timeline.height() == height
    assert scrollbar.maximum() == 15

    pos = plot.mapFromScene(view.sceneBoundingRect().center())

    def scroll(pixels, angle):
        wheel = QtGui.QWheelEvent(
            QtCore.QPointF(pos), QtCore.QPointF(plot.viewport().mapToGlobal(pos)),
            QtCore.QPoint(0, pixels), QtCore.QPoint(0, angle), QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier, QtCore.Qt.ScrollPhase.ScrollUpdate, False,
        )
        QtWidgets.QApplication.sendEvent(plot.viewport(), wheel)

    scroll(0, -120)
    assert scrollbar.value() > 0
    scrollbar.setValue(0)
    scroll(-10, 0)
    scroll(-10, 0)
    assert scrollbar.value() == 1

    scrollbar.setValue(scrollbar.maximum())
    window.update_xy()
    assert view.viewRange()[1] == pytest.approx([14.4, 19.6])
    pos = plot.mapFromScene(view.mapViewToScene(QtCore.QPointF(0.15, 19)))
    with qtbot.waitSignal(plot.event_selected) as selected:
        qtbot.mouseClick(plot.viewport(), QtCore.Qt.LeftButton, pos=pos)
    assert selected.args[0][0].name == "type 19"

    window._set_all_preset_visibility(False)
    assert scrollbar.isHidden()
    assert scrollbar.value() == 0


def test_psv_annotation_toolbar_exposes_and_toggles_view_actions(tmp_path):
    _app()
    window = PSV(
        _audio_dataset(Events({"song": np.array([[0.1, 0.2, 0]])})),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )

    tooltips = {action.toolTip() for action in window.annotation_toolbar.actions() if action.toolTip()}
    assert {
        "Open audio/annotations",
        "Import annotations",
        "Save annotations",
        "Show waveform",
        "Show spectrogram",
        "Show event timeline",
        "Show annotation table",
        "Show annotation type table",
        "Thresholding mode",
    }.issubset(tooltips)
    for action in window.annotation_toolbar.actions():
        if action.toolTip():
            assert not action.icon().isNull()

    waveform_action = _toolbar_action(window, "Show waveform")
    waveform_action.trigger()
    assert window.show_trace is False
    assert waveform_action.isChecked() is False
    assert window.slice_view.isVisible() is False
    assert window.cb2.parent() is window.spec_view
    assert window.cb2.isVisible()
    assert window.cb2.x() < window.spec_view.settings_button.x()

    spectrogram_action = _toolbar_action(window, "Show spectrogram")
    spectrogram_action.trigger()
    assert window.show_spec is False
    assert spectrogram_action.isChecked() is False
    assert window.spec_view.isVisible() is False
    assert window.cb2.isHidden()

    timeline_action = _toolbar_action(window, "Show event timeline")
    timeline_action.trigger()
    assert window.show_timeline is False
    assert timeline_action.isChecked() is False
    assert window.event_timeline.isVisible() is False

    table_action = _toolbar_action(window, "Show annotation table")
    table_action.trigger()
    assert window.show_event_table is False
    assert table_action.isChecked() is False
    assert window.events_table.isVisible() is False

    type_action = _toolbar_action(window, "Show annotation type table")
    type_action.trigger()
    assert window.show_sidebar is False
    assert type_action.isChecked() is False
    assert window.left_sidebar.isVisible() is False

    threshold_action = _toolbar_action(window, "Thresholding mode")
    threshold_action.trigger()
    assert window.threshold_mode is True
    assert threshold_action.isChecked() is True
    assert window.show_sidebar is True
    assert type_action.isChecked() is True
    assert window.threshold_panel.isVisible() is True

    window.close()


def test_psv_annotation_toolbar_includes_movie_action_when_video_is_loaded():
    _app()

    class FakeVideoReader:
        frame_rate = 1_000
        frame_width = 5
        frame_height = 4

        def __getitem__(self, index):
            return np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)

    window = PSV(_audio_dataset(Events({"song": np.array([[0.1, 0.2, 0]])})), vr=FakeVideoReader())

    movie_action = _toolbar_action(window, "Show movie")
    movie_action.trigger()
    assert window.show_movie is False
    assert movie_action.isChecked() is False
    assert window.movie_view.isVisible() is False

    window.close()


class SequenceReader:
    frame_rate = 100
    frame_width = 180
    frame_height = 100

    def __init__(self):
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return np.full((100, 180, 3), index % 256, dtype=np.uint8)


def test_frame_sequence_tracks_visible_audio_and_reuses_bins(qtbot, tmp_path):
    ds = _audio_dataset().assign_coords(time=np.arange(100) / 100, nearest_frame=("time", np.arange(100) + 35))
    reader = SequenceReader()
    window = PSV(ds, vr=reader, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    strip = window.sequence_view
    assert not strip.isVisible()
    reader.reads.clear()
    action = window._viewer_actions["show_sequence"]
    action.trigger()
    assert strip.isVisible() and not window.movie_view.isVisible()
    assert strip.active == 0 and strip.keys[0].index == 35
    assert len(reader.reads) == 9
    window.t0 = 500
    assert strip.active == 4 and strip.keys[4].index == window.framenumber == 85
    window.span = 400
    np.testing.assert_allclose(strip.times[[0, -1]], [0.3 + 0.399 / 18, 0.699 - 0.399 / 18])
    window.t0 = 999
    assert strip.active == 8 and strip.times[-1] == window.x[-1]
    assert strip.times[0] > window.x[0]
    window._set_playback_window(600)
    window._set_playhead_sample(720, refresh=True, preserve_playback_window=True)
    before = strip.times.copy()
    reader.reads.clear()
    window._set_playhead_sample(730, refresh=False, preserve_playback_window=True)
    assert reader.reads == [108]
    assert strip.active == 2 and strip.times[2] == 0.73
    np.testing.assert_array_equal(np.delete(strip.times, 2), np.delete(before, 2))
    area = strip.contentsRect()
    pos = QtCore.QPoint(area.x() + area.width() // 18, area.center().y())
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, pos=pos)
    assert window._sample_seconds(window.t0) == pytest.approx(0.62)
    assert window.time0 == 420
    action.trigger()
    assert window.movie_view.isVisible() and not strip.isVisible()


def _move_over_video(target, pos, *, buttons=QtCore.Qt.NoButton, modifiers=QtCore.Qt.NoModifier):
    move = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, pos, target.mapToGlobal(pos), QtCore.Qt.NoButton, buttons, modifiers)
    QtWidgets.QApplication.sendEvent(target, move)


@pytest.mark.parametrize("sequence", [False, True])
def test_video_scrubs_horizontally_and_centers_only_on_click(qtbot, tmp_path, sequence):
    ds = _audio_dataset(Events({"pulse": np.zeros((0, 3))}))
    window = PSV(ds, vr=SequenceReader(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.span = 400
    window.t0 = 500
    movie = window.movie_view
    if sequence:
        window._viewer_actions["show_sequence"].trigger()
        target = window.sequence_view
        area = target.contentsRect()
    else:
        target = movie.viewport()
        area = movie.viewportTransform().mapRect(movie.pixmapItem.sceneBoundingRect()).toRect()
    original = window.x
    assert target.hasMouseTracking()
    for fraction in (0, 1, 0.74, 0.70):
        pos = QtCore.QPoint(area.left() + round(fraction * (area.width() - 1)), area.center().y())
        _move_over_video(target, pos)
        assert window.t0 == pytest.approx(300 + 399 * fraction, abs=399 / (area.width() - 1))
        assert window.x is original
        if sequence:
            assert target.keys[target.active].index == window.framenumber
        else:
            assert movie.displayed_frame == window.framenumber
        assert window.spec_view.pos_line.value() == pytest.approx(window.t0 / 1000)
    assert len(window.event_times["pulse"]) == 0
    assert window.framenumber == 58
    qtbot.mouseClick(target, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=pos)
    np.testing.assert_allclose(window.event_times["pulse"], [[0.58, 0.58, 0]])
    assert _table_row_count(window.events_table) == 1
    assert window.x is original
    window._scrub_video(0.58)
    qtbot.mouseClick(target, QtCore.Qt.LeftButton, pos=pos)
    assert window.t0 == pytest.approx(580)
    assert window.time0 == 380
    if sequence:
        assert target.active == 4
    _move_over_video(target, pos + QtCore.QPoint(0, 5))
    assert window.t0 == pytest.approx(580)
    assert len(window.event_times["pulse"]) == 1


def test_movie_scrubbing_ignores_margins_and_tracking_edits(qtbot, tmp_path):
    window = PSV(_audio_dataset(), vr=SequenceReader(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.t0 = 300
    target = window.movie_view.viewport()
    center = target.rect().center()
    _move_over_video(target, QtCore.QPoint(0, center.y()))
    _move_over_video(target, center, modifiers=QtCore.Qt.ControlModifier)
    _move_over_video(target, center, buttons=QtCore.Qt.LeftButton)
    window.move_poses = True
    _move_over_video(target, center)
    assert window.t0 == 300
    window.move_poses = False
    _move_over_video(target, center, modifiers=QtCore.Qt.ShiftModifier)
    assert window.movie_view.displayed_frame == 50


def test_video_shift_click_uses_displayed_camera_time_and_active_channel(qtbot, tmp_path):
    ds = _audio_dataset(Events({"pulse": np.zeros((0, 3))}))
    ds["camera_video_path"] = xr.DataArray("/tmp/camera.mp4")
    ds["camera_frame_time"] = ("camera_frame", [0.0, 0.13, 0.3825, 0.5012, 0.88])
    window = PSV(ds, vr=SequenceReader(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.cb2.setCurrentIndex(1)
    window.t0 = 521
    movie = window.movie_view
    assert movie.displayed_frame == 3
    qtbot.mouseClick(movie.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=movie.viewport().rect().center())
    np.testing.assert_allclose(window.event_times["pulse"], [[0.5012, 0.5012, 1]])
    window._viewer_actions["show_sequence"].trigger()
    strip = window.sequence_view
    area = strip.contentsRect()
    pos = QtCore.QPoint(area.left() + area.width() // 3 - 1, area.center().y())
    assert strip.keys[2].index == 2
    assert strip.times[2] == 0.3825
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=pos)
    np.testing.assert_allclose(window.event_times["pulse"], [[0.5012, 0.5012, 1], [0.3825, 0.3825, 1]])
    window._set_preset_editability("pulse", False)
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=pos)
    assert len(window.event_times["pulse"]) == 2


def test_frame_sequence_previews_interval_and_ignores_empty_tiles(qtbot, tmp_path):
    ds = _audio_dataset(Events({"bout": np.array([[0.1, 0.2, 0]])}))
    window = PSV(ds, vr=SequenceReader(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window._viewer_actions["show_sequence"].trigger()
    strip = window.sequence_view
    area = strip.contentsRect()
    window._scrub_video(0.5)
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=area.center())
    window._scrub_video(0.77)
    assert window._pending_event_preview_stop == pytest.approx(0.77)
    pos = QtCore.QPoint(area.left() + round(area.width() * 0.77), area.center().y())
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=pos)
    np.testing.assert_allclose(window.event_times["bout"][-1], [0.5, 0.77, 0])
    strip.images.clear()
    qtbot.mouseClick(strip, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, pos=pos)
    assert window._pending_event_creation() is None
    window.zoom_in_song(None)
    assert strip.active == 4


def test_frame_sequence_uses_each_frames_focal_pose(qtbot, tmp_path):
    ds = _audio_dataset().assign_coords(time=np.arange(100) / 100, nearest_frame=("time", np.arange(100)))
    poses = np.zeros((100, 2, 2, 2))
    poses[:, 0, 1, 0] = 45
    poses[:, 0, 1, 1] = 25 + np.arange(100)
    poses[:, 1, 1, :] = [90, 165]
    poses[50, 0] = np.nan
    ds["poseparts"] = ["head", "thorax"]
    ds["pose_positions_allo"] = (("time", "flies", "poseparts", "coords"), poses, {"spatial_units": "pixels", "pixel_size_mm": 1})
    original = poses.copy()
    window = PSV(ds, vr=SequenceReader(), box_size=40, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.t0 = 500
    window._viewer_actions["show_sequence"].trigger()
    strip = window.sequence_view
    for key in strip.keys:
        if key.index == 50:
            assert (key.x0, key.x1, key.y0, key.y1) == (0, 180, 0, 100)
        else:
            assert (key.x0, key.y0) == (5 + key.index, 25)
    window.change_focal_fly(None)
    assert all((key.x0, key.y0) == (139, 59) for key in strip.keys)
    window.toggle("show_poses", None)
    window.toggle("show_dot", None)
    assert not strip.grab().isNull()
    window.toggle("crop", None)
    assert all(key.x1 == 180 and key.y1 == 100 for key in strip.keys)
    np.testing.assert_array_equal(original, poses)


def test_psv_audio_selection_during_construction_waits_for_views(tmp_path, monkeypatch):
    _app()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: errors.append(error))
    init_spec = views.SpecView.__init__

    def init_spec_with_channel_change(self, model, *args, **kwargs):
        model.cb2.setCurrentIndex(1)
        init_spec(self, model, *args, **kwargs)

    monkeypatch.setattr(views.SpecView, "__init__", init_spec_with_channel_change)
    ds = _audio_dataset()
    ds.song_raw.data[:, 1] = 0.5
    window = PSV(ds, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    try:
        assert not errors, [str(error[1]) for error in errors]
        assert window.current_channel_index == 1
        np.testing.assert_array_equal(window.y, ds.song_raw.data[:, 1])
        window.cb2.setCurrentIndex(0)
        np.testing.assert_array_equal(window.y, ds.song_raw.data[:, 0])
    finally:
        window.close()


def test_psv_audio_selector_switches_v2_audio_sources(tmp_path):
    _app()
    window = PSV(_v2_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))

    labels = [window.cb2.itemText(index) for index in range(window.cb2.count())]
    assert labels == ["audio: Channel 0", "audio: Channel 1", "other: Channel 2"]
    assert window.cb2.isVisible()
    assert window.current_audio_source_name == "audio"
    assert window.current_channel_index == 0
    np.testing.assert_array_equal(window.y, np.arange(6, dtype=float))

    window.cb2.setCurrentIndex(2)

    assert window.current_audio_source_name == "other"
    assert window.current_channel_index == 2
    assert window._current_channel_data_index() == 0
    assert window.fs_song == 500
    np.testing.assert_array_equal(window.x, np.arange(4) / 500)
    np.testing.assert_array_equal(window.y, np.arange(100, 104, dtype=float))

    window.close()


def test_psv_audio_selector_preserves_global_time_with_offsets(tmp_path):
    _app()
    ds = _v2_audio_dataset()
    ds = ds.assign_coords(
        {
            "audio_time": 10.0 + np.arange(6) / 1_000,
            "other_time": 9.998 + np.arange(4) / 500,
        }
    )
    window = PSV(ds, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    window.t0 = 2
    window.cb2.setCurrentIndex(2)

    assert window.current_audio_source_name == "other"
    assert np.isclose(window.t0, 2)
    assert np.isclose(window._sample_seconds(window.t0), 10.002)
    assert window.edit_time.text() == "10.002"

    window.close()


def test_psv_video_selector_switches_v2_video_sources(monkeypatch, qtbot):
    _app()

    class FakeVideoReader:
        frame_rate = 1_000
        frame_width = 5
        frame_height = 4

        def __init__(self, filename):
            self.filename = filename

        def __getitem__(self, index):
            return np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)

    monkeypatch.setattr(gui_app.modern_video, "PyAVVideoReader", FakeVideoReader)
    ds = _v2_audio_dataset()
    ds["camera_video_path"] = xr.DataArray("/tmp/camera.mp4")
    ds["side_video_path"] = xr.DataArray("/tmp/side.mp4")
    ds["camera_frame_time"] = xr.DataArray(np.arange(6) / 1_000, dims=["camera_frame"])
    ds["side_frame_time"] = xr.DataArray(np.arange(6) / 500, dims=["side_frame"])

    window = PSV(ds)

    labels = [window.video_combo.itemText(index) for index in range(window.video_combo.count())]
    assert labels == ["camera", "side"]
    assert window.video_combo.isVisible()
    assert window._active_video_name == "camera"
    assert window.vr.filename == "/tmp/camera.mp4"

    window._viewer_actions["show_sequence"].trigger()
    strip = window.sequence_view
    assert strip.keys[-1].index == 5
    # Switch while the previous camera still has pending thumbnails.
    window.video_combo.setCurrentIndex(1)

    assert window._active_video_name == "side"
    assert window.vr.filename == "/tmp/side.mp4"
    qtbot.waitUntil(lambda: not strip._busy)
    assert strip.keys[-1].index == 2
    assert set(strip.images) == set(strip.keys)
    assert strip._decoder.reader.filename == "/tmp/side.mp4"

    window.close()


def test_import_annotations_merge_refreshes_viewer(monkeypatch):
    _app()
    window = PSV(_audio_dataset(Events({"pulse": np.array([[0.1, 0.1, 0], [0.2, 0.2, 0]])})))

    imported = Events(
        {
            "pulse": np.array([[0.2, 0.2, 0], [0.3, 0.3, 0]]),
            "chirp": np.array([[0.4, 0.5, -1]]),
        }
    )
    monkeypatch.setattr(gui_app.dataset_service, "load_annotation_file", lambda filename: imported)

    window.import_annotations(filename="/tmp/import_annotations.mat", mode="merge")

    assert window.event_times.names == ["pulse", "chirp"]
    assert sorted(map(tuple, window.event_times["pulse"])) == [
        (0.1, 0.1, 0.0),
        (0.2, 0.2, 0.0),
        (0.3, 0.3, 0.0),
    ]
    assert "chirp" in {record.name for record in window.events_table._records_by_id.values()}
    assert "chirp" in {
        window.preset_panel.list_widget.item(row).data(QtCore.Qt.UserRole)
        for row in range(window.preset_panel.list_widget.count())
    }

    window.close()


def test_import_annotations_replace_drops_old_presets(monkeypatch):
    _app()
    window = PSV(_audio_dataset(Events({"old": np.array([[0.1, 0.1, -1]])})))

    imported = Events({"new": np.array([[0.2, 0.3, -1]])})
    monkeypatch.setattr(gui_app.dataset_service, "load_annotation_file", lambda filename: imported)

    window.import_annotations(filename="/tmp/import_annotations.mat", mode="replace")

    assert window.event_times.names == ["new"]
    assert list(window.event_presets) == ["new"]
    assert window.current_event_name == "new"
    assert {record.name for record in window.events_table._records_by_id.values()} == {"new"}

    window.close()


def test_records_from_events_preserves_intervals_and_channels():
    events = Events(
        {
            "pulse": np.array([[0.1, 0.1, 2]]),
            "song": np.array([[0.2, 0.4, -1]]),
        }
    )

    records = records_from_events(events)

    assert [record.name for record in records] == ["pulse", "song"]
    assert records[0].duration_seconds == 0
    assert records[0].channel == 2
    assert records[1].duration_seconds == 0.2


def test_records_from_events_time_range_preserves_original_indices():
    events = Events({"pulse": np.array([[0.0, 0.0, -1], [1.0, 1.1, -1], [2.0, 2.1, -1]])})

    records = records_from_events(events, start_seconds=0.9, stop_seconds=1.2)

    assert [record.id for record in records] == ["pulse\x1f1"]
    assert records[0].index == 1


def test_records_from_events_channel_filter_preserves_original_indices():
    events = Events({"pulse": np.array([[0.0, 0.0, 0], [1.0, 1.1, 1], [2.0, 2.1, -1]])})

    records = records_from_events(events, channel_filter=1)

    assert [record.id for record in records] == ["pulse\x1f1"]
    assert records[0].index == 1
    assert records[0].channel == 1


def test_events_table_selects_overlapping_visible_range():
    _app()
    events = Events(
        {
            "early": np.array([[0.1, 0.2, -1]]),
            "visible": np.array([[1.0, 1.4, -1]]),
            "late": np.array([[3.0, 3.1, -1]]),
        }
    )
    widget = EventsTableWidget()
    widget.set_events(events)

    widget.select_overlapping_range(0.9, 1.1)

    selected = widget.selected_records()
    assert [record.name for record in selected] == ["visible"]


def test_table_follow_audio_view_toggle_restores_full_table(monkeypatch):
    _app()
    events = Events(
        {
            "early": np.array([[0.1, 0.2, -1]]),
            "visible": np.array([[1.0, 1.4, -1]]),
            "late": np.array([[3.0, 3.1, -1]]),
        }
    )
    window = PSV(_audio_dataset(events))
    window.x = np.array([0.9, 1.1])
    window.events_table.window_filter_checkbox.setChecked(False)
    window._refresh_event_widgets(sync_table_to_view=False)
    assert _table_row_count(window.events_table) == 3
    selected_before = window.events_table.selected_records()
    table_refreshes = []
    original_set_events = window.events_table.set_events

    def counted_set_events(*args, **kwargs):
        table_refreshes.append(True)
        return original_set_events(*args, **kwargs)

    monkeypatch.setattr(window.events_table, "set_events", counted_set_events)

    window._refresh_event_widgets(sync_table_to_view=True)

    assert table_refreshes == []
    assert _table_row_count(window.events_table) == 3
    assert window.events_table.selected_records() == selected_before

    window.events_table.window_filter_checkbox.setChecked(True)
    assert table_refreshes == [True]
    assert _table_row_count(window.events_table) == 1
    assert [record.name for record in window.events_table.selected_records()] == ["visible"]

    window.events_table.window_filter_checkbox.setChecked(False)
    assert table_refreshes == [True, True]
    assert _table_row_count(window.events_table) == 3
    assert [record.name for record in window.events_table.selected_records()] == ["visible"]

    window.x = np.array([2.9, 3.2])
    window._refresh_event_widgets(sync_table_to_view=True)
    assert table_refreshes == [True, True]
    assert _table_row_count(window.events_table) == 3

    window.events_table.window_filter_checkbox.setChecked(True)
    assert table_refreshes == [True, True, True]
    assert _table_row_count(window.events_table) == 1
    assert [record.name for record in window.events_table.selected_records()] == ["late"]

    window.close()


def test_events_table_can_select_multiple_overlapping_rows():
    _app()
    events = Events(
        {
            "a": np.array([[1.0, 2.0, -1]]),
            "b": np.array([[1.5, 1.6, -1]]),
            "c": np.array([[4.0, 4.1, -1]]),
        }
    )
    widget = EventsTableWidget()
    widget.set_events(events)

    widget.select_overlapping_range(1.25, 1.75)

    assert sorted(record.name for record in widget.selected_records()) == ["a", "b"]


@pytest.mark.parametrize("column", range(5))
@pytest.mark.parametrize("start, stop", [(0.65, 0.65), (0.65, 0.7), (0.4, 0.8)])
def test_table_single_click_centers_and_double_click_edits_annotation(tmp_path, qtbot, column, start, stop):
    window = PSV(
        _audio_dataset(Events({"song": np.array([[0.1, 0.15, -1], [start, stop, -1]])})),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )
    qtbot.addWidget(window)
    window.show()
    window.events_table.window_filter_checkbox.setChecked(False)
    window.span = 200
    window.t0 = 200
    table = window.events_table.table
    table.sortByColumn(window.events_table._COL_START, QtCore.Qt.DescendingOrder)
    index = table.model().index(0, column)
    position = table.visualRect(index).center()

    qtbot.mouseClick(table.viewport(), QtCore.Qt.LeftButton, pos=position)
    center = (start + stop) / 2
    assert window._sample_seconds(window.t0) == pytest.approx(center)
    assert np.mean(window.slice_view.getViewBox().viewRange()[0]) == pytest.approx(center, abs=0.001)
    assert window.span >= (stop - start) * window.fs_song
    assert _table_row_count(window.events_table) == 2
    assert table.state() != QtWidgets.QAbstractItemView.EditingState

    qtbot.mouseDClick(table.viewport(), QtCore.Qt.LeftButton, pos=position)

    assert table.currentIndex() == index
    assert (table.state() == QtWidgets.QAbstractItemView.EditingState) == (column < 3)
    if column < 3:
        editor_type = QtWidgets.QComboBox if column == 0 else QtWidgets.QLineEdit
        assert isinstance(table.indexWidget(index), editor_type)


@pytest.mark.parametrize("linked", [False, True])
def test_table_activation_centers_clicked_annotation_with_multiple_selected(tmp_path, qtbot, linked):
    window = PSV(
        _audio_dataset(Events({"song": np.array([[0.42, 0.43, -1], [0.55, 0.56, -1]])})),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )
    qtbot.addWidget(window)
    window.events_table.window_filter_checkbox.setChecked(False)
    window.span = 200
    window.t0 = 500
    window.events_table.window_filter_checkbox.setChecked(linked)
    window.events_table.select_ids(["song\x1f0", "song\x1f1"])
    row = window.events_table._model.row_for_record_id("song\x1f1")

    window.events_table.table.clicked.emit(window.events_table._model.index(row, 0))

    assert window._sample_seconds(window.t0) == pytest.approx(0.555)


def test_events_table_scrolls_100000_rows_without_rebuilding(qtbot, monkeypatch):
    widget = EventsTableWidget()
    qtbot.addWidget(widget)
    starts = np.arange(100_000, dtype=float) / 10
    widget.set_events(Events({"song": np.column_stack((starts, starts + 0.05, np.full(len(starts), -1)))}))
    widget.resize(900, 400)
    widget.show()
    QtWidgets.QApplication.processEvents()
    table = widget.table
    scrollbar = table.verticalScrollBar()
    calls = []
    original_data = table.model().data

    def counted_data(*args, **kwargs):
        calls.append(True)
        return original_data(*args, **kwargs)

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("Scrolling must not rebuild the event table")

    monkeypatch.setattr(table.model(), "data", counted_data)
    monkeypatch.setattr(table.model(), "set_records", unexpected_rebuild)
    for fraction in (0.25, 0.5, 0.75, 1):
        calls.clear()
        scrollbar.setValue(int(fraction * scrollbar.maximum()))
        table.viewport().repaint()
        QtWidgets.QApplication.processEvents()
        assert 0 < len(calls) < 5_000

    assert table.indexAt(table.viewport().rect().bottomLeft()).row() == 99_999
    before = scrollbar.value()
    position = QtCore.QPointF(table.viewport().rect().center())
    wheel = QtGui.QWheelEvent(
        position, QtCore.QPointF(table.viewport().mapToGlobal(position.toPoint())),
        QtCore.QPoint(), QtCore.QPoint(0, 120), QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False,
    )
    QtWidgets.QApplication.sendEvent(table.viewport(), wheel)
    QtWidgets.QApplication.processEvents()
    assert scrollbar.value() < before


def test_events_table_f2_still_edits_cells(qtbot):
    widget = EventsTableWidget()
    qtbot.addWidget(widget)
    widget.set_events(Events({"song": np.array([[0.1, 0.2, -1]])}))
    widget.show()
    table = widget.table
    table.setCurrentIndex(table.model().index(0, widget._COL_START))
    widget.activateWindow()
    table.setFocus()
    qtbot.waitUntil(table.hasFocus)

    qtbot.keyClick(table, QtCore.Qt.Key_F2)

    assert table.state() == QtWidgets.QAbstractItemView.EditingState


def test_events_table_defaults_to_start_time_sort():
    _app()
    events = Events(
        {
            "late": np.array([[3.0, 3.1, -1]]),
            "early": np.array([[0.1, 0.2, -1]]),
        }
    )
    widget = EventsTableWidget()
    widget.set_events(events)

    assert _table_text(widget, 0, widget._COL_START) == "0.100"


def test_events_table_displays_time_to_millisecond_precision():
    _app()
    widget = EventsTableWidget()
    widget.set_events(Events({"pulse": np.array([[0.10049, 0.20051, -1]])}))
    model = widget.table.model()

    assert _table_text(widget, 0, widget._COL_START) == "0.100"
    assert _table_text(widget, 0, widget._COL_STOP) == "0.201"
    assert _table_text(widget, 0, widget._COL_DURATION) == "0.100"
    assert model.index(0, widget._COL_START).data(QtCore.Qt.EditRole) == "0.100490"
    assert model.index(0, widget._COL_STOP).data(QtCore.Qt.EditRole) == "0.200510"


def test_events_table_channel_filter_uses_exact_channel():
    _app()
    widget = EventsTableWidget()
    events = Events({"pulse": np.array([[0.1, 0.1, -1], [0.2, 0.2, 0], [0.3, 0.3, 1]])})

    widget.set_events(events, channel_filter=0)

    assert _table_row_count(widget) == 1
    assert _table_text(widget, 0, widget._COL_CHANNEL) == "0"
    assert widget._record_id_for_row(0) == "pulse\x1f1"


def test_events_table_type_column_uses_delegate_editor():
    _app()
    widget = EventsTableWidget()
    events = Events(
        {
            "pulse": np.array([[0.1, 0.1, -1], [0.2, 0.2, -1], [0.3, 0.3, -1]]),
            "song": np.zeros((0, 3)),
        }
    )
    changed = []
    widget.type_changed.connect(lambda records, name: changed.append(([record.id for record in records], name)))

    widget.set_events(events)

    assert _table_row_count(widget) == 3
    delegate = widget.table.itemDelegateForColumn(widget._COL_TYPE)
    index = widget.table.model().index(0, widget._COL_TYPE)
    assert widget.table.indexWidget(index) is None
    editor = delegate.createEditor(widget.table, QtWidgets.QStyleOptionViewItem(), index)
    assert isinstance(editor, QtWidgets.QComboBox)

    delegate.setEditorData(editor, index)
    editor.setCurrentText("song")
    delegate.setModelData(editor, widget.table.model(), index)

    assert changed == [(["pulse\x1f0"], "song")]
    editor.deleteLater()


def test_events_table_time_edit_emits_change_and_rejects_invalid_value():
    _app()
    widget = EventsTableWidget()
    widget.set_events(Events({"pulse": np.array([[0.1, 0.2, -1]])}))
    changed = []
    widget.time_changed.connect(
        lambda record, start, stop, edge: changed.append((record.id, start, stop, edge))
    )
    model = widget.table.model()
    start_index = model.index(0, widget._COL_START)

    assert model.setData(start_index, "0.15", QtCore.Qt.EditRole)
    assert not model.setData(start_index, "bad", QtCore.Qt.EditRole)

    assert changed == [("pulse\x1f0", 0.15, 0.2, "start")]


def test_events_table_model_sorts_type_and_channel_columns():
    _app()
    widget = EventsTableWidget()
    widget.set_events(
        Events(
            {
                "b": np.array([[0.1, 0.2, 2]]),
                "a": np.array([[0.2, 0.3, 0]]),
                "c": np.array([[0.3, 0.4, 1]]),
            }
        )
    )

    widget.table.sortByColumn(widget._COL_TYPE, QtCore.Qt.AscendingOrder)
    assert _table_text(widget, 0, widget._COL_TYPE) == "a"

    widget.table.sortByColumn(widget._COL_CHANNEL, QtCore.Qt.DescendingOrder)
    assert _table_text(widget, 0, widget._COL_CHANNEL) == "2"


def test_event_bars_drag_mode_resizes_interval_edges():
    _app()
    widget = EventBarsView()
    widget.setXRange(0, 10, padding=0)
    record = EventRecord("song\x1f0", "song", 0, 1.0, 3.0, -1)

    assert widget._drag_mode(record, 1.01) == "resize_start"
    assert widget._drag_mode(record, 2.0) == "move"
    assert widget._drag_mode(record, 2.99) == "resize_stop"


def test_event_bars_drag_mode_moves_locked_duration_events():
    _app()
    widget = EventBarsView()
    widget.setXRange(0, 10, padding=0)
    record = EventRecord("song\x1f0", "song", 0, 1.0, 3.0, -1)
    widget._locked_duration_ids = {record.id}

    assert widget._drag_mode(record, 1.01) == "move"
    assert widget._drag_mode(record, 2.99) == "move"


def test_event_timeline_can_hide_embedded_waveform():
    _app()
    widget = EventTimelineWidget(show_waveform=False)

    widget.set_waveform(np.array([1.0, 2.0]), np.array([0.0, 1.0]))

    assert widget.waveform is None
    assert widget.splitter is None
    assert np.allclose(widget.events.viewRange()[0], [1.0, 2.0])


def test_preset_panel_emits_selection_and_formats_fixed_duration():
    _app()
    panel = EventPresetPanel()
    selected = []
    panel.selection_changed.connect(selected.append)
    panel.set_presets([EventTypePreset("pulse", fixed_duration=True, duration_seconds=0.0)], selected_name="pulse")

    assert panel.current_name() == "pulse"
    assert panel.list_widget.item(0).text() == ""
    row = panel.list_widget.itemWidget(panel.list_widget.item(0))
    assert row.name_label.text() == "pulse"
    assert "fixed 0s" in row.detail_label.text()
    assert panel.title_label.text() == "Annotations"


def test_preset_panel_context_menu_targets_clicked_annotation(monkeypatch):
    app = _app()
    panel = EventPresetPanel()
    edits, deletes = [], []
    panel.edit_requested.connect(edits.append)
    panel.delete_requested.connect(deletes.append)
    panel.set_presets([EventTypePreset("pulse"), EventTypePreset("song")], selected_name="pulse")
    panel.show()
    app.processEvents()
    row = panel.list_widget.itemWidget(panel.list_widget.item(1))

    for action_index in (0, 1):
        panel.set_current_name("pulse")

        def execute(menu, position):
            assert [action.text() for action in menu.actions()] == ["Edit", "Delete"]
            assert panel.current_name() == "song"
            menu.actions()[action_index].trigger()

        monkeypatch.setattr(QtWidgets.QMenu, "exec_", execute)
        label = row.name_label
        position = label.rect().center()
        event = QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Mouse, position, label.mapToGlobal(position)
        )
        app.sendEvent(label, event)

    assert edits == ["song"]
    assert deletes == [["song"]]
    panel.close()


def test_preset_panel_context_menu_ignores_empty_space_and_placeholder(monkeypatch):
    app = _app()
    panel = EventPresetPanel()
    menus = []
    monkeypatch.setattr(QtWidgets.QMenu, "exec_", lambda *args: menus.append(True))
    panel.resize(300, 400)
    panel.show()
    panel.set_presets([])
    app.processEvents()
    panel.list_widget.customContextMenuRequested.emit(panel.list_widget.visualItemRect(panel.list_widget.item(0)).center())
    panel.set_presets([EventTypePreset("pulse")])
    app.processEvents()
    panel.list_widget.customContextMenuRequested.emit(panel.list_widget.viewport().rect().bottomRight())

    assert menus == []
    panel.close()


def test_thresholding_panel_syncs_values_and_emits_changes():
    _app()
    panel = ThresholdingPanel()
    threshold_changes = []
    envelope_changes = []
    min_distance_changes = []
    duration_filter_changes = []
    duration_range_changes = []
    bandpass_filter_changes = []
    bandpass_range_changes = []
    generated = []
    panel.threshold_changed.connect(threshold_changes.append)
    panel.envelope_std_changed.connect(envelope_changes.append)
    panel.min_distance_changed.connect(min_distance_changes.append)
    panel.duration_filter_changed.connect(duration_filter_changes.append)
    panel.duration_range_changed.connect(duration_range_changes.append)
    panel.bandpass_filter_changed.connect(bandpass_filter_changes.append)
    panel.bandpass_range_changed.connect(bandpass_range_changes.append)
    panel.generate_requested.connect(lambda: generated.append(True))

    panel.set_limits(duration_max=2.0, frequency_max=500.0)
    panel.set_values(
        threshold=0.25,
        envelope_std=0.003,
        min_distance=0.04,
        duration_enabled=True,
        duration_range=(0.05, 0.25),
        bandpass_enabled=True,
        bandpass_range=(100.0, 300.0),
    )
    panel.threshold_spin.setValue(0.5)
    panel.envelope_std_spin.setValue(0.006)
    panel.min_distance_spin.setValue(0.08)
    panel.duration_checkbox.setChecked(False)
    panel.duration_range.setValue([0.1, 0.4])
    panel.bandpass_checkbox.setChecked(False)
    panel.bandpass_range.setValue([150.0, 250.0])
    panel.generate_button.click()

    assert panel.threshold_spin.value() == 0.5
    assert panel.envelope_std_spin.value() == 0.006
    assert panel.min_distance_spin.value() == 0.08
    assert panel.duration_range.value() == [0.1, 0.4]
    assert panel.bandpass_range.value() == [150.0, 250.0]
    assert threshold_changes[-1] == 0.5
    assert envelope_changes[-1] == 0.006
    assert min_distance_changes[-1] == 0.08
    assert duration_filter_changes[-1] is False
    assert duration_range_changes[-1] == [0.1, 0.4]
    assert bandpass_filter_changes[-1] is False
    assert bandpass_range_changes[-1] == [150.0, 250.0]
    assert generated == [True]


def test_waveform_pane_draws_threshold_overlay_only_when_enabled():
    _app()
    widget = WaveformPane()
    x = np.linspace(0, 1, 100)
    y = np.sin(2 * np.pi * x)
    envelope = np.abs(y)

    widget.set_waveform(x, y)
    widget.set_threshold_data(x, envelope, enabled=True, threshold=0.4)
    env_x, env_y = widget._threshold_curve.getData()

    assert widget.threshold == 0.4
    assert widget.threshold_line in widget.getPlotItem().items
    assert widget._threshold_curve in widget.getPlotItem().items
    assert np.allclose(env_x, x)
    assert np.allclose(env_y, envelope)

    widget.set_threshold_data(None, None, enabled=False)

    assert widget.threshold_line not in widget.getPlotItem().items
    assert widget._threshold_curve not in widget.getPlotItem().items


def test_threshold_duration_mode_adds_interval_events():
    window = PSV.__new__(PSV)
    window.STOP = True
    window.event_times = Events({"song": np.zeros((0, 3))})
    window.event_presets = {"song": EventTypePreset("song", fixed_duration=False)}
    window._current_event_name = "song"
    window.fs_song = 100
    window.tmax = 1_000
    window.x = np.arange(8) / window.fs_song
    window.envelope = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    window.thres_value = 0.5
    window.thres_min_dist = 0.011
    window.thres_duration_enabled = True
    window.thres_duration_min = 0.05
    window.thres_duration_max = 0.1
    window.slice_view = type("SliceView", (), {"threshold": 0.5})()
    window.update_xy = lambda: None

    window.threshold(None)

    np.testing.assert_allclose(window.event_times["song"], [[0.01, 0.07, -1.0]])


def test_threshold_bandpass_filters_signal_before_envelope():
    window = PSV.__new__(PSV)
    window.fs_song = 1_000
    seconds = np.arange(0.0, 2.0, 1 / window.fs_song)
    low = np.sin(2 * np.pi * 20 * seconds)
    high = np.sin(2 * np.pi * 200 * seconds)
    window.y = low + high
    window.thres_bandpass_enabled = True
    window.thres_bandpass_low = 150.0
    window.thres_bandpass_high = 250.0

    filtered = window._threshold_signal()
    core = slice(200, -200)

    assert np.corrcoef(filtered[core], high[core])[0, 1] > 0.9
    assert abs(np.corrcoef(filtered[core], low[core])[0, 1]) < 0.2


def test_waveform_pane_overlays_channel_selector_for_multichannel_audio_only():
    _app()
    widget = WaveformPane()

    widget.set_channels(["Merged channels", "Channel 0"], show_selector=False)

    assert widget.channel_combo.isHidden()

    widget.set_channels(["Merged channels", "Channel 0", "Channel 1"], show_selector=True)

    assert not widget.channel_combo.isHidden()
    assert widget.channel_combo.count() == 3
    assert widget.channel_combo.currentText() == "Merged channels"
    assert widget.channel_combo.isEnabled()
    assert widget.channel_combo.x() < widget.settings_button.x()
    widget.close()


def test_waveform_settings_dialog_merges_display_and_audio_settings_live():
    _app()
    widget = WaveformPane()
    widget.set_audio_settings(AudioChannelSettings())
    audio_changes = []
    widget.audio_settings_changed.connect(audio_changes.append)
    yranges = []
    widget.setYRange = lambda ymin, ymax, padding=0: yranges.append((ymin, ymax, padding))
    widget.set_waveform(
        np.array([0.0, 1.0]),
        np.array([-0.25, 0.5]),
        y_other=np.array([[10.0], [20.0]]),
    )
    dialog = WaveformSettingsDialog(widget)

    assert widget.settings_button.objectName() == "waveformSettingsButton"
    assert widget.settings_button.size() == QtCore.QSize(22, 22)
    assert dialog.auto_limits_source_group.isEnabled()
    assert not dialog.fixed_limits_group.isEnabled()
    color_index = dialog.color_combo.findData("#ff6a74")
    dialog.color_combo.setCurrentIndex(color_index)
    dialog.auto_limits_checkbox.setChecked(False)
    assert not dialog.auto_limits_source_group.isEnabled()
    assert dialog.fixed_limits_group.isEnabled()
    dialog.lower_spin.setValue(-2.0)
    dialog.upper_spin.setValue(3.0)

    assert widget.waveform_color == "#ff6a74"
    assert widget.waveform_y_limits == (-2.0, 3.0)
    assert yranges[-1] == (-2.0, 3.0, 0)

    dialog.auto_limits_checkbox.setChecked(True)

    assert widget.waveform_y_limits is None

    assert dialog.audio_settings() == AudioChannelSettings(waveform_all=True, events_all=True, playback_all=False)

    dialog.waveform_current_radio.setChecked(True)
    dialog.scale_y_current_radio.setChecked(True)
    dialog.events_current_radio.setChecked(True)
    dialog.playback_all_radio.setChecked(True)

    assert dialog.audio_settings() == AudioChannelSettings(
        waveform_all=False,
        events_all=False,
        playback_all=True,
        scale_y_all=False,
    )
    assert widget.audio_settings == AudioChannelSettings(
        waveform_all=False,
        events_all=False,
        playback_all=True,
        scale_y_all=False,
    )
    assert audio_changes[-1] == AudioChannelSettings(
        waveform_all=False,
        events_all=False,
        playback_all=True,
        scale_y_all=False,
    )
    assert yranges[-1][1] < 1.0
    dialog.close()
    widget.close()


def test_waveform_settings_dialog_is_singleton():
    app = _app()
    widget = WaveformPane()

    widget._open_settings_dialog()
    dialog = widget._settings_dialog
    widget._open_settings_dialog()

    assert widget._settings_dialog is dialog

    dialog.reject()
    app.processEvents()

    assert widget._settings_dialog is None
    widget.close()


def test_preset_panel_emits_row_and_global_layer_toggles():
    _app()
    panel = EventPresetPanel()
    visibility_changes = []
    editability_changes = []
    all_visibility_changes = []
    all_editability_changes = []
    panel.visibility_changed.connect(lambda name, visible: visibility_changes.append((name, visible)))
    panel.editability_changed.connect(lambda name, editable: editability_changes.append((name, editable)))
    panel.visibility_all_changed.connect(all_visibility_changes.append)
    panel.editability_all_changed.connect(all_editability_changes.append)

    panel.set_presets(
        [
            EventTypePreset("pulse", visible=True, editable=True),
            EventTypePreset("song", visible=False, editable=False),
        ],
        selected_name="pulse",
    )
    row = panel.list_widget.itemWidget(panel.list_widget.item(0))

    row.visibility_button.click()
    row.editability_button.click()
    panel.visibility_all_button.click()
    panel.editability_all_button.click()

    assert visibility_changes == [("pulse", False)]
    assert editability_changes == [("pulse", False)]
    assert all_visibility_changes == [True]
    assert all_editability_changes == [True]


def test_preset_panel_supports_extended_selection_and_delete(qtbot, monkeypatch):
    panel = EventPresetPanel()
    qtbot.addWidget(panel)
    panel.resize(300, 400)
    panel.show()
    panel.activateWindow()
    qtbot.waitUntil(panel.isActiveWindow)
    panel.selection_changed.connect(panel.set_current_name)
    deletes = []
    panel.delete_requested.connect(deletes.append)
    presets = [EventTypePreset(name) for name in ("pulse", "song", "call", "noise")]
    panel.set_presets(presets, selected_name="noise")
    panel.set_presets(presets, selected_name="song")
    list_widget = panel.list_widget
    labels = [list_widget.itemWidget(list_widget.item(row)).name_label for row in range(list_widget.count())]

    qtbot.mouseClick(labels[0], QtCore.Qt.LeftButton)
    qtbot.mouseClick(labels[2], QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier)
    qtbot.mouseClick(labels[1], QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier)
    assert panel.current_name() == "song"

    monkeypatch.setattr(QtWidgets.QMenu, "exec_", lambda menu, _position: menu.actions()[1].trigger())
    position = list_widget.visualItemRect(list_widget.item(0)).center()
    qtbot.mouseClick(labels[0], QtCore.Qt.RightButton)
    list_widget.customContextMenuRequested.emit(position)
    assert set(deletes.pop()) == {"pulse", "call"}

    list_widget.setFocus()
    qtbot.waitUntil(list_widget.hasFocus)
    qtbot.keyClick(list_widget, QtCore.Qt.Key_A, QtCore.Qt.ControlModifier)
    assert len(list_widget.selectedItems()) == len(presets)
    qtbot.keyClick(list_widget, QtCore.Qt.Key_Backspace)
    assert set(deletes.pop()) == {"pulse", "song", "call", "noise"}

    qtbot.mouseClick(labels[0], QtCore.Qt.LeftButton)
    qtbot.keyClick(list_widget, QtCore.Qt.Key_Down, QtCore.Qt.ShiftModifier)
    qtbot.keyClick(list_widget, QtCore.Qt.Key_Delete)
    assert set(deletes.pop()) == {"pulse", "song"}

    list_widget.clearSelection()
    assert not panel.delete_button.isEnabled()
    list_widget.selectAll()
    panel.set_presets([])
    qtbot.keyClick(list_widget, QtCore.Qt.Key_Delete)
    assert not panel.delete_button.isEnabled()
    assert not deletes


@pytest.mark.parametrize("in_project", [False, True])
def test_psv_deletes_selected_annotation_types_together(tmp_path, qtbot, monkeypatch, in_project):
    events = Events({"pulse": [[0.1, 0.1, -1]], "song": [[0.2, 0.3, -1]], "call": [[0.4, 0.5, -1]]})
    window = PSV(_audio_dataset(events), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    if in_project:
        recordings = [
            project.Recording(name, {"path": str(tmp_path / f"{name}.wav")}, annotations=Events(events))
            for name in ("first", "second")
        ]
        window.project = project.Project(recordings, {"version": 1})
        window.current_recording_name = "first"
        window._switching_project = True

    prompts = []
    answer = QtWidgets.QMessageBox.No

    def confirm(_parent, _title, message, *_buttons):
        prompts.append(message)
        return answer

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", confirm)
    panel = window.preset_panel
    for row in range(panel.list_widget.count()):
        item = panel.list_widget.item(row)
        item.setSelected(item.data(QtCore.Qt.UserRole) != "call")

    window.update_xy()
    panel.delete_button.click()
    assert len(prompts) == 1
    assert "2 annotation types" in prompts[0]
    assert ("across all recordings" in prompts[0]) == in_project
    assert set(window.event_times.names) == {"pulse", "song", "call"}

    answer = QtWidgets.QMessageBox.Yes
    panel.delete_button.click()
    assert len(prompts) == 2
    assert window.event_times.names == ["call"]
    assert set(window.event_presets) == {"call"}
    assert window.current_event_name == "call"
    if in_project:
        assert all(recording.annotations.names == ["call"] for recording in recordings)

    panel.delete_button.click()
    assert window.event_times.names == []
    assert window.current_event_name is None
    assert not panel.delete_button.isEnabled()
    if in_project:
        assert all(recording.annotations.names == [] for recording in recordings)


def test_events_table_locks_rows_by_event_name():
    _app()
    widget = EventsTableWidget()
    widget.set_events(Events({"pulse": np.array([[0.1, 0.1, -1]])}), locked_event_names=["pulse"])

    model = widget.table.model()
    index = widget.table.model().index(0, widget._COL_TYPE)
    delegate = widget.table.itemDelegateForColumn(widget._COL_TYPE)
    start_index = widget.table.model().index(0, widget._COL_START)

    assert widget.table.indexWidget(index) is None
    assert not (model.flags(index) & QtCore.Qt.ItemIsEditable)
    assert delegate.createEditor(widget.table, QtWidgets.QStyleOptionViewItem(), index) is None
    assert not (model.flags(start_index) & QtCore.Qt.ItemIsEditable)


def test_events_table_type_editor_changes_selection_from_start_of_edit():
    _app()
    widget = EventsTableWidget()
    widget.set_events(
        Events(
            {
                "pulse": np.array([[0.1, 0.1, -1], [0.2, 0.2, -1]]),
                "song": np.zeros((0, 3)),
            }
        )
    )
    changed = []
    widget.type_changed.connect(lambda records, name: changed.append(([record.id for record in records], name)))
    selected_ids = ["pulse\x1f0", "pulse\x1f1"]
    widget.select_ids(selected_ids)
    index = widget.table.model().index(0, widget._COL_TYPE)
    delegate = widget.table.itemDelegateForColumn(widget._COL_TYPE)
    editor = delegate.createEditor(widget.table, QtWidgets.QStyleOptionViewItem(), index)
    assert isinstance(editor, QtWidgets.QComboBox)

    delegate.setEditorData(editor, index)
    widget.select_ids(["pulse\x1f0"])
    editor.setCurrentText("song")
    delegate.setModelData(editor, widget.table.model(), index)

    assert changed == [(selected_ids, "song")]
    editor.deleteLater()


def test_waveform_pane_updates_playhead():
    _app()
    widget = WaveformPane()
    widget.set_waveform(np.array([1.0, 2.0]), np.array([0.0, 1.0]))

    widget.set_playhead(1.5)

    assert widget._playhead.value() == 1.5


def test_waveform_draws_amplitude_tick_labels_inside_plot(qtbot):
    widget = WaveformPane()
    qtbot.addWidget(widget)
    widget.resize(600, 160)
    widget.set_waveform(np.array([1.0, 2.0]), np.array([-0.01, 0.01]))
    widget.show()
    QtWidgets.QApplication.processEvents()

    axis = widget.getAxis("left")
    assert "0" in _drawn_inside_y_tick_labels(axis)
    assert "x0.001" in axis.label.toPlainText()


def test_waveform_pane_overlays_other_channels_behind_primary():
    _app()
    widget = WaveformPane()
    yranges = []
    widget.setYRange = lambda ymin, ymax, padding=0: yranges.append((ymin, ymax, padding))

    widget.set_waveform(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    selected_range = yranges[-1]

    widget.set_waveform(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 0.0]),
        y_other=np.array([[1.0, 2.0], [0.5, 1.5], [0.0, 1.0]]),
    )
    all_range = yranges[-1]
    widget.set_waveform(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 0.0]),
        y_other=np.array([[1.0, 2.0], [0.5, 1.5], [0.0, 1.0]]),
        scale_y_all=False,
    )
    selected_with_overlay_range = yranges[-1]

    assert len(widget._other_curves) == 2
    assert all(curve.zValue() < widget._curve.zValue() for curve in widget._other_curves)
    assert selected_range[1] < 1.1
    assert all_range[1] > 2.0
    assert selected_with_overlay_range[1] < 1.1


def test_waveform_pane_uses_continuous_trace_below_four_seconds():
    _app()
    widget = WaveformPane()
    calls = []
    widget._curve.setData = lambda *args, **kwargs: calls.append((args, kwargs))

    widget.set_waveform(np.linspace(0.0, 1.0, 10_000), np.sin(np.linspace(0.0, 100.0, 10_000)))

    assert len(calls[-1][0][0]) == 10_000
    assert calls[-1][1]["connect"] == "finite"


def test_waveform_pane_samples_only_background_channels():
    _app()
    widget = WaveformPane()
    x = np.arange(20) / 10
    y = np.arange(20, dtype=float)
    y_other = np.column_stack([y * 2, y * 3])

    for step in [2, 4]:
        widget.set_waveform(x, y, y_other=y_other, background_step=step)
        np.testing.assert_array_equal(widget._curve.getData()[0], x)
        np.testing.assert_array_equal(widget._curve.getData()[1], y)
        for channel, curve in enumerate(widget._other_curves):
            np.testing.assert_array_equal(curve.getData()[0], x[::step])
            np.testing.assert_array_equal(curve.getData()[1], y_other[::step, channel])
        np.testing.assert_array_equal(widget._last_waveform_y_other, y_other)


def test_psv_uses_master_background_stride_when_zoomed_out(tmp_path):
    _app()
    ds = _audio_dataset().reindex(sampletime=np.arange(8000) / 1000, fill_value=0)
    window = PSV(ds, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    window.span = 4000
    window.t0 = 4000

    assert window.step == 2
    background_x, background_y = window.slice_view._other_curves[0].getData()
    np.testing.assert_array_equal(background_x, window.x[::4])
    np.testing.assert_array_equal(background_y, window.y_other[::4, 0])
    window.close()


def test_waveform_pane_uses_overview_pairs_at_four_seconds():
    _app()
    widget = WaveformPane()
    calls = []
    widget._curve.setData = lambda *args, **kwargs: calls.append((args, kwargs))

    widget.set_waveform(
        np.linspace(0.0, 4.0, 10_000),
        np.sin(np.linspace(0.0, 100.0, 10_000)),
        max_points=1000,
    )

    assert len(calls[-1][0][0]) == 2000
    assert calls[-1][1]["connect"] == "pairs"


def test_preset_selection_sets_current_event_without_top_combo():
    window = PSV.__new__(PSV)
    window.event_times = Events({"pulse": np.array([[0.1, 0.1, -1]]), "song": np.array([[0.2, 0.3, -1]])})
    window._current_event_name = "pulse"
    updates = []
    window.update_xy = lambda: updates.append(True)

    window._on_preset_selected("song")

    assert window.current_event_name == "song"
    assert updates == [True]


def test_no_events_warning_add_button_opens_preset_dialog(monkeypatch):
    _app()
    window = PSV.__new__(PSV)
    window.event_times = Events({})
    window._current_event_name = None
    calls = []
    warning_instances = []

    class Warning:
        def __init__(self, parent=None):
            self.parent = parent
            self.button = object()
            warning_instances.append(self)

        def exec(self):
            return None

        def clickedButton(self):
            return self.button

    monkeypatch.setattr(gui_app, "NoEventsRegisteredWarning", Warning)
    window._create_preset_from_panel = lambda: calls.append("create")

    window.on_trace_clicked(0.5, QtCore.Qt.MouseButton.LeftButton)

    assert warning_instances[0].parent is window
    assert calls == ["create"]


def test_numeric_event_shortcut_sets_current_event_without_top_combo():
    window = PSV.__new__(PSV)
    window.event_times = Events({"pulse": np.array([[0.1, 0.1, -1]]), "song": np.array([[0.2, 0.3, -1]])})
    window.eventList = [(0, "pulse"), (1, "song")]
    window._current_event_name = "pulse"
    refreshed = []
    updates = []
    window._refresh_preset_panel = lambda selected_name=None: refreshed.append(selected_name)
    window.update_xy = lambda: updates.append(True)

    window.change_event_type("2")

    assert window.current_event_name == "song"
    assert refreshed[-1] == "song"
    assert updates[-1] is True


def test_visible_event_times_filters_hidden_presets():
    window = PSV.__new__(PSV)
    window.event_times = Events({"pulse": np.array([[0.1, 0.1, -1]]), "song": np.array([[0.2, 0.3, -1]])})
    window.event_presets = {
        "pulse": EventTypePreset("pulse", visible=False),
        "song": EventTypePreset("song", visible=True),
    }

    visible = window._visible_event_times()

    assert visible.names == ["song"]


def test_selected_channel_event_filter_is_exact(qtbot, tmp_path):
    ds = _audio_dataset(Events({"pulse": [[0, 0, -1], [0, 0, 0], [0, 0, 1]], "click": []}))
    ds["song"] = ds.song_raw.mean("channels", keep_attrs=True)
    window = PSV(ds, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.audio_channel_settings = AudioChannelSettings(events_all=False)
    window.cb2.setCurrentText("Channel 0")

    record = window._event_at_trace_position(0)
    assert record.index == 1
    window._on_events_table_type_changed([record], "click")
    np.testing.assert_array_equal(window.event_times["click"], [[0, 0, 0]])
    np.testing.assert_array_equal(window.event_times["pulse"][:, 2], [-1, 1])

    window.cb2.setCurrentText("Merged channels")
    window._on_events_table_delete([window._event_at_trace_position(0)])
    np.testing.assert_array_equal(window.event_times["pulse"][:, 2], [1])


def test_locked_preset_blocks_timeline_creation():
    window = PSV.__new__(PSV)
    window.event_times = Events({"pulse": np.zeros((0, 3))})
    window.event_presets = {"pulse": EventTypePreset("pulse", visible=True, editable=False)}

    window._on_timeline_event_created("pulse", 0.1, 0.2)

    assert len(window.event_times["pulse"]) == 0


def test_fixed_duration_creation_uses_click_as_center():
    window = PSV.__new__(PSV)
    window.tmax = 10_000
    window.fs_song = 1_000
    window.event_presets = {
        "pulse": EventTypePreset("pulse", fixed_duration=True, duration_seconds=0.25, duration_editable=False)
    }

    assert window._bounds_for_event_creation("pulse", 1.0) == (0.875, 1.125)


def test_non_fixed_trace_creation_uses_two_clicks():
    _app()
    window = PSV.__new__(PSV)
    window.event_times = Events({"song": np.zeros((0, 3))})
    window.event_presets = {"song": EventTypePreset("song", fixed_duration=False)}
    window._current_event_name = "song"
    window.sinet0 = None
    window.sinet0_event_name = None
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    updates = []
    window.update_xy = lambda: updates.append(True)

    window.on_trace_clicked(0.75, QtCore.Qt.MouseButton.LeftButton)

    assert len(window.event_times["song"]) == 0
    assert window.sinet0 == 0.75
    assert window.sinet0_event_name == "song"
    assert updates == [True]

    window.on_trace_clicked(1.25, QtCore.Qt.MouseButton.LeftButton)

    np.testing.assert_allclose(window.event_times["song"], [[0.75, 1.25, 0]])
    assert window.sinet0 is None
    assert window.sinet0_event_name is None
    assert updates == [True, True]


def test_non_fixed_timeline_click_creation_uses_two_clicks():
    window = PSV.__new__(PSV)
    window.event_times = Events({"song": np.zeros((0, 3))})
    window.event_presets = {"song": EventTypePreset("song", fixed_duration=False)}
    window._current_event_name = "song"
    window.sinet0 = None
    window.sinet0_event_name = None
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Merged channels"})()
    updates = []
    window.update_xy = lambda: updates.append("xy")
    window._after_event_edit = lambda: updates.append("after")

    window._on_timeline_event_created("song", 0.25, 0.25)

    assert len(window.event_times["song"]) == 0
    assert window.sinet0 == 0.25
    assert window.sinet0_event_name == "song"
    assert updates == ["xy"]

    window._on_timeline_event_created("song", 0.75, 0.75)

    np.testing.assert_allclose(window.event_times["song"], [[0.25, 0.75, -1]])
    assert window.sinet0 is None
    assert window.sinet0_event_name is None
    assert updates == ["xy", "after"]


def test_non_fixed_event_preview_tracks_mouse_and_commits(tmp_path, qtbot):
    _app()
    window = PSV(
        _audio_dataset({"song": np.zeros((0, 3)), "pulse": np.zeros((0, 3))}),
        config_manager=gui_config.GuiConfigManager(home=tmp_path),
    )
    qtbot.addWidget(window)
    window.event_presets = {"song": EventTypePreset("song", fixed_duration=False), "pulse": EventTypePreset("pulse")}
    window._current_event_name = "song"
    window.show()
    window.on_trace_clicked(0.5, QtCore.Qt.LeftButton)

    for plot in (window.slice_view.getPlotItem(), window.spec_view.view, window.event_timeline.events.getPlotItem()):
        for seconds in (0.75, 0.25):
            view_box = plot.getViewBox()
            scene_pos = view_box.mapViewToScene(QtCore.QPointF(seconds, np.mean(view_box.viewRange()[1])))
            plot.scene().sigMouseMoved.emit(scene_pos)

            assert len(window.event_times["song"]) == 0
            assert window.sinet0 == 0.5
            assert window._pending_event_preview_items
            for _view, item in window._pending_event_preview_items:
                if isinstance(item, gui_app.pg.BarGraphItem):
                    np.testing.assert_allclose([item.opts["x0"][0], item.opts["x1"][0]], sorted([0.5, seconds]))
                else:
                    np.testing.assert_allclose(item.getRegion(), sorted([0.5, seconds]))

    preview_items = list(window._pending_event_preview_items)
    view_box = window.slice_view.getViewBox()
    scene_pos = view_box.mapViewToScene(QtCore.QPointF(0.25, 0))
    qtbot.mouseClick(window.slice_view.viewport(), QtCore.Qt.LeftButton, pos=window.slice_view.mapFromScene(scene_pos))

    np.testing.assert_allclose(window.event_times["song"][:, :2], [[0.25, 0.5]], atol=0.002)
    assert window._pending_event_creation() is None
    assert not window._pending_event_preview_items
    assert all(item.scene() is None for _view, item in preview_items)

    window.on_trace_clicked(0.6, QtCore.Qt.LeftButton)
    window._on_preset_selected("pulse")
    assert not window._pending_event_preview_items


def test_playhead_starts_at_boundary_and_scrolls_to_last_sample():
    class App:
        def processEvents(self):
            pass

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window._t0 = 0
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None

    assert window.time0 == 0
    assert window.time1 == 200

    window.t0 = window.tmax

    assert window.t0 == 999
    assert window.time0 == 800
    assert window.time1 == 1_000


def test_transport_loop_button_uses_audio_window_shortcut(tmp_path, qtbot, monkeypatch):
    monkeypatch.setenv("XB_COMPACT_UI", "0")
    played = []
    window = PSV(_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.play_audio = lambda qt_keycode: played.append(qt_keycode)

    loop_button = window.transport_panel.findChild(QtWidgets.QToolButton, "transportLoopButton")
    assert loop_button is not None
    assert loop_button.text() == "🔁"
    loop_button.click()
    assert played == ["E"]


def test_transport_navigation_buttons_match_wasd(tmp_path, qtbot):
    window = PSV(_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    buttons = {button.text(): button for button in window.transport_panel.findChildren(QtWidgets.QToolButton)}

    for label, key, expected in (
        ("← A", QtCore.Qt.Key_A, (300, 400)),
        ("→ D", QtCore.Qt.Key_D, (700, 400)),
        ("+ W", QtCore.Qt.Key_W, (500, 200)),
        ("− S", QtCore.Qt.Key_S, (500, 800)),
    ):
        window.span = 400
        window.t0 = 500
        qtbot.mouseClick(buttons[label], QtCore.Qt.LeftButton)
        assert (window.t0, window.span) == expected

        window.span = 400
        window.t0 = 500
        qtbot.keyClick(window, key)
        assert (window.t0, window.span) == expected


def test_play_audio_starts_window_playhead_range():
    class SongRaw:
        data = np.arange(1_000)[:, None]

    class Dataset:
        song_raw = SongRaw()

        def __contains__(self, key):
            return key == "song_raw"

    started = []
    window = PSV.__new__(PSV)
    window.ds = Dataset()
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window._playback_window_start = None
    window._playback_window_stop = None
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    window._start_window_audio_playhead = lambda window_start, window_stop, *, all_channels: started.append(
        (window_start, window_stop, all_channels)
    )

    window.play_audio("E")

    assert started == [(400, 600, False)]


def test_play_audio_all_channels_uses_qt_window_playhead():
    class SongRaw:
        data = np.arange(2_000).reshape(1_000, 2)

    class Dataset:
        song_raw = SongRaw()

        def __contains__(self, key):
            return key == "song_raw"

    started = []
    window = PSV.__new__(PSV)
    window.ds = Dataset()
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window._playback_window_start = None
    window._playback_window_stop = None
    window.audio_channel_settings = AudioChannelSettings(playback_all=True)
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    window._start_window_audio_playhead = lambda window_start, window_stop, *, all_channels: started.append(
        (window_start, window_stop, all_channels)
    )

    window.play_audio("E")

    assert started == [(400, 600, True)]


@pytest.mark.parametrize("action", ["stop", "close"])
def test_window_audio_buffer_survives_pending_reads_until_sink_deletion(tmp_path, qtbot, monkeypatch, action):
    class Sink(QtCore.QObject):
        def start(self, buffer):
            self.buffer = buffer
            self.stopped = False

        def reset(self):
            self.stopped = True

    window = PSV(_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    monkeypatch.setattr(gui_app, "QAudioSink", lambda audio_format, parent: Sink(parent))
    window._qt_array_audio_format = lambda channels: object()
    assert window._start_window_audio_playhead(0, 200, all_channels=False)
    sink = window._array_audio_sink
    destroyed = []
    sink.buffer.destroyed.connect(lambda: destroyed.append(True))
    try:
        if action == "close":
            assert window.close()
        else:
            window._stop_window_audio_playhead()
        assert sink.stopped
        assert not window._window_audio_timer.isActive()
        # A queued Qt read can still run before deleteLater() takes effect.
        assert sink.buffer.read(4).size() == 4
        QtCore.QCoreApplication.sendPostedEvents(sink, QtCore.QEvent.DeferredDelete)
        assert destroyed == [True]
    finally:
        if action != "close":
            window.close()


def test_window_audio_playhead_sweeps_without_advancing_window():
    class Timer:
        def __init__(self):
            self.started = False
            self.stopped = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    class Sink:
        def __init__(self):
            self.elapsed = 0
            self.stopped = False
            self.deleted = False

        def processedUSecs(self):
            return self.elapsed

        def reset(self):
            self.stopped = True

        def deleteLater(self):
            self.deleted = True

    class ChannelCombo:
        def __init__(self):
            self.enabled = []

        def count(self):
            return 2

        def setEnabled(self, enabled):
            self.enabled.append(enabled)

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window._is_playing = False
    window._playback_window_start = None
    window._playback_window_stop = None
    window._window_audio_timer = Timer()
    sink = Sink()
    window._array_audio_sink = sink
    window.x = np.arange(400, 600) / 1_000
    window.vr = None
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window.cb2 = ChannelCombo()
    window._start_qt_array_audio_window = lambda window_start, window_stop, *, all_channels: True

    window._start_window_audio_playhead(400, 600, all_channels=False)

    assert window.t0 == 400
    assert window.time0 == 400
    assert window.time1 == 600
    assert window._window_audio_timer.started is True
    assert window.cb2.enabled[-1] is False

    window._array_audio_sink.elapsed = 50_000
    window._on_window_audio_tick()

    assert window.t0 == 450
    assert window.time0 == 400
    assert window.time1 == 600

    window._array_audio_sink.elapsed = 250_000
    window._on_window_audio_tick()

    assert window.t0 == 599
    assert window.time0 == 400
    assert window.time1 == 600
    assert window._window_audio_timer.stopped is True
    assert window.cb2.enabled[-1] is True
    assert sink.stopped and sink.deleted


def test_channel_shortcuts_ignore_playback_locked_selector():
    class ChannelCombo:
        def __init__(self):
            self.index = 0

        def currentIndex(self):
            return self.index

        def count(self):
            return 2

        def setCurrentIndex(self, index):
            self.index = index

    window = PSV.__new__(PSV)
    window.cb2 = ChannelCombo()
    window.select_loudest_channel = True
    window._window_audio_start_sample = None
    window._is_playing = True

    window.set_next_channel(None)

    assert window.cb2.index == 0

    window._is_playing = False
    window.set_next_channel(None)

    assert window.cb2.index == 1


def test_start_playback_starts_at_visible_window_beginning():
    class Timer:
        def __init__(self):
            self.started = False

        def start(self):
            self.started = True

    class Clock:
        def __init__(self):
            self.restarted = False

        def restart(self):
            self.restarted = True

    class QMediaPlayer:
        def __init__(self):
            self.positions = []
            self.played = False

        def setPosition(self, value):
            self.positions.append(value)

        def play(self):
            self.played = True

    class App:
        def processEvents(self):
            pass

    class ChannelCombo:
        def __init__(self):
            self.enabled = []

        def currentText(self):
            return "Channel 0"

        def count(self):
            return 2

        def setEnabled(self, enabled):
            self.enabled.append(enabled)

    class SongRaw:
        data = np.arange(1_000)[:, None]

    class Dataset:
        song_raw = SongRaw()

        def __contains__(self, key):
            return key == "song_raw"

    window = PSV.__new__(PSV)
    window.ds = Dataset()
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500.0000000001
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200.0000000001
    window.STOP = True
    window._is_playing = False
    window._playback_timer = Timer()
    window._playback_clock = Clock()
    window._audio_player = QMediaPlayer()
    window.cb2 = ChannelCombo()
    window._playback_window_start = None
    window._playback_window_stop = None
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    states = []
    window._set_play_button_state = lambda *, playing: states.append(playing)

    window._start_playback()

    assert window.t0 == 400
    assert window.time0 == 400
    assert window.time1 == 600
    assert window._playback_window_start == 400
    assert window._playback_window_stop == 600
    assert window._is_playing is True
    assert window.STOP is False
    assert window._playback_timer.started is True
    assert window._playback_clock.restarted is True
    assert window._audio_player.positions == [400]
    assert window._audio_player.played is True
    assert states == [True]
    assert window.cb2.enabled[-1] is False


def test_qmedia_start_position_signal_preserves_playback_window():
    class Timer:
        def __init__(self):
            self.active = False

        def start(self):
            self.active = True

        def isActive(self):
            return self.active

    class Clock:
        def restart(self):
            pass

    class QMediaPlayer:
        def __init__(self):
            self.callback = None

        def setPosition(self, value):
            self.callback(value)

        def play(self):
            pass

    class App:
        def processEvents(self):
            pass

    class SongRaw:
        data = np.arange(1_000)[:, None]

    class Dataset:
        song_raw = SongRaw()

        def __contains__(self, key):
            return key == "song_raw"

    window = PSV.__new__(PSV)
    window.ds = Dataset()
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window.STOP = True
    window._is_playing = False
    window._playback_timer = Timer()
    window._playback_clock = Clock()
    window._audio_player = QMediaPlayer()
    window._audio_player.callback = window._on_audio_position_changed
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    window._playback_window_start = None
    window._playback_window_stop = None
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window._set_play_button_state = lambda *, playing: None

    window._start_playback()

    assert window._playback_window_start == 400
    assert window._playback_window_stop == 600
    assert window.t0 == 400
    assert window.time0 == 400
    assert window.time1 == 600


def test_start_playback_qt_array_audio_queues_before_transport_clock():
    class Timer:
        def __init__(self):
            self.started = False

        def start(self):
            self.started = True
            events.append("timer_start")

    class Clock:
        def restart(self):
            events.append("clock_restart")

    class App:
        def processEvents(self):
            pass

    class SongRaw:
        data = np.arange(1_000)[:, None]

    class Dataset:
        song_raw = SongRaw()

        def __contains__(self, key):
            return key == "song_raw"

    events = []
    window = PSV.__new__(PSV)
    window.ds = Dataset()
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500.0000000001
    window.fs_song = 1_000
    window.fs_other = 1_000
    window.select_loudest_channel = False
    window._span = 200.0000000001
    window.STOP = True
    window._is_playing = False
    window._playback_timer = Timer()
    window._playback_clock = Clock()
    window._audio_player = None
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    window._playback_window_start = None
    window._playback_window_stop = None
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window._set_play_button_state = lambda *, playing: None
    window._start_qt_array_audio_window = lambda start, stop, *, all_channels: events.append(
        ("audio_play", start, stop, all_channels)
    ) or True

    window._start_playback()

    assert window._playback_window_start == 400
    assert window._playback_window_stop == 600
    assert window._playback_audio_stop_sample == 1_000
    assert events == [("audio_play", 400, 1_000, False), "clock_restart", "timer_start"]


def test_playback_tick_updates_video_within_waveform_window(tmp_path):
    _app()

    class VideoReader:
        frame_rate = 50
        frame_width = 5
        frame_height = 4

        def __getitem__(self, index):
            frames.append(index)
            return np.full((4, 5, 3), index, dtype=np.uint8)

    frames = []
    ds = _audio_dataset().assign_coords(
        time=np.arange(50) / 50,
        nearest_frame=("time", np.arange(50)),
    )
    window = PSV(ds, vr=VideoReader(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    window._is_playing = True
    window._playback_window_start = 0
    window._playback_window_stop = 1_000
    window._transport_uses_qmedia_audio = lambda: True
    positions = iter([100, 140, 141])
    window._audio_player = type("Player", (), {"position": lambda self: next(positions)})()
    redraws = []
    window.update_xy = lambda: redraws.append(True)
    frames.clear()
    try:
        for _ in range(3):
            window._on_playback_tick()
        assert frames == [5, 7]
        assert redraws == []
        assert window.t0 == 141
    finally:
        window._is_playing = False
        window.close()


def test_playback_tick_flips_to_next_window_at_visible_end():
    class App:
        def processEvents(self):
            pass

    class AudioPlayer:
        def __init__(self):
            self._position = 601
            self.positions = []
            self.play_count = 0

        def position(self):
            return self._position

        def setPosition(self, value):
            self.positions.append(value)
            self._position = value

        def play(self):
            self.play_count += 1

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window.STOP = False
    window._is_playing = True
    window._playback_anchor_sample = 400
    window._playback_window_start = 400
    window._playback_window_stop = 600
    window.audio_channel_settings = AudioChannelSettings(playback_all=True)
    window._audio_player = AudioPlayer()
    window._playback_clock = type("Clock", (), {"restart": lambda self: None})()
    window._playback_timer = type("Timer", (), {"start": lambda self: None})()
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window._set_play_button_state = lambda *, playing: None

    window._on_playback_tick()

    assert window._playback_window_start == 600
    assert window._playback_window_stop == 800
    assert window.t0 == 601
    assert window.time0 == 600
    assert window.time1 == 800
    assert window._audio_player.positions == []
    assert window._audio_player.play_count == 0


@pytest.mark.parametrize("use_qmedia", [True, False])
def test_playback_displays_loudest_channel_when_window_advances(tmp_path, use_qmedia, monkeypatch):
    _app()
    ds = _audio_dataset().isel(sampletime=slice(390)).assign_coords(channels=[4, 7])
    ds.song_raw.data[:200, 0] = 0.25
    ds.song_raw.data[200:400, 1] = 0.5
    window = PSV(ds, config_manager=gui_config.GuiConfigManager(home=tmp_path))
    try:
        window.select_loudest_channel = True
        window.span = 200
        assert window.current_channel_index == 4

        positions = iter([100, 200, 250])
        if use_qmedia:
            window._audio_player = type("AudioPlayer", (), {"position": lambda self: next(positions)})()
        else:
            class Sink:
                def __init__(self, audio_format, parent):
                    self.sample = 0
                    self.queued = bytearray()

                def start(self):
                    return self

                def processedUSecs(self):
                    self.sample = next(positions)
                    return self.sample * 1000

                def bytesFree(self):
                    return (200 + self.sample) * 4 - len(self.queued)

                def write(self, pcm):
                    self.queued.extend(pcm)
                    return len(pcm)

                def reset(self):
                    pass

                def deleteLater(self):
                    pass

            monkeypatch.setattr(gui_app, "QAudioSink", Sink)
            window._qt_array_audio_format = lambda channels: object()
        plotted = []
        window.spec_view.update_spec = lambda x, y: plotted.append(y)
        window._set_playback_window(0)
        if not use_qmedia:
            assert window._start_transport_array_audio()
            sink = window._array_audio_sink
            window._array_audio_stream._pending.result(timeout=5)
            np.testing.assert_array_equal(np.frombuffer(sink.queued, dtype=np.float32), np.full(200, 0.25))
        window._is_playing = True
        window._sync_channel_selector_enabled()

        window._on_playback_tick()
        assert window.current_channel_index == 4
        assert plotted == []
        if not use_qmedia:
            # Audio for the next channel is queued before the visible page changes.
            np.testing.assert_array_equal(np.frombuffer(sink.queued, dtype=np.float32)[200:], np.full(100, 0.5))

        window._on_playback_tick()
        assert window.current_channel_index == 7
        assert window._is_playing
        assert not window.cb2.isEnabled()
        assert (window.time0, window.time1) == (190, 390)
        np.testing.assert_array_equal(window.slice_view._last_waveform_y, ds.song_raw.data[190:390, 1])
        np.testing.assert_array_equal(window.slice_view._last_waveform_y_other, ds.song_raw.data[190:390, :1])
        if not use_qmedia:
            assert window._array_audio_sink is sink
            np.testing.assert_array_equal(np.frombuffer(sink.queued, dtype=np.float32)[200:], np.full(190, 0.5))

        window._on_playback_tick()
        assert window.t0 == 250
        assert len(plotted) == 1
        np.testing.assert_array_equal(plotted[0], ds.song_raw.data[190:390, 1])
    finally:
        window._is_playing = False
        window.close()


def test_playback_tick_does_not_replay_continuous_array_audio_at_visible_end():
    class App:
        def processEvents(self):
            pass

    class Clock:
        def nsecsElapsed(self):
            return 201_000_000

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 500
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window.STOP = False
    window._is_playing = True
    window._playback_anchor_sample = 400
    window._playback_window_start = 400
    window._playback_window_stop = 600
    window._playback_audio_stop_sample = 1_000
    window._audio_player = None
    window._playback_clock = Clock()
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window._set_play_button_state = lambda *, playing: None
    calls = []
    window._start_transport_array_audio = lambda: calls.append(True)

    window._on_playback_tick()

    assert window._playback_window_start == 600
    assert window._playback_window_stop == 800
    assert window.t0 == 601
    assert calls == []


@pytest.mark.parametrize(
    ("lazy_audio", "auto_select", "expected_stop"),
    [(False, False, 1_000), (True, False, 600), (False, True, 600), (True, True, 600)],
)
def test_start_transport_array_audio_buffers_only_whats_needed(lazy_audio, auto_select, expected_stop):
    window = PSV.__new__(PSV)
    window.ds = _audio_dataset()
    if lazy_audio:
        window.ds = window.ds.chunk({"sampletime": 200})
    window.tmax = 1_000
    window.fs_song = 1_000
    window.select_loudest_channel = auto_select
    window._playback_window_start = 400
    window._playback_window_stop = 600
    window._playback_audio_stop_sample = None
    window.cb2 = type("ChannelCombo", (), {"currentText": lambda self: "Channel 0"})()
    window._audio_player = None
    window._start_qt_array_audio_window = lambda start, stop, *, all_channels: calls.append(
        ("window", start, stop, all_channels)
    ) or True
    window._start_qt_array_audio_stream = lambda start, stop, *, all_channels: calls.append(
        ("stream", start, stop, all_channels)
    ) or True

    calls = []

    assert window._start_transport_array_audio() is True
    expected_method = "stream" if expected_stop < 1_000 else "window"
    assert calls == [(expected_method, 400, expected_stop, False)]
    assert window._playback_audio_stop_sample == 1_000


def test_playback_tick_uses_qt_array_audio_processed_clock():
    class App:
        def processEvents(self):
            pass

    class Sink:
        def processedUSecs(self):
            return 201_000

    class Clock:
        def nsecsElapsed(self):
            return 999_000_000

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 400
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window.STOP = False
    window._is_playing = True
    window._playback_anchor_sample = 400
    window._playback_window_start = 400
    window._playback_window_stop = 600
    window._playback_audio_stop_sample = 1_000
    window._audio_player = None
    window._array_audio_sink = Sink()
    window._array_audio_start_sample = 400
    window._playback_clock = Clock()
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None
    window._set_play_button_state = lambda *, playing: None
    window._start_transport_array_audio = lambda: False

    window._on_playback_tick()

    assert window.t0 == 601
    assert window._playback_window_start == 600
    assert window._playback_window_stop == 800


def test_navigation_seek_clears_playback_window_and_recenters():
    class App:
        def processEvents(self):
            pass

    window = PSV.__new__(PSV)
    window.tmin = 0
    window.tmax = 1_000
    window._t0 = 400
    window.fs_song = 1_000
    window.fs_other = 1_000
    window._span = 200
    window._playback_window_start = 400
    window._playback_window_stop = 600
    window._is_playing = False
    window._playback_clock = type("Clock", (), {"restart": lambda self: None})()
    window._audio_player = None
    window.vr = None
    window.app = App()
    window.update_xy = lambda: None
    window.update_frame = lambda: None

    window._seek_playhead(700)

    assert window._playback_window_start is None
    assert window._playback_window_stop is None
    assert window.t0 == 700
    assert window.time0 == 600
    assert window.time1 == 800


def test_locked_fixed_duration_table_start_edit_moves_whole_event():
    window = PSV.__new__(PSV)
    window.tmax = 10_000
    window.fs_song = 1_000
    window.event_presets = {
        "pulse": EventTypePreset("pulse", fixed_duration=True, duration_seconds=0.25, duration_editable=False)
    }

    assert window._bounds_for_event_edit("pulse", 1.0, 1.25, 2.0, 1.25, changed_edge="start") == (2.0, 2.25)
    assert window._bounds_for_event_edit("pulse", 1.0, 1.25, 1.0, 2.0, changed_edge="stop") == (1.75, 2.0)


def test_point_event_drag_accepts_qpointf_and_persists():
    class Position:
        row_index = 1
        event_index = 0
        position = 3600.0

        def pos(self):
            return QtCore.QPointF(2.0, 0.0)

    window = PSV.__new__(PSV)
    window.edit_only_current_events = False
    window.event_times = Events({"pulse": np.array([[3600., 3600., 0], [3600., 3600., 1], [3600.03, 3600.03, 1]])})
    window.event_presets = {
        "pulse": EventTypePreset("pulse", fixed_duration=True, duration_seconds=0.0, duration_editable=False)
    }
    window.eventList = [(0, "pulse")]
    window._current_event_name = "pulse"
    window.tmax = 4_000_000
    window.fs_song = 1_000
    window.update_xy = lambda: None

    window.on_position_change_finished(Position())

    np.testing.assert_allclose(window.event_times["pulse"], [[3600., 3600., 0], [2., 2., 1], [3600.03, 3600.03, 1]])


def test_spectrogram_view_opens_settings_dialog(monkeypatch):
    _app()

    model = object()
    widget = views.SpecView(model=model, callback=lambda *args: None)
    calls = []

    class Signal:
        def __init__(self):
            self._callback = None

        def connect(self, callback):
            self._callback = callback

        def emit(self, *args):
            self._callback(*args)

    class Dialog:
        def __init__(self, parent, model):
            self.finished = Signal()
            self._visible = True
            calls.append(("init", parent, model))

        def isVisible(self):
            return self._visible

        def show(self):
            calls.append(("show",))

        def raise_(self):
            calls.append(("raise",))

        def activateWindow(self):
            calls.append(("activate",))

        def deleteLater(self):
            calls.append(("delete",))

    monkeypatch.setattr(view_dialog, "SpectrogramSettingsDialog", Dialog)

    widget.resize(320, 180)
    widget._position_settings_button()
    widget._open_settings_dialog()
    dialog = widget._settings_dialog
    widget._open_settings_dialog()

    assert widget.settings_button.objectName() == "spectrogramSettingsButton"
    assert widget.settings_button.x() == widget.width() - widget.settings_button.width() - 8
    assert widget.settings_button.size() == QtCore.QSize(22, 22)
    assert widget.settings_button.iconSize() == QtCore.QSize(18, 18)
    assert calls[0][0] == "init"
    assert calls[0][2] is model
    assert widget._settings_dialog is dialog
    assert calls[1:] == [("show",), ("raise",), ("activate",), ("show",), ("raise",), ("activate",)]
    dialog.finished.emit(QtWidgets.QDialog.Rejected)
    assert widget._settings_dialog is None
    assert calls[-1] == ("delete",)
    widget.close()


def test_spectrogram_invalid_frequency_bounds_keep_nonempty_display():
    _app()

    x = np.linspace(0.0, 0.25, 1024)
    y = np.sin(2 * np.pi * 120 * x)

    class Model:
        fs_song = 4_096
        spec_mel = False
        spec_win = 128
        spec_compression_ratio = 0.0
        fmin = 10_000.0
        fmax = -20.0
        spec_denoise = False
        spec_levels = [None, None]
        t0 = 0

    model = Model()
    model.x = x
    widget = views.SpecView(model=model, callback=lambda *args: None)

    widget.update_spec(x, y)

    assert widget.S.size > 0
    assert widget.S.shape[0] >= 1
    model.spec_mel = True
    widget.update_spec(x, y)
    assert widget.S.shape[0] == 128
    assert np.isfinite(widget.S).all()
    widget.close()


def test_spectrogram_settings_dialog_updates_model_live():
    from pyqtgraph import colormap

    _app()

    class SpecView:
        S = np.array([[0.0, 1.0], [2.0, 3.0]])

    class Model:
        fs_song = 1_000
        fmin = None
        fmax = None
        spec_levels = [None, None]
        spec_compression_ratio = 0.0
        spec_colormap = "turbo"
        spec_mel = True
        spec_view = SpecView()
        resolution_calls = []

        def inc_freq_res(self, key):
            self.resolution_calls.append(("inc", key))

        def dec_freq_res(self, key):
            self.resolution_calls.append(("dec", key))

    model = Model()
    dialog = view_dialog.SpectrogramSettingsDialog(model=model)

    combo = dialog.colormap_combo
    assert {combo.itemText(i) for i in range(combo.count())} == set(colormap.listMaps())
    assert dialog.type_combo.currentText() == "Mel"
    dialog.type_combo.setCurrentText("Linear")
    assert model.spec_mel is False
    dialog.type_combo.setCurrentText("Mel")
    assert model.spec_mel is True
    dialog.colormap_combo.setCurrentText("magma")
    dialog.frequency_slider.sld.setValue((100.0, 200.0))
    dialog.level_slider.checkbox.setChecked(False)
    dialog.level_slider.sld.setValue((0.5, 1.5))
    dialog.compression_slider.sld.setValue(4.0)
    dialog.resolution_slider.slider.setValue(-1)
    dialog.resolution_slider.slider.setValue(1)

    assert model.spec_colormap == "magma"
    np.testing.assert_allclose([model.fmin, model.fmax], [100.0, 200.0])
    np.testing.assert_allclose(model.spec_levels, [0.5, 1.5])
    assert model.spec_compression_ratio == 4.0
    assert model.resolution_calls == [("inc", None), ("dec", None), ("dec", None)]
    dialog.close()


def test_spectrogram_draws_frequency_labels_in_hz_in_both_modes(qtbot):
    import librosa
    from types import SimpleNamespace

    _app()
    x = np.arange(4096) / 16_000
    y = np.sin(2 * np.pi * 2000 * x)
    model = SimpleNamespace(
        x=x, fs_song=16_000, spec_mel=True, spec_win=512, spec_compression_ratio=0,
        fmin=200, fmax=7000, spec_denoise=False, spec_levels=[None, None], t0=0,
    )
    widget = views.SpecView(model=model, callback=lambda *args: None)
    qtbot.addWidget(widget)
    widget.resize(600, 300)
    widget.show()
    QtWidgets.QApplication.processEvents()

    widget.update_spec(x, y)
    expected = librosa.feature.melspectrogram(
        y=y, sr=16_000, n_fft=2048, win_length=512, hop_length=256,
        n_mels=128, fmin=200, fmax=7000, power=1.0,
    )
    np.testing.assert_allclose(widget.S, np.log2(1 + expected))
    ticks = widget.y_axis._tickLevels[0]
    np.testing.assert_allclose(
        [float(label) for _, label in ticks],
        librosa.mel_to_hz([value for value, _ in ticks]), rtol=0.005,
    )
    assert set(_drawn_inside_y_tick_labels(widget.y_axis)) <= {label for _, label in ticks}
    model.spec_mel = False
    widget.update_spec(x, y)
    assert widget.S.shape[0] != 128
    assert widget.y_axis._tickLevels is None
    assert all(model.fmin <= float(label) <= model.fmax for label in _drawn_inside_y_tick_labels(widget.y_axis))
    widget.close()


def test_loading_dialogs_offer_and_remember_spectrogram_type(tmp_path):
    _app()
    manager = gui_config.GuiConfigManager(home=tmp_path)
    for kind in ("from_file", "from_dir", "from_zarr"):
        dialog = gui_app.YamlDialog(yaml_file=f"{gui_app.package_dir}/gui/forms/{kind}.yaml")
        assert dialog.form["spec_type"] == "Linear"
        dialog.form["spec_type"] = "Mel"
        manager.remember_dialog(kind, dialog.form.get_form_data())
        dialog.form["spec_type"] = "Linear"
        gui_app._apply_dialog_config(dialog.form, manager, kind)
        assert dialog.form["spec_type"] == "Mel"
        manager.config["viewer"] = {"spectrogram": {"mel": False}}
        gui_app._apply_dialog_config(dialog.form, manager, kind)
        assert dialog.form["spec_type"] == "Linear"
        manager.config.pop("viewer")
        dialog.close()


def test_open_audio_with_mel_then_switch_to_linear(tmp_path, qtbot, monkeypatch):
    import soundfile as sf

    audio = tmp_path / "tone.wav"
    x = np.arange(4096) / 16_000
    sf.write(audio, np.sin(2 * np.pi * 2000 * x), 16_000)
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")
    manager.config = {"version": 1, "load_dialogs": {"from_file": {"spec_type": "Mel"}}}
    monkeypatch.setattr(gui_app, "_get_config_manager", lambda: manager)
    window = gui_app.MainWindow.from_file(str(audio), skip_dialog=True, config_manager=manager)
    qtbot.addWidget(window)
    assert window.spec_mel is True
    assert window.spec_view.S.shape[0] == 128

    dialog = view_dialog.SpectrogramSettingsDialog(parent=window, model=window)
    assert dialog.type_combo.currentText() == "Mel"
    dialog.type_combo.setCurrentText("Linear")
    assert window.spec_mel is False
    assert window.spec_view.S.shape[0] != 128
    assert window._config_snapshot()["viewer"]["spectrogram"]["mel"] is False
    dialog.close()


def test_audio_bandpass_settings_recompute_from_original_samples(tmp_path, qtbot, monkeypatch):
    import soundfile as sf
    from scipy import signal

    rate = 1000
    t = np.arange(3000) / rate
    raw = 0.4 * (np.sin(2 * np.pi * 60 * t) + np.sin(2 * np.pi * 200 * t))
    path = tmp_path / "tones.wav"
    sf.write(path, raw, rate, subtype="DOUBLE")
    manager = gui_config.GuiConfigManager(home=tmp_path / "home")
    window = gui_app.MainWindow.from_file(
        str(path), skip_dialog=True, spec_freq_min=35, spec_freq_max=100, config_manager=manager
    )
    qtbot.addWidget(window)
    window.t0 = 1500

    def expected(low, high):
        sos = signal.butter(5, (low, high), "bandpass", fs=rate, output="sos")
        return signal.sosfiltfilt(sos, raw)[window.time0:window.time1]

    np.testing.assert_allclose(window.y, expected(35, 100), atol=1e-7)
    assert window._audio_source_path() is None

    def adjust_cutoffs(dialog):
        assert dialog.enabled.isChecked()
        assert dialog.lower_cutoff.value() == 35
        assert dialog.upper_cutoff.value() == 100
        apply = dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Apply)
        dialog.lower_cutoff.setValue(170)
        apply.click()
        assert "lower < upper" in dialog.error.text()
        np.testing.assert_allclose(window.y, expected(35, 100), atol=1e-7)

        dialog.upper_cutoff.setValue(230)
        apply.click()
        assert dialog.error.isHidden()
        np.testing.assert_allclose(window.y, expected(170, 230), atol=1e-7)
        np.testing.assert_array_equal(
            window._audio_window_data(window.time0, window.time1, all_channels=False), window.y
        )
        assert window.t0 == 1500
        assert (window.fmin, window.fmax) == (35, 100)

        dialog.enabled.setChecked(False)
        apply.click()
        np.testing.assert_allclose(window.y, raw[window.time0:window.time1], atol=1e-7)
        assert window._audio_source_path() == path
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(view_dialog.AudioBandpassDialog, "exec", adjust_cutoffs)
    next(action for action in window.view_audio.actions() if action.text() == "Band-pass Filter…").trigger()

    def reopen_from_waveform(dialog):
        assert dialog.parent() is settings
        assert not dialog.enabled.isChecked()
        return QtWidgets.QDialog.Rejected

    window.slice_view.settings_button.click()
    settings = window.slice_view._settings_dialog
    monkeypatch.setattr(view_dialog.AudioBandpassDialog, "exec", reopen_from_waveform)
    buttons = settings.findChild(QtWidgets.QDialogButtonBox)
    next(button for button in buttons.buttons() if button.text() == "Band-pass Filter…").click()
    settings.reject()


def test_modified_audio_close_requires_decision(qtbot, tmp_path, monkeypatch):
    window = PSV(_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    box = QtWidgets.QMessageBox
    prompts = []
    choice = box.Cancel
    monkeypatch.setattr(box, "warning", lambda *args: prompts.append(args[1]) or choice)

    def accepted():
        event = QtGui.QCloseEvent()
        window.closeEvent(event)
        return event.isAccepted()

    assert accepted() and not prompts
    window._set_imported_event_times(Events({"song": [[0.1, 0.3, 0]]}))
    assert not accepted()
    assert prompts == ["Unsaved annotations"]
    choice = box.Save
    monkeypatch.setattr(window, "save_annotations", lambda: False)
    assert not accepted()
    monkeypatch.setattr(window, "save_annotations", lambda: True)
    assert accepted()
    choice = box.Discard
    assert accepted()


def test_autosave_settings_follow_startup_and_interval_changes(qtbot, tmp_path, monkeypatch):
    manager = gui_config.GuiConfigManager(home=tmp_path)
    window = PSV(xr.Dataset(), is_das=True, config_manager=manager)
    qtbot.addWidget(window)
    timer = window._autosave_timer
    assert not timer.isActive()

    def enable(dialog):
        assert not dialog.enabled.isChecked()
        assert not dialog.minutes.isEnabled()
        assert dialog.minutes.value() == 1
        dialog.enabled.click()
        assert dialog.minutes.isEnabled()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(view_dialog.SettingsDialog, "exec", enable)
    next(action for action in window.file_menu.actions() if action.text() == "Settings…").trigger()
    assert not timer.isActive()
    manager.load_for_source(str(tmp_path / "clip.wav"))
    window._populate(_audio_dataset(), is_das=True, config_manager=manager)
    assert timer.isActive() and timer.interval() == 60_000

    def change(dialog):
        assert dialog.enabled.isChecked()
        dialog.minutes.setValue(3)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(view_dialog.SettingsDialog, "exec", change)
    window._open_settings()
    assert timer.interval() == 180_000
    assert window._config_snapshot()["viewer"]["autosave"] == {"enabled": True, "interval_minutes": 3}

    def disable(dialog):
        dialog.enabled.click()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(view_dialog.SettingsDialog, "exec", disable)
    window._open_settings()
    assert not timer.isActive()
    assert gui_config.read_config(manager.global_path)["viewer"]["autosave"] == {"enabled": False, "interval_minutes": 3}


def test_autosave_recovers_edits_and_retries_without_overwriting_manual_save(qtbot, tmp_path, monkeypatch):
    manager = gui_config.GuiConfigManager(home=tmp_path)
    manager.save_autosave_settings(True, 1)
    ds = _audio_dataset(Events({"song": [], "pulse": []}))
    ds.attrs["filebase"] = str(tmp_path / "clip")
    manual = tmp_path / "clip_annotations.csv"
    ds.attrs["annotation_filename"] = str(manual)
    manual.write_text("reviewed")
    recovery = tmp_path / "clip_annotations.autosave.csv"
    window = PSV(ds, config_manager=manager)
    qtbot.addWidget(window)
    tick = window._autosave_timer.timeout.emit
    tick()
    assert not recovery.exists()
    window.event_times.add_time("song", 0.1, 0.3, channel=1)
    tick()
    restored = gui_app.dataset_service.load_annotation_file(str(recovery))
    assert restored["song"].tolist() == [[0.1, 0.3, 1]]
    assert len(restored["pulse"]) == 0
    assert window._annotations_changed()
    with monkeypatch.context() as patch:
        def fail_write(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(window, "_write_annotation_csv", fail_write)
        tick()
        assert window.findChild(QtWidgets.QStatusBar) is None
        window.event_times.add_time("pulse", 0.4, 0.4)
        tick()
        assert "disk full" in window.statusBar().currentMessage()
    tick()
    assert not window.statusBar().currentMessage()
    assert gui_app.dataset_service.load_annotation_file(str(recovery))["pulse"].tolist() == [[0.4, 0.4, -1]]
    assert manual.read_text() == "reviewed"


def test_autosave_follows_only_successful_annotation_saves(qtbot, tmp_path, monkeypatch):
    manager = gui_config.GuiConfigManager(home=tmp_path)
    manager.save_autosave_settings(True, 1)
    folder = tmp_path / "dat" / "session"
    folder.mkdir(parents=True)
    ds = _audio_dataset(Events({"song": []}))
    ds.attrs.update(root=str(tmp_path), dat_path="dat", res_path="res", datename="session", recording_prefix="session_2")
    window = PSV(ds, data_source=DataSource("dir", str(folder)), config_manager=manager)
    qtbot.addWidget(window)
    tick = window._autosave_timer.timeout.emit
    window.event_times.add_time("song", 0.1, 0.2)
    tick()
    assert not list(tmp_path.rglob("*.autosave.csv"))

    dialog = gui_app.ChkBxFileDialog
    target = tmp_path / "reviewed" / "bird.01.csv"
    monkeypatch.setattr(dialog, "exec_", lambda self: QtWidgets.QDialog.Accepted)
    monkeypatch.setattr(dialog, "selectedUrls", lambda self: [QtCore.QUrl.fromLocalFile(str(target))])

    # Saving on a share can allow files but deny temporary subdirectories.
    def deny_subfolder(*args, **kwargs):
        raise PermissionError("Cannot create subfolders")

    monkeypatch.setattr(tempfile, "mkdtemp", deny_subfolder)
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: pytest.fail(args[-1]))
    assert window.save_annotations()
    saved = target.read_bytes()
    recovery = target.with_suffix(".autosave.csv")
    tick()
    assert not recovery.exists()

    window.event_times.add_time("song", 0.4, 0.5)
    target = tmp_path / "other.csv"
    with monkeypatch.context() as patch:
        patch.setattr(dialog, "exec_", lambda self: QtWidgets.QDialog.Rejected)
        assert not window.save_annotations()
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(window, "export_to_csv", fail)
        patch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: None)
        assert not window.save_annotations()
    assert window._annotations_changed()
    assert not target.exists()
    tick()
    assert recovery.exists() and not target.with_suffix(".autosave.csv").exists()
    assert not list(folder.glob("*.autosave.csv"))
    assert (tmp_path / "reviewed" / "bird.01.csv").read_bytes() == saved

    assert window.save_annotations()
    window.event_times.add_time("song", 0.6, 0.7)
    tick()
    assert target.with_suffix(".autosave.csv").exists()


def test_autosave_uses_loaded_csv_and_resets_for_new_media(qtbot, tmp_path):
    ds = _audio_dataset()
    manual = tmp_path / "res" / "review.csv"
    manual.parent.mkdir()
    manual.write_text("name,start_seconds,stop_seconds\n")
    ds.attrs["annotation_filename"] = str(manual)
    manager = gui_config.GuiConfigManager(home=tmp_path)
    manager.save_autosave_settings(True, 1)
    window = PSV(ds, data_source=DataSource("dir", str(tmp_path / "dat")), config_manager=manager)
    qtbot.addWidget(window)
    recovery = manual.with_suffix(".autosave.csv")
    assert window._autosave_path() == recovery
    moved = manual.rename(tmp_path / "moved.csv")
    window._set_imported_event_times(Events({"song": [[0.1, 0.3, 0]]}))
    window._autosave_timer.timeout.emit()
    assert not recovery.exists()
    moved.rename(manual)
    window._autosave_timer.timeout.emit()
    assert recovery.exists()

    window._populate(_audio_dataset(), data_source=DataSource("file", str(tmp_path / "new.wav")))
    assert window._autosave_path() is None


def test_csv_export_preserves_zero_and_clips_only_times(qtbot, tmp_path, monkeypatch):
    import pandas as pd

    times = Events({"pulse": [[0.0, 0.0, 1], [0.5, 0.5, 2]], "song": [[0.1, 0.9, 3]]})
    window = PSV(_audio_dataset(times), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    path = tmp_path / "events.csv"
    window.export_to_csv(path, preserve_empty=False)
    assert pd.read_csv(path).start_seconds.to_list() == [0, 0.1, 0.5]
    window.export_to_csv(path, start_seconds=0.25, end_seconds=0.75, preserve_empty=False)
    np.testing.assert_allclose(pd.read_csv(path).values[:, 1:].astype(float), [[0, 0.5, 3], [0.25, 0.25, 2]])
    assert not window._annotations_changed()
    saved = path.read_bytes()
    before = set(tmp_path.iterdir())

    def deny_replace(*args):
        raise PermissionError("CSV locked")

    with monkeypatch.context() as patch:
        patch.setattr(type(path), "replace", deny_replace)
        with pytest.raises(PermissionError, match="CSV locked"):
            window.export_to_csv(path)
    assert path.read_bytes() == saved
    assert set(tmp_path.iterdir()) == before

    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda *_a, **_kw: pytest.fail("interrupted write"))
    with pytest.raises(pytest.fail.Exception):
        window.export_to_csv(path)
    assert path.read_bytes() == saved
    assert set(tmp_path.iterdir()) == before


def test_spectrogram_click_uses_image_transform_and_releases_old_items(qtbot, tmp_path, monkeypatch):
    from types import SimpleNamespace

    window = PSV(_audio_dataset(), config_manager=gui_config.GuiConfigManager(home=tmp_path))
    qtbot.addWidget(window)
    view = window.spec_view
    window.x = np.linspace(60, 68, 12000)
    spectrum = np.zeros((2, 12000))
    monkeypatch.setattr(view, "_calc_spec", lambda *_: (spectrum, np.array([0, 50]), window.x))
    view.update_spec(window.x, np.zeros(len(window.x)))
    assert view.t_step == 2
    clicks = []
    view.callback = lambda seconds, button: clicks.append(seconds)
    view._click(SimpleNamespace(pos=lambda: QtCore.QPointF(3000, 1), accept=lambda: None, button=lambda: 1))
    assert clicks == pytest.approx([64.0])
    view.add_event([64], 0, "red", row_indices=[0])
    view.clear_annotations()
    assert view.old_items == []
    monkeypatch.setattr(view, "update_spec", lambda *_: pytest.fail("recomputed spectrum for an edit"))
    window._after_event_edit()


def test_relabel_keeps_channel_and_batches_keep_row_identity():
    events = Events({"pulse": [[1.0, 1.0, 2]], "click": []})
    events.change_name(time=1.0, new_name="click", old_name="pulse")
    np.testing.assert_array_equal(events["click"], [[1, 1, 2]])

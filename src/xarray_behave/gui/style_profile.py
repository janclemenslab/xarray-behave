from pathlib import Path

import pyqtgraph as pg
from qtpy import QtCore

SURFACE_BASE = "#2e3440"
SURFACE_ELEVATED = "#353c4a"
SURFACE_ALT = "#303744"
SURFACE_INTERACTIVE = "#3b4252"
SURFACE_INTERACTIVE_HOVER = "#434c5e"
BORDER_SUBTLE = "#4c566a"
TEXT_PRIMARY = "#eceff4"
TEXT_MUTED = "#c1ccdf"
ACCENT = "#88c0d0"
ACCENT_SOFT = "#425c70"
TIMELINE_BACKGROUND = "#292e39"
TIMELINE_GRID = BORDER_SUBTLE
TIMELINE_PLAYHEAD = "#ebcb8b"
TIME_AXIS_WIDTH = 56

CHECKBOX_CHECK_ICON = Path(__file__).with_name("checkbox_check.svg").as_posix()


WINDOW_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {SURFACE_BASE};
    color: {TEXT_PRIMARY};
    font-size: 12px;
}}
QLabel {{
    color: {TEXT_PRIMARY};
}}
QLabel[role="muted"] {{
    color: {TEXT_MUTED};
}}
QLabel[role="inspectorTitle"] {{
    color: {TEXT_PRIMARY};
    font-size: 13px;
    font-weight: 600;
}}
QLabel[role="presetName"] {{
    color: {TEXT_PRIMARY};
    font-weight: 600;
}}
QWidget#presetPanel {{
    background-color: {SURFACE_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QWidget#thresholdPanel {{
    background-color: {SURFACE_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QWidget#centerWorkspace {{
    background-color: {SURFACE_BASE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QWidget#transportPanel {{
    background-color: {SURFACE_BASE};
}}
QWidget#transportBox {{
    background-color: {SURFACE_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QListWidget#presetList {{
    background-color: {SURFACE_ALT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    outline: none;
}}
QListWidget#presetList::item {{
    padding: 4px 8px;
    min-height: 22px;
}}
QListWidget#presetList::item:hover {{
    background-color: {SURFACE_INTERACTIVE};
}}
QListWidget#presetList::item:selected {{
    background-color: {ACCENT_SOFT};
    color: {TEXT_PRIMARY};
}}
QPushButton {{
    background-color: {SURFACE_INTERACTIVE};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 24px;
}}
QPushButton:hover {{
    background-color: {SURFACE_INTERACTIVE_HOVER};
}}
QPushButton:pressed {{
    background-color: {SURFACE_ALT};
}}
QToolButton {{
    background-color: {SURFACE_INTERACTIVE};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 24px;
    min-width: 96px;
}}
QToolButton:hover {{
    background-color: {SURFACE_INTERACTIVE_HOVER};
}}
QToolButton:pressed {{
    background-color: {SURFACE_ALT};
}}
QToolBar#annotationToolbar {{
    background-color: {SURFACE_BASE};
    border: 0;
    spacing: 4px;
    padding: 2px 6px;
}}
QToolBar#annotationToolbar QToolButton {{
    min-width: 24px;
    min-height: 24px;
    max-width: 28px;
    max-height: 28px;
    padding: 2px;
}}
QToolBar#annotationToolbar QToolButton:checked {{
    background-color: {ACCENT_SOFT};
    border-color: {ACCENT};
}}
QToolButton[role="transport"] {{
    background-color: {SURFACE_INTERACTIVE};
    color: {TEXT_PRIMARY};
    border: 1px solid #7f91ad;
    border-radius: 4px;
    min-width: 18px;
    min-height: 18px;
    max-width: 22px;
    max-height: 22px;
    padding: 0;
    font-size: 11px;
    font-weight: 700;
}}
QToolButton[role="transport"]:hover {{
    background-color: {SURFACE_INTERACTIVE_HOVER};
    border-color: {TEXT_MUTED};
}}
QToolButton[role="transport"]:pressed {{
    background-color: {ACCENT_SOFT};
}}
QToolButton[role="presetIcon"], QToolButton[role="presetGlobal"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    min-width: 20px;
    min-height: 20px;
    max-width: 22px;
    max-height: 22px;
    padding: 0;
}}
QToolButton[role="presetIcon"]:hover, QToolButton[role="presetGlobal"]:hover {{
    background-color: {SURFACE_INTERACTIVE};
    border-color: {BORDER_SUBTLE};
}}
QToolButton[role="presetIcon"]:pressed, QToolButton[role="presetGlobal"]:pressed {{
    background-color: {SURFACE_ALT};
}}
QToolButton#transportPlayButton {{
    min-width: 20px;
    min-height: 18px;
    max-width: 24px;
    max-height: 22px;
}}
QToolButton#transportLoopButton {{
    min-width: 28px;
    max-width: 28px;
}}
QSlider::groove:horizontal {{
    background: {SURFACE_INTERACTIVE};
    height: 6px;
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
}}
QComboBox, QLineEdit, QDoubleSpinBox {{
    background-color: {SURFACE_ALT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    min-height: 24px;
    padding: 2px 8px;
    selection-background-color: {ACCENT_SOFT};
}}
QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover {{
    border-color: {ACCENT_SOFT};
}}
QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QCheckBox {{
    color: {TEXT_PRIMARY};
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    background-color: {SURFACE_INTERACTIVE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
}}
QCheckBox::indicator:hover {{
    background-color: {SURFACE_INTERACTIVE_HOVER};
    border-color: {ACCENT_SOFT};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
    image: url("{CHECKBOX_CHECK_ICON}");
}}
QCheckBox::indicator:disabled {{
    background-color: {SURFACE_ALT};
    border-color: {BORDER_SUBTLE};
}}
QTableWidget, QTableView#xarrayEventsTable {{
    background-color: {SURFACE_ALT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    gridline-color: {BORDER_SUBTLE};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {TEXT_PRIMARY};
}}
QTableWidget#xarrayEventsTable, QTableView#xarrayEventsTable {{
    alternate-background-color: {SURFACE_INTERACTIVE};
}}
QTableView::item {{
    padding: 3px 6px;
    border: none;
}}
QHeaderView::section {{
    background-color: {SURFACE_ELEVATED};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER_SUBTLE};
    padding: 5px 8px;
    font-weight: 600;
}}
QSplitter::handle {{
    background: {SURFACE_ELEVATED};
}}
QSplitter::handle:vertical {{
    min-height: 8px;
    border-top: 1px solid {BORDER_SUBTLE};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QSplitter::handle:vertical:hover {{
    background: {ACCENT_SOFT};
}}
QSplitter::handle:horizontal {{
    min-width: 8px;
    border-left: 1px solid {BORDER_SUBTLE};
    border-right: 1px solid {BORDER_SUBTLE};
}}
QSplitter::handle:horizontal:hover {{
    background: {ACCENT_SOFT};
}}
QMenu {{
    background-color: {SURFACE_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
}}
QMenu::item {{
    padding: 8px 18px;
    min-height: 22px;
}}
QMenu::item:selected {{
    background-color: {ACCENT_SOFT};
}}
"""


class InsideYTickAxis(pg.AxisItem):
    _label_offset = 8

    def __init__(self) -> None:
        super().__init__(orientation="left")
        self.setStyle(hideOverlappingLabels=True)

    def boundingRect(self):
        bounds = super().boundingRect()
        # Reserve paint space for the labels on the plot side of the axis.
        bounds.setRight(max(bounds.right(), self.width() * 2 + self._label_offset))
        return bounds

    def generateDrawSpecs(self, painter):
        specs = super().generateDrawSpecs(painter)
        if specs is None:
            return None

        axis, ticks, labels = specs
        label_x = axis[1].x() + self._label_offset
        flags = QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter | QtCore.Qt.TextDontClip
        inside_labels = []
        for rect, _, text in labels:
            rect.moveLeft(label_x)
            inside_labels.append((rect, flags, text))
        return axis, ticks, inside_labels


def configure_y_axis(axis: pg.AxisItem, label: str, *, ticks_inside: bool = False) -> None:
    # Keep the time axes aligned across the stacked plots.
    axis.setWidth(TIME_AXIS_WIDTH)
    axis.setLabel(label)
    axis.setStyle(
        tickLength=-7 if ticks_inside else 4,
        tickTextOffset=-44 if ticks_inside else 3,
        autoExpandTextSpace=False,
        autoReduceTextSpace=False,
    )
    axis.setPen(pg.mkPen(TIMELINE_GRID, width=1))
    axis.setTextPen(pg.mkPen(TEXT_MUTED))


def compact_stylesheet() -> str:
    ink, muted = TEXT_PRIMARY, TEXT_MUTED
    paper, sidebar, field, alternate = SURFACE_BASE, SURFACE_ELEVATED, SURFACE_ALT, SURFACE_INTERACTIVE
    line, hover, selection, accent = BORDER_SUBTLE, SURFACE_INTERACTIVE_HOVER, ACCENT_SOFT, ACCENT
    disabled, control_border, scroll_handle = "#8793a7", "#66738b", "#73829c"
    accent_hover, play_ink = "#a3d4df", SURFACE_BASE

    return f"""
QWidget {{
    color: {ink};
    font-size: 13px;
}}
QMainWindow, QDialog, QWidget#compactWorkspace, QWidget#annotationInspector {{
    background-color: {paper};
}}
QScrollArea, QScrollArea > QWidget#qt_scrollarea_viewport,
QScrollArea > QWidget#qt_scrollarea_viewport > QWidget, QTabWidget::pane {{
    background-color: {paper};
    border: 0;
}}
QTabBar::tab {{
    background-color: {sidebar};
    border: 1px solid {line};
    padding: 4px 12px;
}}
QTabBar::tab:selected {{
    background-color: {selection};
}}
QMainWindow#dasCommandWindow QGroupBox {{
    background-color: {sidebar};
    border: 1px solid {line};
    border-radius: 5px;
    margin-top: 9px;
    padding-top: 3px;
}}
QMainWindow#dasCommandWindow QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}}
QWidget#leftSidebar, QWidget#presetPanel, QWidget#thresholdPanel, QGroupBox#projectPanel {{
    background-color: {sidebar};
}}
QWidget#centerWorkspace {{
    background-color: {TIMELINE_BACKGROUND};
}}
QLabel[role="muted"] {{
    color: {muted};
    font-size: 12px;
}}
QLabel[role="inspectorTitle"] {{
    font-size: 15px;
    font-weight: 600;
}}
QLabel[role="presetName"] {{
    font-weight: 600;
}}
QGroupBox#projectPanel {{
    border: 0;
    border-bottom: 1px solid {line};
    margin-top: 21px;
    font-weight: 600;
}}
QGroupBox#projectPanel::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 2px 0;
}}
QListWidget#presetList, QGroupBox#projectPanel QListWidget {{
    background-color: {sidebar};
    border: 0;
}}
QListWidget#presetList::item, QGroupBox#projectPanel QListWidget::item {{
    min-height: 23px;
    padding: 2px 5px;
    border-radius: 5px;
}}
QListWidget#presetList::item:hover, QGroupBox#projectPanel QListWidget::item:hover {{
    background-color: {hover};
}}
QListWidget#presetList::item:selected, QGroupBox#projectPanel QListWidget::item:selected {{
    background-color: {selection};
    color: {ink};
}}
QPushButton, QComboBox, QLineEdit, QAbstractSpinBox, QPlainTextEdit {{
    background-color: {field};
    border: 1px solid {line};
    border-radius: 5px;
    min-height: 18px;
    padding: 2px 7px;
    selection-background-color: {selection};
    selection-color: {ink};
}}
QComboBox {{
    padding-right: 20px;
}}
QComboBox QAbstractItemView {{
    background-color: {field};
    color: {ink};
    selection-background-color: {selection};
    selection-color: {ink};
}}
QPushButton:hover, QToolButton:hover {{
    background-color: {hover};
}}
QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus, QPlainTextEdit:focus {{
    border-color: {accent};
}}
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QLineEdit:disabled {{
    color: {disabled};
}}
QToolBar#annotationToolbar {{
    background-color: {paper};
    border: 0;
    border-bottom: 1px solid {line};
    spacing: 3px;
    padding: 3px 8px;
}}
QToolBar#annotationToolbar::separator {{
    width: 1px;
    margin: 4px 5px;
    background-color: {line};
}}
QToolBar#annotationToolbar QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    min-height: 25px;
    padding: 0 7px;
}}
QToolBar#annotationToolbar QToolButton:hover {{
    background-color: {hover};
}}
QToolBar#annotationToolbar QToolButton:checked, QToolButton[role="transport"]:pressed {{
    background-color: {selection};
}}
QToolBar#annotationToolbar QToolButton:focus, QToolButton[role="transport"]:focus {{
    border-color: {accent};
}}
QWidget#transportPanel {{
    background-color: {sidebar};
}}
QWidget#compactWorkspace > QWidget#transportPanel {{
    border-bottom: 1px solid {line};
}}
QToolButton[role="transport"], QToolButton[role="presetIcon"], QToolButton[role="presetGlobal"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0;
    min-width: 20px;
    min-height: 20px;
}}
QToolButton[role="transport"] {{
    font-weight: 600;
}}
QToolButton[role="transport"]:hover, QToolButton[role="presetIcon"]:hover, QToolButton[role="presetGlobal"]:hover {{
    background-color: {hover};
}}
QToolButton#transportPlayButton {{
    background-color: {accent};
    color: {play_ink};
}}
QToolButton#transportPlayButton:hover {{
    background-color: {accent_hover};
}}
QToolButton#transportPlayButton:disabled {{
    background-color: {hover};
    color: {muted};
}}
QToolButton#waveformSettingsButton, QToolButton#spectrogramSettingsButton {{
    background-color: {field};
    border-color: {control_border};
}}
QSlider::groove:horizontal {{
    background: {line};
    height: 4px;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {accent};
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}
QCheckBox::indicator {{
    width: 13px;
    height: 13px;
    background-color: {field};
    border: 1px solid {control_border};
    border-radius: 3px;
}}
QCheckBox::indicator:checked {{
    background-color: {accent};
    border-color: {accent};
    image: url("{CHECKBOX_CHECK_ICON}");
}}
QCheckBox::indicator:disabled {{
    background-color: {hover};
    border-color: {line};
}}
QTableView#xarrayEventsTable, QDialog#annotationImportDialog QTableWidget, QFileDialog QTreeView, QFileDialog QListView {{
    background-color: {field};
    alternate-background-color: {alternate};
    border: 1px solid {line};
    selection-background-color: {selection};
    selection-color: {ink};
}}
QDialog#annotationImportDialog QTableWidget {{
    gridline-color: {line};
}}
QDialog#annotationImportDialog QTableWidget QTableCornerButton::section {{
    background-color: {sidebar};
    border: 0;
}}
QTableView#xarrayEventsTable::item {{
    padding: 1px 5px;
}}
QHeaderView {{
    background-color: {sidebar};
}}
QHeaderView::section {{
    background-color: {sidebar};
    color: {muted};
    border: 0;
    border-bottom: 1px solid {line};
    padding: 4px 5px;
    font-weight: 600;
}}
QAbstractScrollArea QScrollBar, QScrollBar#eventLaneScrollBar {{
    background: {alternate};
    margin: 0;
    border: 0;
}}
QAbstractScrollArea QScrollBar:vertical, QScrollBar#eventLaneScrollBar {{
    width: 12px;
}}
QAbstractScrollArea QScrollBar:horizontal {{
    height: 12px;
}}
QAbstractScrollArea QScrollBar::handle, QScrollBar#eventLaneScrollBar::handle {{
    background: {scroll_handle};
    border: 2px solid {alternate};
    border-radius: 5px;
}}
QAbstractScrollArea QScrollBar::handle:vertical, QScrollBar#eventLaneScrollBar::handle {{
    min-height: 22px;
}}
QAbstractScrollArea QScrollBar::handle:horizontal {{
    min-width: 22px;
}}
QAbstractScrollArea QScrollBar::handle:hover, QScrollBar#eventLaneScrollBar::handle:hover {{
    background: {muted};
}}
QAbstractScrollArea QScrollBar::add-line:vertical, QAbstractScrollArea QScrollBar::sub-line:vertical,
QScrollBar#eventLaneScrollBar::add-line, QScrollBar#eventLaneScrollBar::sub-line {{
    height: 0;
}}
QAbstractScrollArea QScrollBar::add-line:horizontal, QAbstractScrollArea QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QAbstractScrollArea QScrollBar::add-page, QAbstractScrollArea QScrollBar::sub-page,
QScrollBar#eventLaneScrollBar::add-page, QScrollBar#eventLaneScrollBar::sub-page {{
    background: transparent;
}}
QAbstractScrollArea::corner {{
    background: {alternate};
}}
QSplitter::handle:horizontal {{
    background: {paper};
    border-left: 1px solid {line};
}}
QSplitter#centerWorkspace::handle:vertical {{
    background: {TIMELINE_BACKGROUND};
    border-top: 1px solid {TIMELINE_GRID};
}}
QSplitter#annotationSidebar::handle:vertical {{
    background: {sidebar};
    border-top: 1px solid {line};
}}
QSplitter::handle:hover {{
    background: {accent};
}}
QMenuBar, QMenu {{
    background-color: {paper};
    color: {ink};
}}
QMenu {{
    border: 1px solid {line};
}}
QMenu::item {{
    padding: 3px 16px;
    min-height: 18px;
}}
QMenu::item:selected, QMenuBar::item:selected {{
    background-color: {selection};
}}
"""

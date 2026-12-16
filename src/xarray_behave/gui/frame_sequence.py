"""A nine-frame filmstrip registered to the audio time axis."""

import logging
from functools import partial
from typing import NamedTuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from . import modern_video, utils
from .style_profile import TEXT_MUTED, TIME_AXIS_WIDTH, TIMELINE_BACKGROUND, TIMELINE_PLAYHEAD
from .views import movie_crop

logger = logging.getLogger(__name__)
COUNT = 9


class _Tile(NamedTuple):
    index: int
    x0: int
    x1: int
    y0: int
    y1: int
    flip_lr: bool
    flip_ud: bool


def sequence_times(start, stop, playhead):
    """Keep the bins fixed during playback, even on a partial or overlapping last page."""
    times = start + (np.arange(COUNT) + 0.5) * ((stop - start) / COUNT)
    fraction = min(1.0, max(0.0, (playhead - start) / (stop - start))) if stop > start else 0.0
    active = min(int(fraction * COUNT), COUNT - 1)
    times[active] = min(stop, max(start, playhead))
    return times, active, fraction


def _tiles(model, frames, times):
    """Snapshot frame numbers and per-frame crops on the GUI thread."""
    reader = model.vr
    positions = None
    center = 0
    use_poses = "pose_positions_allo" in model.ds
    if (model.crop or model.show_poses or model.show_dot) and (use_poses or "body_positions" in model.ds):
        data = model.ds.pose_positions_allo if use_poses else model.ds.body_positions
        center = min(model.pose_center_index if use_poses else 1, data.shape[2] - 1)
        indices = utils.find_nearest_idx(model.ds.time.data, times)
        positions = np.asarray(data.data[indices])
    crops = []
    width, height = reader.frame_width, reader.frame_height
    # The Open dialog specifies the crop width in pixels.
    radius = model.box_size // 2
    for i, frame in enumerate(frames):
        target = None
        if model.crop and positions is not None:
            points = positions[i, model.focal_fly]
            target = points[center]
            if not np.isfinite(target).all():
                valid = points[np.isfinite(points).all(axis=1)]
                target = valid.mean(axis=0) if len(valid) else None
        (x0, x1), (y0, y1) = movie_crop(target, radius, width, height)
        if model.maintain_custom_crop:
            x, y = model.movie_view.viewBox.viewRange()
            x0, x1 = max(0, int(x[0])), min(width, int(x[1]))
            y0, y1 = max(0, int(y[0])), min(height, int(y[1]))
        crops.append(_Tile(int(frame), x0, x1, y0, y1, model.frame_fliplr, model.frame_flipud) if np.isfinite(frame) else None)
    return crops, positions, center


def _thumbnail(reader, key):
    index, x0, x1, y0, y1, flip_lr, flip_ud = key
    try:
        frame = reader[index]
    except Exception:
        logger.exception("Could not read video frame %s", index)
        return None
    if frame is None or x1 <= x0 or y1 <= y0:
        return None
    if flip_lr:
        frame = frame[:, ::-1]
    if flip_ud:
        frame = frame[::-1]
    rgb = np.ascontiguousarray(frame[y0:y1, x0:x1])
    h, w = rgb.shape[:2]
    image = QtGui.QImage(rgb.data, w, h, rgb.strides[0], QtGui.QImage.Format_RGB888)
    if max(h, w) > 384:
        return image.scaled(384, 384, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    return image.copy()  # Do not keep full decoded video buffers alive.


class _PreviewDecoder(QtCore.QObject):
    """Only one batch at a time. Never seek the playback decoder from a worker."""

    ready = QtCore.Signal(object, object)

    def __init__(self, filename):
        super().__init__()
        self.filename = filename
        self.reader = None

    def decode(self, keys):
        images = dict.fromkeys(keys)
        try:
            if self.reader is None:
                self.reader = modern_video.PyAVVideoReader(self.filename)
            for key in keys:
                images[key] = _thumbnail(self.reader, key)
        except Exception:
            logger.exception("Could not load video sequence")
        self.ready.emit(self, images)


class FrameSequence(QtWidgets.QWidget):
    seek = QtCore.Signal(float)
    frame_clicked = QtCore.Signal(int, bool)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.setMinimumHeight(64)
        self.setContentsMargins(TIME_AXIS_WIDTH + 1, 0, 1, 0)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Move to seek. Click to center. Shift-click to annotate. C toggles cropping. F changes the focal fly.")
        self.clear()

    def clear(self):
        self._source = self._decoder = None
        self._window = None
        self._hover_fraction = None
        self._busy = False
        self.keys = []
        self._wanted = set()
        self.images = {}
        self.update()

    def window_changed(self):
        x = self.model.x
        return not len(x) or self._window != (x[0], x[-1])

    def update_frame(self):
        m = self.model
        if m.vr is None or not len(getattr(m, "x", ())):
            self.clear()
            return
        if self._source is not m.vr:
            self.clear()
            self._source = m.vr
            if getattr(m.vr, "filename", None):
                self._decoder = _PreviewDecoder(m.vr.filename)
                self._decoder.ready.connect(self._loaded)
        self._window = m.x[0], m.x[-1]
        times, self.active, self.fraction = sequence_times(*self._window, m._sample_seconds(m.t0))
        # During playback keep the covered bin's midpoint ready for when the cursor moves on.
        if not m.STOP or m._playback_window_start is not None:
            midpoint = m.x[0] + (self.active + 0.5) * (m.x[-1] - m.x[0]) / COUNT
            times = np.append(times, midpoint)
        frames = m._video_frames_at(times)
        # Labels, crops and annotations should refer to the same exposure.
        frame_times = m._active_video_frame_times()
        if frame_times is not None and len(frame_times):
            times = frame_times[frames]
        self.times = times[:COUNT]
        keys, self.positions, self.center = _tiles(m, frames, times)
        self.keys = keys[:COUNT]
        self._wanted = set(keys) - {None}
        self.images = {key: self.images[key] for key in self._wanted if key in self.images}
        current = self.keys[self.active]
        if current is not None and current not in self.images:
            self.images[current] = _thumbnail(m.vr, current)
        self._request_missing()
        self.update()

    def _request_missing(self):
        if self._busy:
            return
        keys = sorted(self._wanted - self.images.keys())
        if not keys:
            return
        if self._decoder is None:  # In-memory readers have no second file handle.
            self.images.update((key, _thumbnail(self._source, key)) for key in keys)
        else:
            self._busy = True
            QtCore.QThreadPool.globalInstance().start(partial(self._decoder.decode, keys))

    @QtCore.Slot(object, object)
    def _loaded(self, decoder, images):
        if decoder is not self._decoder:
            return
        self._busy = False
        # A seek may have changed the visible window during decoding.
        self.images.update((key, image) for key, image in images.items() if key in self._wanted)
        self._request_missing()
        self.update()

    def _pointer_fraction(self, event):
        area = self.contentsRect()
        pos = event.position().toPoint()
        if not self.keys or not area.contains(pos):
            return None
        return (pos.x() - area.left()) / max(1, area.width() - 1)

    def mouseMoveEvent(self, event):
        fraction = self._pointer_fraction(event)
        if not event.buttons() and fraction is not None and fraction != self._hover_fraction:
            start, stop = self._window
            self.seek.emit(float(start + fraction * (stop - start)))
        self._hover_fraction = fraction

    def leaveEvent(self, event):
        self._hover_fraction = None
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        fraction = self._pointer_fraction(event)
        if event.button() != QtCore.Qt.LeftButton or fraction is None:
            return
        index = min(int(fraction * COUNT), COUNT - 1)
        key = self.keys[index]
        if self.images.get(key) is not None and event.modifiers() in (QtCore.Qt.NoModifier, QtCore.Qt.ShiftModifier):
            self.frame_clicked.emit(key.index, event.modifiers() == QtCore.Qt.ShiftModifier)

    def paintEvent(self, event):
        with QtGui.QPainter(self) as painter:
            self._paint_strip(painter)

    def _paint_strip(self, painter):
        painter.fillRect(self.rect(), QtGui.QColor(TIMELINE_BACKGROUND))
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        area = self.contentsRect()
        step = area.width() / COUNT
        for i, key in enumerate(self.keys):
            color = QtGui.QColor(TIMELINE_PLAYHEAD if i == self.active else TEXT_MUTED)
            cell = QtCore.QRectF(area.x() + i * step, 0, step, area.height())
            frame = cell.adjusted(2, 3, -2, -22)
            image = self.images.get(key)
            if image is not None:
                size = QtCore.QSizeF(image.size()).scaled(frame.size(), QtCore.Qt.KeepAspectRatio)
                rect = QtCore.QRectF(QtCore.QPointF(), size)
                rect.moveCenter(frame.center())
                painter.drawImage(rect, image)
                self._paint_positions(painter, rect, i)
                if i == self.active:
                    painter.setPen(QtGui.QPen(color, 2))
                    painter.drawRect(rect.adjusted(-1, -1, 1, 1))
            painter.setPen(color)
            label = f"{self.times[i]:.3f}"
            if painter.fontMetrics().horizontalAdvance(label) < step:
                painter.drawText(cell.adjusted(0, cell.height() - 21, 0, -3), QtCore.Qt.AlignCenter, label)
        if self.keys:
            x = round(area.left() + self.fraction * (area.width() - 1))
            painter.fillRect(x - 1, area.bottom() - 4, 3, 5, QtGui.QColor(TIMELINE_PLAYHEAD))

    def _paint_positions(self, painter, rect, i):
        m = self.model
        if self.positions is None or not (m.show_poses or m.show_dot):
            return
        tile = self.keys[i]
        painter.save()
        painter.setClipRect(rect)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        for fly, points in enumerate(self.positions[i]):
            for part, (y, x) in enumerate(points):
                if not (tile.x0 <= x < tile.x1 and tile.y0 <= y < tile.y1):
                    continue
                point = QtCore.QPointF(
                    rect.left() + (x - tile.x0) * rect.width() / (tile.x1 - tile.x0),
                    rect.top() + (y - tile.y0) * rect.height() / (tile.y1 - tile.y0),
                )
                if m.show_poses:
                    painter.setPen(QtGui.QPen(QtGui.QColor(*m.bodypart_colors[part]), 3, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
                    painter.drawPoint(point)
                if m.show_dot and part == self.center:
                    painter.setPen(QtGui.QPen(QtGui.QColor(*m.fly_colors[fly]), 2))
                    painter.drawEllipse(point, 4, 4)
        painter.restore()

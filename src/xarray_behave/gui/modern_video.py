from __future__ import annotations

import logging
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Restarting a threaded decoder also discards its pending frames.
_MIN_SEEK_SAVING = 16


def _sample_table(stream):
    """Use a container table only if it includes every frame, not just keyframes."""
    entries = getattr(stream, "index_entries", ())
    if not stream.frames or len(entries) != stream.frames:
        return None
    return np.fromiter(
        ((e.timestamp, e.is_keyframe, e.is_discard) for e in entries),
        dtype=[("time", "i8"), ("key", "?"), ("discard", "?")],
        count=len(entries),
    )


def _packet_index(filename, stream_index):
    """Read packet headers in a separate container so playback keeps its position."""
    import av

    times = array("q")
    key_times = []
    with av.open(filename) as container:
        for packet in container.demux(container.streams[stream_index]):
            if not packet.size or packet.is_discard:
                continue
            if packet.pts is None:
                return None
            times.append(packet.pts)
            if packet.is_keyframe:
                key_times.append(packet.pts)
    if not times:
        return None
    pts = np.asarray(times)
    pts.sort()  # B-frames can arrive out of presentation order.
    return pts, np.searchsorted(pts, sorted(key_times))


class PyAVVideoReader:
    """Read by decoded frame number, independently of the camera/audio clock."""

    def __init__(self, filename: str | Path):
        try:
            import av  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency checked at runtime
            raise RuntimeError("PyAV is required for video display") from exc

        self.filename = str(Path(filename).expanduser().resolve())
        self._av = av
        self._open()
        self.frame_rate = self._rate_hz(self._stream)
        self.frame_width = int(getattr(self._stream, "width", 0) or 0)
        self.frame_height = int(getattr(self._stream, "height", 0) or 0)
        self.frame_shape = (self.frame_height, self.frame_width, 3)
        self.number_of_frames = int(self._stream.frames or 0)

        # Cache decoded frames, including skipped neighbours, without converting
        # them to RGB. Limit each decoder to 16 frames or roughly 32 MiB.
        pixels = max(1, self.frame_width * self.frame_height)
        self._cache_size = max(1, min(16, (32 << 20) // (3 * pixels)))
        self._cache = OrderedDict()
        self._pts = None
        self._keyframes = None
        self._scan_pending = True
        table = _sample_table(self._stream)
        if table is not None:
            self._use_sample_table(table)
        if not self.number_of_frames:
            self._ensure_index()
            if not self.number_of_frames:
                self.number_of_frames = int(np.ceil(max(0.0, self._duration_seconds()) * self.frame_rate))

    def _open(self):
        self._container = self._av.open(self.filename)
        self._stream = next((stream for stream in self._container.streams if stream.type == "video"), None)
        if self._stream is None:
            self.close()
            raise RuntimeError(f"No video stream in {self.filename}")
        self._stream.thread_type = "AUTO"
        self._decoder = None
        self._next_index = 0
        self._last_pts = None
        self._after_seek = False

    def _use_sample_table(self, table):
        # Edit lists can exclude samples that the header still counts.
        if table["discard"].any():
            table = table[~table["discard"]]
            self.number_of_frames = len(table)
            if not len(table) or self._stream.codec_context.has_b_frames:
                return
        pts = table["time"].copy()
        if self._stream.codec_context.has_b_frames:
            # The table lists decode times. Only a uniform cadence lets us infer
            # presentation times without inspecting the packets.
            rate = self._stream.guessed_rate
            if not rate or rate != self._stream.average_rate or self._stream.start_time is None:
                return
            step = 1 / float(rate * self._stream.time_base)
            if np.any(np.abs(np.diff(pts) - step) > 1):
                return
            pts += self._stream.start_time - pts[0]
        self._set_index(pts, np.flatnonzero(table["key"]))

    def _set_index(self, pts, keys):
        if not self.number_of_frames:
            self.number_of_frames = len(pts)
        if len(pts) == self.number_of_frames and np.all(np.diff(pts) > 0):
            self._pts, self._keyframes = pts, keys
            self._scan_pending = False

    def _ensure_index(self):
        if self._scan_pending:
            self._scan_pending = False
            index = _packet_index(self.filename, self._stream.index)
            if index is not None:
                self._set_index(*index)

    def __getitem__(self, index: int):
        return self.read(index)[1]

    @property
    def dtype(self):
        return np.uint8

    @property
    def shape(self):
        return (self.number_of_frames, *self.frame_shape)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def frame_times(self):
        """Presentation times relative to the first image, for videos without camera stamps."""
        self._ensure_index()
        if self._pts is None:
            return np.arange(self.number_of_frames) / self.frame_rate
        return (self._pts - self._pts[0]) * float(self._stream.time_base)

    def frame_at_seconds(self, seconds: float):
        self._ensure_index()
        if self._pts is None:
            return self[int(max(0.0, seconds) * self.frame_rate + 0.5)]
        target = self._pts[0] + seconds / float(self._stream.time_base)
        index = int(np.searchsorted(self._pts, target))
        if 0 < index < len(self._pts) and target - self._pts[index - 1] < self._pts[index] - target:
            index -= 1
        return self[index]

    def _rewind(self):
        # Seeking to zero need not reach the first packet (e.g. negative start times).
        self._decoder = None
        self._container.close()
        self._open()

    def _position(self, index):
        forward = index >= self._next_index
        if forward and index <= self._next_index + _MIN_SEEK_SAVING:
            return
        self._ensure_index()
        k = np.searchsorted(self._keyframes, index, side="right") if self._keyframes is not None else 0
        if not k:
            if not forward:
                self._rewind()
            return
        anchor = int(self._keyframes[k - 1])
        if forward and anchor <= self._next_index + _MIN_SEEK_SAVING:
            return  # Continuing from here is cheaper than decoding this group again.
        self._decoder = None
        self._after_seek = True
        self._container.seek(int(self._pts[anchor]), stream=self._stream, backward=True, any_frame=False)
        self._next_index = anchor

    def _disable_seeking(self):
        logger.warning("Unreliable video timestamps or seek in %s. Counting frames from the start.", self.filename)
        self._scan_pending = False
        self._pts = self._keyframes = None

    def _matches_index(self, frame, i):
        if frame.pts == self._pts[i]:
            return True
        # Some camera MP4s assign decode timestamps to B-frames. Count decoded
        # images within each group, but require an exact landing at every keyframe.
        if frame.key_frame or frame.pts is None or not self._stream.codec_context.has_b_frames:
            return False
        k = np.searchsorted(self._keyframes, i, side="right")
        if not k or i == self._keyframes[k - 1]:
            return False
        start = self._keyframes[k - 1] + 1
        stop = self._keyframes[k] if k < len(self._keyframes) else len(self._pts)
        return frame.pts in self._pts[start:stop]

    def _decode_to(self, index):
        self._position(index)
        first = self._decoder is None
        if first:
            self._decoder = self._container.decode(self._stream)
        for i in range(self._next_index, index + 1):
            frame = next(self._decoder, None)
            if frame is None:
                return None
            if self._after_seek:
                if (first and not frame.key_frame) or not self._matches_index(frame, i):
                    return None  # Discard this seek and retry by counting from frame zero.
            elif self._scan_pending:
                # Even linear playback can reveal broken timestamps before we need the index.
                if frame.pts is None or (self._last_pts is not None and frame.pts <= self._last_pts):
                    self._disable_seeking()
                self._last_pts = frame.pts
            elif self._pts is not None and not self._matches_index(frame, i):
                self._disable_seeking()
            first = False
            self._cache[i] = frame
            self._cache.move_to_end(i)
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            self._next_index += 1
        return self._cache[index]

    def read(self, index: int):
        index = max(0, min(int(index), max(0, self.number_of_frames - 1)))
        frame = self._cache.get(index)
        if frame is None:
            try:
                frame = self._decode_to(index)
            except self._av.FFmpegError:
                if not self._after_seek:
                    raise
            if frame is None and self._after_seek:
                self._disable_seeking()
                self._cache.clear()
                self._rewind()
                frame = self._decode_to(index)
        if frame is None:
            return index, None
        rgb = frame.to_ndarray(format="rgb24")
        # Conversion already allocates for YUV. Native RGB may alias the cached
        # frame and tracking overlays draw directly into the returned array.
        return index, rgb.copy() if frame.format.name == "rgb24" else rgb

    def close(self):
        self._decoder = None
        if hasattr(self, "_cache"):
            self._cache.clear()
        container = getattr(self, "_container", None)
        self._container = None
        if container is not None:
            container.close()

    def _rate_hz(self, stream: Any) -> float:
        for attr in ("average_rate", "base_rate", "guessed_rate"):
            value = getattr(stream, attr, None)
            if value:
                return float(value)
        return 30.0

    def _duration_seconds(self) -> float:
        if getattr(self._stream, "duration", None) is not None and getattr(self._stream, "time_base", None) is not None:
            return float(self._stream.duration * self._stream.time_base)
        if getattr(self._container, "duration", None):
            return float(self._container.duration) / 1_000_000.0
        return 0.0

    def __del__(self):  # pragma: no cover - destructor behavior is runtime dependent
        self.close()

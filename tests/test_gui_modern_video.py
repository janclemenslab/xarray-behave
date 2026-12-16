import sys
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from xarray_behave.gui.modern_video import PyAVVideoReader


def fake_reader(monkeypatch, *, broken_seek=False, unordered=False, discarded=False, b_frames=False):
    """The pixel value labels the decoded frame independently of its timestamp."""
    count = 100
    pts = np.arange(count) + 10
    if unordered:
        pts[:5] = [10, 13, 12, 14, 11]
        pts[40:45] = pts[:5] + 40
    frames = []
    entries = []
    for i, timestamp in enumerate(pts):
        rgb = np.full((2, 2, 3), i, dtype=np.uint8)
        frames.append(SimpleNamespace(pts=timestamp, key_frame=i % 40 == 0, format=SimpleNamespace(name="rgb24"), to_ndarray=lambda format, rgb=rgb: rgb))
        entries.append(SimpleNamespace(timestamp=i + 10, is_keyframe=i % 40 == 0, is_discard=False))
    if discarded:
        entries.insert(0, SimpleNamespace(timestamp=9, is_keyframe=True, is_discard=True))
    stream = SimpleNamespace(
        type="video",
        average_rate=4,
        guessed_rate=4,
        start_time=10,
        time_base=Fraction(1, 4),
        width=2,
        height=2,
        frames=len(entries),
        index_entries=entries,
        codec_context=SimpleNamespace(has_b_frames=b_frames),
    )
    seeks, decodes = [], []

    def open_video(path):
        start = 0

        def seek(pts, **kwargs):
            nonlocal start
            seeks.append(pts)
            start = 0 if broken_seek else pts - 10

        def decode(stream):
            decodes.append(start)
            return iter(frames[start:])

        return SimpleNamespace(streams=[stream], seek=seek, decode=decode, close=lambda: None)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_video))
    return PyAVVideoReader("video.mp4"), stream, seeks, decodes


def test_seeks_only_when_a_keyframe_can_skip_work(monkeypatch):
    reader, stream, seeks, decodes = fake_reader(monkeypatch)
    assert stream.thread_type == "AUTO"
    for i in [0, 1, 1, 2, 7, 32]:  # More than a second forward, same keyframe.
        assert np.all(reader[i] == i)
    assert not seeks
    assert decodes == [0]
    assert np.all(reader[87] == 87)
    assert seeks == [90]  # Keyframe 80 plus the stream's initial offset.
    reader[87][:] = 99
    for i in [87, 86, 82, 88]:  # Includes skipped frames in the cache.
        assert np.all(reader[i] == i)
    assert decodes == [0, 80]
    assert np.all(reader[3] == 3)
    assert seeks == [90, 10]
    assert np.all(reader.frame_at_seconds(0.125) == 1)
    assert np.all(reader.frame_at_seconds(0.3) == 1)
    assert np.all(reader.frame_at_seconds(100) == 99)
    assert np.all(reader[-1] == 0)
    reader.close()


def test_nonmonotonic_timestamps_preserve_decoded_order(monkeypatch):
    reader, _, seeks, decodes = fake_reader(monkeypatch, unordered=True)
    for i in [24, 1, 2, 3, 4, 87, 5]:
        assert np.all(reader[i] == i)
    assert not seeks
    assert decodes == [0, 0, 0]
    assert np.all(reader.frame_at_seconds(0.125) == 1)
    reader.close()


def test_reordered_b_frames_keep_verified_keyframe_seeks(monkeypatch):
    reader, _, seeks, decodes = fake_reader(monkeypatch, unordered=True, b_frames=True)
    for i in [3, 84, 44, 41, 5]:
        assert np.all(reader[i] == i)
    assert seeks == [90, 50, 10]
    assert decodes == [0, 80, 40, 0]
    reader.close()


@pytest.mark.parametrize("b_frames", [False, True])
def test_incorrect_keyframe_landing_retries_from_start(monkeypatch, b_frames):
    reader, _, seeks, decodes = fake_reader(monkeypatch, broken_seek=True, b_frames=b_frames)
    for i in [89, 84, 5, 65]:
        assert np.all(reader[i] == i)
    assert seeks == [90]
    assert decodes == [0, 0, 0]
    reader.close()


def test_excludes_discarded_samples_from_frame_count(monkeypatch):
    reader, stream, _, _ = fake_reader(monkeypatch, discarded=True)
    assert stream.frames == 101
    assert reader.number_of_frames == len(reader.frame_times) == 100
    assert reader.frame_times[0] == 0
    index, frame = reader.read(100)
    assert index == 99 and np.all(frame == 99)
    reader.close()


@pytest.mark.parametrize("extension,b_frames", [("mp4", 0), ("mp4", 2), ("mkv", 0)])
def test_variable_rate_video_matches_sequential_decode(tmp_path, extension, b_frames):
    path = tmp_path / f"variable.{extension}"
    ticks = np.arange(60) + 5
    ticks[20:] += 10
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.gop_size = 10
        stream.codec_context.max_b_frames = b_frames
        for i, pts in enumerate(ticks):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 4, dtype=np.uint8), format="rgb24")
            frame.pts = int(pts)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    with av.open(str(path)) as container:
        expected = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    reader = PyAVVideoReader(path)
    try:
        assert reader.number_of_frames == len(expected) == len(ticks)
        np.testing.assert_allclose(reader.frame_times, (ticks - ticks[0]) / 25)
        for i in [48, 47, 49, 1, 20, 0, 59, 19, 58]:
            np.testing.assert_array_equal(reader[i], expected[i])
        reader[58][:] = 255
        np.testing.assert_array_equal(reader[58], expected[58])
        np.testing.assert_array_equal(reader.frame_at_seconds(0.8), expected[19])
        np.testing.assert_array_equal(reader.frame_at_seconds(1.19), expected[20])
    finally:
        reader.close()

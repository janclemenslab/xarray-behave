import h5py
import numpy as np
import scipy.io
from typing import Optional

from .. import io


@io.register_provider
class FlySongSegmenter(io.BaseProvider):
    KIND = "annotations"
    NAME = "FlySongSegmenter"
    SUFFIXES = ["_song.mat"]

    def load(self, filename: Optional[str] = None):
        """Load output produced by FlySongSegmenter."""
        if filename is None:
            filename = self.path

        res = dict()
        try:
            d = scipy.io.loadmat(filename)
            res["pulse_times_samples"] = d["pInf"][0, 0]["wc"]
            res["pulse_labels"] = d["pInf"][0, 0]["pulseLabels"]
            res["song_mask"] = d["bInf"][0, 0]["Mask"].T  # 0 - silence, 1 - pulse, 2 - sine
        except NotImplementedError:
            with h5py.File(filename, "r") as f:
                res["pulse_times_samples"] = f["pInf/wc"][:].T
                res["pulse_labels"] = f["pInf/pulseLabels"][:].T
                res["song_mask"] = f["bInf/Mask"][:]

        sine_song = res["song_mask"] == 2
        fs = 10_000  # Hz

        res["event_names"] = ["song_pulse_any_fss", "song_pulse_slow_fss", "song_pulse_fast_fss", "sine_fss"]
        res["event_categories"] = ["event", "event", "event", "event"]
        res["event_indices"] = [
            res["pulse_times_samples"],
            res["pulse_times_samples"][res["pulse_labels"] == 1],
            res["pulse_times_samples"][res["pulse_labels"] == 0],
            np.where(sine_song == 2)[0],
        ]
        # extract event_seconds
        event_seconds = {
            "song_pulse_any_fss": res["pulse_times_samples"] / fs,
            "song_pulse_slow_fss": res["pulse_times_samples"][res["pulse_labels"] == 1] / fs,
            "song_pulse_fast_fss": res["pulse_times_samples"][res["pulse_labels"] == 0] / fs,
            "sine_fss": np.where(sine_song == 2)[0] / fs,
        }
        # event_categories
        event_categories = {}
        for cat, typ in zip(event_seconds.keys(), ["event", "event", "event", "event"]):
            event_categories[cat] = typ
        return event_seconds, event_categories

"""Tracks loaders

should return:
    x: np.array[frames, tracks(flies), body_parts, y/x]
    track_names: List
    body_parts: List[str]
    frame_numbers List[np.intp]
"""

import h5py
import numpy as np
import pandas as pd
from typing import Optional
import logging
import xarray as xr

from .. import io

logger = logging.getLogger(__name__)


class Tracks:
    def make(self, filename: Optional[str] = None):
        if filename is None:
            filename = self.path

        body_pos, track_names, chamber_names, body_parts, frame_numbers, background = self.load(filename)

        positions = xr.DataArray(
            data=body_pos,
            dims=["frame_number", "flies", "bodyparts", "coords"],
            coords={
                "frame_number": frame_numbers,
                "bodyparts": body_parts,
                "flies": track_names,
                "chambers": (("flies"), chamber_names),
                "coords": ["y", "x"],
            },
            attrs={
                "description": 'coords are "allocentric" - rel. to the full frame',
                "type": "tracks",
                "spatial_units": "pixels",
                "loader": self.NAME,
                "kind": self.KIND,
                "path": filename,
            },
        )
        if background is not None:
            positions.attrs["background"] = background
        return positions


@io.register_provider
class Ethotracker(Tracks, io.BaseProvider):
    KIND = "tracks"
    NAME = "ethotracker"
    SUFFIXES = ["_tracks.h5", "_tracks_fixed.h5"]

    def load(self, filename: Optional[str] = None):
        """Load tracker data"""
        if filename is None:
            filename = self.path

        with h5py.File(filename, "r") as f:
            data = f.get("data", f)
            first_tracked_frame = data.attrs["start_frame"]
            last_tracked_frame = data.attrs["frame_count"]
            frames = slice(first_tracked_frame, last_tracked_frame)
            lines = data["lines"][frames]
            centers = data["centers"][frames]
            origins = data["chambers_bounding_box"][1:, 0, :][:, np.newaxis, :]
            background = data["background"][:]

        # Line endpoints are stored in x/y, centers and chamber origins in y/x.
        heads = lines[..., 0, ::-1] + origins
        tails = lines[..., 1, ::-1] + origins
        body_parts = ["head", "center", "tail"]
        nframes, nb_chambers, nb_flies, ncoords = centers.shape
        positions = np.stack((heads, centers + origins, tails), axis=3)
        x = positions.reshape(nframes, nb_chambers * nb_flies, len(body_parts), ncoords)
        frame_numbers = np.arange(first_tracked_frame, last_tracked_frame, dtype=np.intp)
        track_names = np.arange(x.shape[1])
        chamber_names = np.repeat(np.arange(nb_chambers), nb_flies)
        return x, track_names, chamber_names, body_parts, frame_numbers, background


@io.register_provider
class CSV_tracks(Tracks, io.BaseProvider):
    KIND = "tracks"
    NAME = "generic csv"
    SUFFIXES = ["_tracks.csv"]

    def load(self, filename: Optional[str] = None):
        """Load tracker data from CSV file.

        Head of the CSV file should look like this:
        track	track1	track1	track1	track1	track1	track1
        part	a	    a	    b	    b  	    c	    c
        coord	x	    y	    x	    y	    x	    y
        0       0.09    0.09    0.09    0.09    0.09    0.09
        1       0.09    0.09    0.09    0.09    0.09    0.09
        2       0.09    0.09    0.09    0.09    0.09    0.09
        ...

        First column contains the framenumber (does not need to start at 0),
        remaining columns contain coordinate data for different tracks/trackparts.

        Args:
            filename (Optional[str], optional): Path to the CSV file. Defaults to None.

        Returns:
            x: np.array([frames, tracks, parts, coords (y/x)]), track_names: List[], track_parts: List[], frame_numbers, background: np.array[np.intp]
        """

        if filename is None:
            filename = self.path
        logger.warning("Loading tracks from CSV.")
        df = pd.read_csv(filename, header=[0, 1, 2], index_col=0)
        track_names = df.columns.levels[df.columns.names.index("track")].to_list()
        track_parts = df.columns.levels[df.columns.names.index("part")].to_list()
        track_coord = df.columns.levels[df.columns.names.index("coord")].to_list()
        coord_order = [track_coord.index("y"), track_coord.index("x")]
        x = np.reshape(df.values, (-1, len(track_names), len(track_parts), len(track_coord)))
        x = x[..., coord_order]
        frame_numbers = df.index.to_numpy().astype(np.intp)
        background = None
        # TODO: Accept optional header "chamber" for multi-chamber tracks
        chamber_names = np.repeat(1, len(track_names))
        return x, track_names, chamber_names, track_parts, frame_numbers, background

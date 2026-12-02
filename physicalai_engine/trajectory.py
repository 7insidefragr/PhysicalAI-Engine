"""Stream a replay as a NumPy-compatible ZIP, one fluid-position array per frame."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def write_array(archive, key, array):
    with archive.open(key + ".npy", "w", force_zip64=True) as entry:
        np.lib.format.write_array(entry, np.asarray(array), allow_pickle=False)


@contextmanager
def record(path, times, tank, spacing, height, backend):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as stream, ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            metadata = dict(format_version=1, time=times, spacing=spacing, height=height,
                            volume=tank.volume, nwater=tank.nwater, backend=backend)
            for key, value in metadata.items():
                write_array(archive, key, value)
            yield lambda i, xyz: write_array(archive, f"position_{i:05d}", xyz)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Trajectory:
    def __init__(self, path):
        self.data = np.load(path, allow_pickle=False)
        try:
            if "format_version" not in self.data.files:
                raise ValueError("This file has no particle replay. Rerun the solver with --trajectory.")
            if int(self.data["format_version"]) != 1:
                raise ValueError("Unsupported replay format")
            self.time = self.data["time"]
            self.spacing = float(self.data["spacing"])
            self.height = float(self.data["height"])
            self.volume = float(self.data["volume"])
            self.count = int(self.data["nwater"])
            if self.time.ndim != 1 or not len(self.time) or not np.isfinite(self.time).all() or np.any(np.diff(self.time) <= 0):
                raise ValueError("Invalid trajectory times")
            missing = {f"position_{i:05d}" for i in range(len(self.time))}.difference(self.data.files)
            if missing or not (self.volume > 0 and self.spacing > 0 and self.count > 0):
                raise ValueError("Incomplete particle export")
        except BaseException:
            self.data.close()
            raise

    def frame(self, i):
        xyz = self.data[f"position_{i:05d}"]
        if xyz.shape != (self.count, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid positions in frame {i}")
        return xyz

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.data.close()

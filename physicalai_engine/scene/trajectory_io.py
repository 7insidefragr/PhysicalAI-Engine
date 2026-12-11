"""Stream variable-size liquid particle frames into a NumPy-compatible ZIP (``np.load`` reads it)."""
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..trajectory import write_array


class ParticleWriter:
    """Keys: ``time``, ``spacing``, ``format_version`` and ``position_00000`` ... (N_i, 3) float32 metres."""

    def __init__(self, path, times, spacing):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, self.temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".partial")
        self.stream = os.fdopen(fd, "wb")
        self.archive = ZipFile(self.stream, "w", ZIP_DEFLATED, compresslevel=1)
        for key, value in dict(format_version=2, time=times, spacing=spacing).items():
            write_array(self.archive, key, value)

    def write(self, frame, points):
        write_array(self.archive, f"position_{frame:05d}", np.asarray(points, "f4"))

    def close(self, keep=True):
        self.archive.close()
        self.stream.close()
        if keep:
            os.replace(self.temporary, self.path)
        else:
            Path(self.temporary).unlink(missing_ok=True)

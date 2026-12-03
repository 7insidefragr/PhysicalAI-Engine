import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import numpy as np

SUBSTEPS = 134
DT = .025 / SUBSTEPS
NSTEP = 32 * SUBSTEPS
TIMES = np.arange(20, 33) * .025
PHYSICAL_GPU = 'GPU-ea95b882-a697-e779-2eee-dc6a77fefc37'


def verify_card():
    inventory = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    cards = [line.split(', ') for line in inventory.splitlines()]
    selected = next(row for row in cards if row[1] == PHYSICAL_GPU)
    if int(selected[2]) < 2048:
        raise RuntimeError(f'Insufficient available memory on the target card: {selected}')
    os.environ['CUDA_VISIBLE_DEVICES'] = PHYSICAL_GPU
    driver = ctypes.WinDLL('nvcuda.dll')
    count, device = ctypes.c_int(), ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    if (driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetUuid(ctypes.byref(raw), device)):
        raise RuntimeError('Could not verify the single visible CUDA device')
    actual = 'GPU-' + str(uuid.UUID(bytes=bytes(raw)))
    if actual != PHYSICAL_GPU:
        raise RuntimeError(f'CUDA resolved {actual}, expected {PHYSICAL_GPU}')
    return dict(index=int(selected[0]), uuid=actual, visible_devices=count.value, inventory=cards)



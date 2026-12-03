"""Shared file formats and immutable experiment configuration."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASE = json.loads((ROOT / 'case.json').read_text(encoding='utf-8'))
CONFIG_KEYS = tuple(CASE['baseline'])

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return Path(path).read_text(encoding='utf-8')

def load(path):
    return json.loads(read(path))

def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def verify_lock():
    lock = load(ROOT / "lock.json")
    for name, expected in lock.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    return digest(ROOT / "lock.json")

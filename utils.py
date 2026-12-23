"""Small helpers: config hashing for the cache, timers, directories."""
import hashlib, json, os, time
from contextlib import contextmanager


def config_hash(*objs, length: int = 12) -> str:
    """Stable hash of (dataclass) configs -> used as cache key for generated data."""
    from dataclasses import asdict, is_dataclass
    payload = [asdict(o) if is_dataclass(o) else o for o in objs]
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:length]


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = time.perf_counter() - t0

"""Optional process-shared, data-only cache with one lock per evaluation key."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _pack(value):
    if isinstance(value, dict):
        return {"mapping": [[_pack(k), _pack(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_pack(x) for x in value]}
    if isinstance(value, list):
        return [_pack(x) for x in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("cache payload must contain finite plain data")


def _unpack(value):
    if isinstance(value, dict):
        if set(value) == {"mapping"}:
            return {_unpack(k): _unpack(v) for k, v in value["mapping"]}
        if set(value) == {"tuple"}:
            return tuple(_unpack(x) for x in value["tuple"])
        raise ValueError("invalid cache data")
    if isinstance(value, list):
        return [_unpack(x) for x in value]
    return value


@contextmanager
def _lock(path):
    with path.open("a+b") as handle:
        if os.name == "posix":
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        else:
            import msvcrt
            handle.seek(0); handle.write(b"0"); handle.flush(); handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(.05)
        try:
            yield
        finally:
            if os.name == "posix":
                fcntl.flock(handle, fcntl.LOCK_UN)
            else:
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def get_or_compute(namespace, key, compute, validate, statistics=None, directory=None):
    """Return (result, hit). Failed/non-verifiable results are never persisted.

    The caller validates the continuous witness and restores it on a hit.
    Locks prevent concurrent workers solving the same key simultaneously.
    Cache errors fall back to normal evaluation; model/solver errors propagate.
    """
    directory = directory or os.environ.get("LELMIN_STATE_CACHE_DIR")
    stats = statistics if statistics is not None else {}
    if not directory:
        return compute(), False
    identity = digest({"schema": 1, "namespace": namespace, "key": key})
    root = Path(directory).expanduser().resolve() / namespace / identity[:2]
    root.mkdir(parents=True, exist_ok=True)
    target = root / (identity + ".json")
    started = time.monotonic()
    with _lock(root / (identity + ".lock")):
        stats["shared_cache_wait_s"] = stats.get("shared_cache_wait_s", 0.) + time.monotonic()-started
        if target.exists():
            try:
                record = json.loads(target.read_text(encoding="utf-8"))
                if record["identity"] != identity:
                    raise ValueError("cache identity mismatch")
                result = _unpack(record["payload"])
                if validate(result):
                    stats["shared_cache_hits"] = stats.get("shared_cache_hits", 0) + 1
                    return result, True
            except (ValueError, TypeError, KeyError, OSError):
                pass
            stats["shared_cache_invalid"] = stats.get("shared_cache_invalid", 0) + 1
            target.unlink(missing_ok=True)
        stats["shared_cache_misses"] = stats.get("shared_cache_misses", 0) + 1
        result = compute()
        if validate(result):
            temporary = root / (identity + "." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_text(json.dumps({"schema": 1, "identity": identity,
                    "created_epoch": time.time(), "payload": _pack(result)}, allow_nan=False), encoding="utf-8")
                temporary.replace(target)
            except (ValueError, TypeError, OSError):
                temporary.unlink(missing_ok=True)
                stats["shared_cache_write_errors"] = stats.get("shared_cache_write_errors", 0) + 1
        return result, False

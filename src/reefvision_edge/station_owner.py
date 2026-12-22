"""Hold one operating-system owner for a station's mutable data directory."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def own_station(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the lock file's identity stable when a service terminates or crashes.
    with (directory / ".station-owner").open("a+b") as lock:
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Station directory already in use or unavailable for locking."
            ) from exc
        yield

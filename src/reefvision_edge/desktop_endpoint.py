"""Reserve one local desktop writer and publish its actual bound loopback socket."""

from __future__ import annotations

import errno
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


class DesktopAlreadyRunning(RuntimeError):
    """A process still holds the desktop database writer lease."""


@contextmanager
def desktop_endpoint(directory: Path, preferred_port: int) -> Iterator[socket.socket]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "desktop.writer.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise DesktopAlreadyRunning(
                "A desktop service is already starting or running."
            ) from exc
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as listener:
            if sys.platform == "win32":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                listener.bind(("127.0.0.1", preferred_port))
            except OSError as exc:
                if exc.errno not in {errno.EADDRINUSE, errno.EACCES, 10048, 10013}:
                    raise
                listener.bind(("127.0.0.1", 0))
            # The socket remains reserved throughout application initialization and uvicorn startup.
            port = listener.getsockname()[1]
            temporary = directory / f".desktop-port-{uuid4().hex}.tmp"
            try:
                temporary.write_text(f"{port}\n", encoding="ascii")
                # A reader polling the previous port can briefly deny replacement
                # on Windows. Keep both the writer lease and the reserved socket.
                for attempt in range(6):
                    try:
                        temporary.replace(directory / "desktop.port")
                        break
                    except PermissionError as exc:
                        if sys.platform != "win32" or exc.winerror not in (5, 32) or attempt == 5:
                            raise
                        time.sleep(0.02 * 2**attempt)
            finally:
                temporary.unlink(missing_ok=True)
            yield listener

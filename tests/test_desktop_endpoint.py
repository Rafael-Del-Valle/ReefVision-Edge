import socket
import sys
from contextlib import closing
from pathlib import Path

import pytest


def test_busy_loopback_port_moves_and_second_station_cannot_open_database(tmp_path):
    from reefvision_edge.desktop_endpoint import DesktopAlreadyRunning, desktop_endpoint

    with closing(socket.socket()) as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        occupied = other.getsockname()[1]
        with desktop_endpoint(tmp_path, occupied) as listener:
            port = listener.getsockname()[1]
            assert port != occupied
            assert int((tmp_path / "desktop.port").read_text()) == port
            with pytest.raises(DesktopAlreadyRunning), desktop_endpoint(tmp_path, occupied):
                pytest.fail("Second desktop writer started")
            assert int((tmp_path / "desktop.port").read_text()) == port
        with desktop_endpoint(tmp_path, port) as restarted:
            assert restarted.getsockname() == ("127.0.0.1", port)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
@pytest.mark.parametrize("transient", [True, False])
def test_port_publication_with_an_existing_reader(tmp_path, monkeypatch, transient):
    from reefvision_edge.desktop_endpoint import desktop_endpoint

    port_file = tmp_path / "desktop.port"
    port_file.write_text("54321\n", encoding="ascii")
    replace = Path.replace
    blocked = []
    with port_file.open("rb") as reader:

        def concurrent_reader(path, target):
            try:
                return replace(path, target)
            except PermissionError as exc:
                blocked.append(exc.winerror)
                if transient:
                    reader.close()
                raise

        monkeypatch.setattr(Path, "replace", concurrent_reader)
        if transient:
            with desktop_endpoint(tmp_path, 0) as listener:
                assert int(port_file.read_text()) == listener.getsockname()[1]
            assert blocked == [5]
        else:
            with pytest.raises(PermissionError), desktop_endpoint(tmp_path, 0):
                pytest.fail("A failed port publication must abort startup")
            assert len(blocked) <= 10
            assert int(port_file.read_text()) == 54321
    assert not list(tmp_path.glob(".desktop-port-*.tmp"))
    with desktop_endpoint(tmp_path, 0) as restarted:
        assert int(port_file.read_text()) == restarted.getsockname()[1]

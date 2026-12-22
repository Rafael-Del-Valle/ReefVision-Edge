"""The study and its fixture use the same private, local desktop session."""
import runpy
from pathlib import Path
from urllib.request import ProxyHandler

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_collection_passes_session_to_project_client_and_fixture(tmp_path, monkeypatch):
    script = runpy.run_path(str(ROOT / "scripts/study_packaged_collection.py"))
    assert script["station_url"]("1234\n") == "http://127.0.0.1:1234"
    for invalid in ["0", "65536", "1234/other", "1234@example.invalid"]:
        with pytest.raises(ValueError):
            script["station_url"](invalid)
    proof = "temporary-fixture"
    clients = []

    def stop_at_restore(args, **kwargs):
        assert proof not in args
        assert kwargs["env"]["EDGE_FIXTURE_SESSION"] == proof
        assert clients[0]["headers"]["X-Edge-Desktop"] == proof
        assert clients[0]["trust_env"] is False
        raise InterruptedError

    monkeypatch.setattr(script["subprocess"], "run", stop_at_restore)
    monkeypatch.setattr(script["httpx"], "Client", lambda **kw: clients.append(kw))
    with pytest.raises(InterruptedError):
        script["collect"](proof, "http://127.0.0.1:1234", None, tmp_path, 1, 1)


def test_fixture_uses_proof_only_on_loopback(tmp_path, monkeypatch):
    module = runpy.run_path(str(ROOT / "examples/field-research/restore.py"))
    restore = module["restore"]
    monkeypatch.setenv("EDGE_FIXTURE_SESSION", "temporary-fixture")

    class Opener:
        def __init__(self):
            self.addheaders = []

        def open(self, request, **_kwargs):
            assert request.full_url == "http://127.0.0.1:1234/api/health"
            assert self.addheaders == [("X-Edge-Desktop", "temporary-fixture")]
            raise InterruptedError

    def make_opener(*handlers):
        assert any(isinstance(h, ProxyHandler) and h.proxies == {} for h in handlers)
        assert any(isinstance(h, module["LocalRequests"]) for h in handlers)
        return Opener()

    monkeypatch.setitem(restore.__globals__, "build_opener", make_opener)
    with pytest.raises(ValueError):
        restore("https://invalid.example", tmp_path / "invalid")
    with pytest.raises(InterruptedError):
        restore("http://127.0.0.1:1234", tmp_path / "sample")

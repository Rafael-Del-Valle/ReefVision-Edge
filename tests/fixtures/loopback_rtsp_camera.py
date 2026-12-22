"""Generated RTP/JPEG camera fixture. Serves one RTSP-over-TCP subscriber on loopback."""

from __future__ import annotations

import socket
import struct
import threading
import time
from functools import lru_cache

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 160, 96, 10
COLORS = {"blue": (200, 25, 25), "red": (25, 25, 200), "green": (25, 200, 25)}


@lru_cache(maxsize=768)
def jpeg_payload(color: str, counter: int) -> bytes:
    frame = np.full((HEIGHT, WIDTH, 3), COLORS[color], dtype=np.uint8)
    for bit in range(8):
        frame[8:24, 8 + bit * 16 : 20 + bit * 16] = 245 if counter & (1 << bit) else 8
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    data = encoded.tobytes()
    # RFC 2435 sends the entropy-coded scan and quantization tables separately.
    tables = {}
    pos = 2
    while pos < len(data):
        marker = data[pos : pos + 2]
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        segment = data[pos + 4 : pos + 2 + length]
        if marker == b"\xff\xdb":
            for start in range(0, len(segment), 65):
                tables[segment[start]] = segment[start + 1 : start + 65]
        if marker == b"\xff\xc0":
            assert segment[7] == 0x22, "Fixture expects baseline JPEG with 4:2:0 sampling"
        pos += 2 + length
        if marker == b"\xff\xda":
            assert set(tables) == {0, 1} and data[-2:] == b"\xff\xd9"
            q = tables[0] + tables[1]
            header = bytes([0, 0, 0, 0, 1, 255, WIDTH // 8, HEIGHT // 8])
            return header + struct.pack("!BBH", 0, 0, len(q)) + q + data[pos:-2]
    raise ValueError("Missing JPEG scan")


class LoopbackCamera:
    def __init__(self, color: str, port: int = 0):
        self.color = color
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", port))
        self.port = self.listener.getsockname()[1]
        self.url = f"rtsp://127.0.0.1:{self.port}/fixture"
        self.listener.listen(1)
        self.listener.settimeout(0.2)
        self.stop_event = threading.Event()
        self.play_sessions = 0
        self.sent = 0
        self.fault = None
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        try:
            while not self.stop_event.is_set():
                try:
                    sock, _ = self.listener.accept()
                except TimeoutError:
                    continue
                try:
                    with sock:
                        self.session(sock)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    continue
        except OSError as exc:
            if not self.stop_event.is_set():
                self.fault = repr(exc)
        except Exception as exc:
            self.fault = repr(exc)

    def session(self, sock):
        sock.settimeout(2)
        with sock.makefile("rb") as channel:
            while not self.stop_event.is_set():
                line = channel.readline()
                if not line:
                    return
                method = line.decode("ascii").split()[0]
                headers = {}
                while (line := channel.readline()) not in (b"\r\n", b""):
                    key, value = line.decode("ascii").split(":", 1)
                    headers[key.lower()] = value.strip()
                extra = {}
                body = ""
                if method == "OPTIONS":
                    extra["Public"] = "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN"
                elif method == "DESCRIBE":
                    extra.update(
                        {"Content-Type": "application/sdp", "Content-Base": self.url + "/"}
                    )
                    body = "\r\n".join(
                        [
                            "v=0",
                            "o=- 42 1 IN IP4 127.0.0.1",
                            "s=Local fixture",
                            "t=0 0",
                            "a=control:*",
                            "m=video 0 RTP/AVP 26",
                            "c=IN IP4 127.0.0.1",
                            "a=rtpmap:26 JPEG/90000",
                            f"a=framerate:{FPS}",
                            "a=control:track0",
                            "",
                        ]
                    )
                elif method == "SETUP":
                    assert "RTP/AVP/TCP" in headers["transport"]
                    extra["Transport"] = "RTP/AVP/TCP;unicast;interleaved=0-1"
                elif method not in ("PLAY", "TEARDOWN"):
                    raise ValueError(f"Unsupported fixture method {method}")
                if method in ("SETUP", "PLAY", "TEARDOWN"):
                    extra["Session"] = "12345678"
                extra.update({"CSeq": headers["cseq"], "Content-Length": str(len(body))})
                answer = "RTSP/1.0 200 OK\r\n" + "".join(f"{k}: {v}\r\n" for k, v in extra.items())
                sock.sendall((answer + "\r\n" + body).encode("ascii"))
                if method == "TEARDOWN":
                    return
                if method == "PLAY":
                    self.play_sessions += 1
                    seq = 0
                    started = time.monotonic()
                    while not self.stop_event.is_set():
                        rtp = struct.pack(
                            "!BBHII",
                            128,
                            128 + 26,
                            seq % 65536,
                            seq * (90000 // FPS) % (2**32),
                            1234,
                        )
                        payload = rtp + jpeg_payload(self.color, seq % 256)
                        sock.sendall(struct.pack("!BBH", 36, 0, len(payload)) + payload)
                        self.sent += 1
                        seq += 1
                        self.stop_event.wait(max(0, started + seq / FPS - time.monotonic()))
                    return

    def close(self):
        self.stop_event.set()
        self.thread.join(3)
        self.listener.close()
        assert not self.thread.is_alive()
        assert self.fault is None, self.fault

"""Opt-in authenticated station reports and bounded, offline notification delivery."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import smtplib
import ssl
import threading
import time
import uuid
from email.message import EmailMessage
from typing import Any, Literal
from urllib.parse import urlsplit

import psutil
from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from .field_service import FieldStation

Record = dict[str, Any]


class Route(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    kind: Literal["webhook", "mqtt", "email", "lorawan", "central"]
    target: str = Field(min_length=1, max_length=2048)
    severity: Literal["info", "warning", "critical"] = "info"
    cooldown: float = Field(30, ge=0, le=86400)
    credential: str = Field("", pattern=r"^(?:|REEFVISION_EDGE_SECRET_[A-Z0-9_]{1,80})$")
    user: str = Field("", max_length=200)
    destination: str = Field("", max_length=512)
    enabled: bool = True

    @model_validator(mode="after")
    def transport(self) -> Route:
        parsed = urlsplit(self.target)
        protocol = {
            "webhook": "https",
            "central": "https",
            "lorawan": "https",
            "mqtt": "mqtts",
            "email": "smtps",
        }[self.kind]
        if (
            parsed.scheme != protocol
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.fragment
            or parsed.query
        ):
            raise ValueError(
                "Use an encrypted endpoint without embedded credentials or query parameters."
            )
        if self.kind == "email" and not (
            self.user and self.destination and "@" in self.destination
        ):
            raise ValueError("Choose a sender and recipient.")
        if self.kind == "mqtt" and (
            not self.destination or any(ch in self.destination for ch in "+#")
        ):
            raise ValueError("Choose a concrete MQTT topic.")
        if self.kind == "central" and not self.credential:
            raise ValueError(
                "Configure an environment variable containing the station enrollment token."
            )
        return self


class Peer(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")
    name: str = Field(min_length=1, max_length=120)


class Network:
    def __init__(self, field: FieldStation) -> None:
        self.field = field
        self.j = field.j
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_report = 0.0
        with self.j.connection() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS station_routes(id TEXT PRIMARY KEY, config TEXT);
            CREATE TABLE IF NOT EXISTS station_peers(id TEXT PRIMARY KEY, name TEXT, secret_hash
            TEXT, status TEXT, received REAL);
            CREATE TABLE IF NOT EXISTS station_outbox(id INTEGER PRIMARY KEY, route TEXT, tag
            TEXT, body TEXT, created REAL, attempts INTEGER DEFAULT 0, due REAL, state TEXT,
            last_error TEXT);
            CREATE INDEX IF NOT EXISTS station_outbox_due ON station_outbox(state, due);
            """)
            c.execute("INSERT OR IGNORE INTO metadata VALUES('station_id',?)", (uuid.uuid4().hex,))
            self.identity = c.execute(
                "SELECT value FROM metadata WHERE key='station_id'"
            ).fetchone()[0]

    def open(self) -> None:
        self.thread = threading.Thread(target=self.work, daemon=True, name="station-notifications")
        self.thread.start()

    def close(self) -> None:
        self.closed.set()
        self.wake.set()
        if self.thread:
            self.thread.join(8)

    def routes(self) -> list[Record]:
        with self.j.connection() as c:
            return [
                json.loads(r["config"]) | {"id": r["id"]}
                for r in c.execute("SELECT * FROM station_routes ORDER BY rowid")
            ]

    def status(self) -> Record:
        active = []
        for rid, rt in list(self.field.active.items()):
            try:
                health = self.field.acq.status(rid)
            except KeyError:
                continue
            active.append(
                dict(
                    id=rid,
                    name=rt["run"]["config"]["name"],
                    cameras=[
                        dict(
                            id=k,
                            name=rt["cams"][k]["name"],
                            model_id=v["model_id"],
                            state=v["state"],
                            recording=v["recording"],
                            counts=v["counts"],
                        )
                        for k, v in health.items()
                    ],
                )
            )
        return dict(
            id=self.identity,
            timestamp=time.time(),
            projects=active,
            resource=dict(
                ram_available_mb=round(psutil.virtual_memory().available / 1048576),
                cpu_percent=psutil.cpu_percent(),
            ),
            events=[
                {k: v[k] for k in ("id", "ts", "kind", "severity")}
                for v in self.field.evidence.list()[:5]
            ],
        )

    def enqueue(self, r: Record, tag: str, body: Record) -> None:
        now = time.time()
        with self.j.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute(
                "SELECT 1 FROM station_outbox WHERE route=? AND tag=? AND created>? LIMIT 1",
                (r["id"], tag, now - r["cooldown"]),
            ).fetchone():
                return
            if r["kind"] == "central":
                c.execute(
                    "DELETE FROM station_outbox WHERE route=? AND state IN ('pending','retry')",
                    (r["id"],),
                )
            c.execute(
                """
                INSERT INTO station_outbox(route, tag, body, created, due, state) VALUES(?, ?, ?,
                ?, ?, 'pending' )
                """,
                (r["id"], tag, json.dumps(body), now, now),
            )
            c.execute(
                """
                DELETE FROM station_outbox WHERE id IN (SELECT id FROM station_outbox ORDER BY
                id DESC LIMIT -1 OFFSET 1000)
                """
            )
        self.wake.set()

    def event(self, eid: str, event: Record) -> None:
        ranks = {"info": 0, "warning": 1, "critical": 2}
        timestamp = int(event["captured_at"] if "captured_at" in event else time.time())
        for r in self.routes():
            if (
                not r["enabled"]
                or r["kind"] == "central"
                or ranks[r["severity"]] > ranks[event.get("severity", "info")]
            ):
                continue
            self.enqueue(
                r,
                event["name"],
                dict(
                    station=self.identity,
                    event=eid,
                    name=event["name"][:100],
                    severity=event.get("severity", "info"),
                    ts=timestamp,
                ),
            )

    def report(self) -> None:
        for r in self.routes():
            if r["enabled"] and r["kind"] == "central":
                self.enqueue(r, "status", self.status())

    def queue(self) -> list[Record]:
        with self.j.connection() as c:
            return [
                dict(r)
                for r in c.execute(
                    """
                    SELECT id, route, tag, created, attempts, due, state, last_error FROM
                    station_outbox ORDER BY id DESC LIMIT 200
                    """
                )
            ]

    def work(self) -> None:
        while not self.closed.is_set():
            now = time.time()
            try:
                if now - self.last_report >= 15:
                    self.last_report = now
                    self.report()
                with self.j.connection() as c:
                    c.execute(
                        """
                        UPDATE station_outbox SET state= 'expired' WHERE state IN ( 'pending',
                        'retry' ) AND created<?
                        """,
                        (now - 86400,),
                    )
                    job = c.execute(
                        """
                        SELECT o.*, r.config FROM station_outbox o JOIN station_routes r ON
                        r.id=o.route
                        WHERE o.state IN ( 'pending', 'retry' ) AND o.due<=? ORDER BY o.id LIMIT
                        1
                        """,
                        (now,),
                    ).fetchone()
                if job:
                    attempts = job["attempts"] + 1
                    try:
                        cfg = Route.model_validate_json(job["config"])
                        if cfg.enabled:
                            self.deliver(cfg, json.loads(job["body"]))
                        state = "delivered" if cfg.enabled else "disabled"
                        error = None
                    except Exception as exc:
                        state = "failed" if attempts >= 6 else "retry"
                        error = type(exc).__name__
                    with self.j.connection() as c:
                        c.execute(
                            """
                            UPDATE station_outbox SET attempts=?, due=?, state=?, last_error=?
                            WHERE id=?
                            """,
                            (
                                attempts,
                                time.time() + min(300, 2**attempts),
                                state,
                                error,
                                job["id"],
                            ),
                        )
                    continue
            except Exception:
                import logging

                logging.getLogger(__name__).exception("Station delivery worker")
            self.wake.wait(1)
            self.wake.clear()

    @staticmethod
    def deliver(r: Route, body: Record) -> None:
        url = urlsplit(r.target)
        if not url.hostname:
            raise ValueError("Endpoint hostname is missing.")
        token = os.environ.get(r.credential) if r.credential else None
        if r.credential and not token:
            raise ValueError("Missing configured credential")
        tls = ssl.create_default_context(cafile=os.environ.get("REEFVISION_EDGE_TRUST_CA") or None)
        if r.kind in ("webhook", "central", "lorawan"):
            if r.kind == "lorawan":
                # Compact gateway packet, with no imagery or spatial data.
                raw = (
                    b"\x01"
                    + hashlib.sha256(body["station"].encode()).digest()[:4]
                    + hashlib.sha256(body["event"].encode()).digest()[:4]
                    + bytes([{"info": 0, "warning": 1, "critical": 2}[body["severity"]]])
                    + int(body["ts"]).to_bytes(4, "big")
                )
            else:
                raw = json.dumps(body, separators=(",", ":")).encode()
            headers = {
                "Content-Type": "application/octet-stream"
                if r.kind == "lorawan"
                else "application/json"
            }
            if token:
                headers["Authorization"] = "Bearer " + token
            conn = http.client.HTTPSConnection(
                url.hostname, url.port or 443, timeout=4, context=tls
            )
            try:
                conn.request("POST", url.path or "/", raw, headers)
                result = conn.getresponse()
                if not 200 <= result.status < 300:
                    raise ConnectionError("Delivery not accepted")
            finally:
                conn.close()
        elif r.kind == "email":
            msg = EmailMessage()
            msg["From"] = r.user
            msg["To"] = r.destination
            msg["Subject"] = "ReefVision Edge · " + body["severity"]
            msg.set_content(json.dumps(body, indent=2))
            with smtplib.SMTP_SSL(url.hostname, url.port or 465, timeout=4, context=tls) as smtp:
                if token:
                    smtp.login(r.user, token)
                smtp.send_message(msg)
        elif r.kind == "mqtt":
            import paho.mqtt.client as mqtt
            from paho.mqtt.enums import CallbackAPIVersion

            client = mqtt.Client(CallbackAPIVersion.VERSION2)
            client.connect_timeout = 4
            client.tls_set_context(tls)
            if r.user:
                client.username_pw_set(r.user, token)
            client.connect(url.hostname, url.port or 8883, keepalive=10)
            client.loop_start()
            try:
                info = client.publish(r.destination, json.dumps(body), qos=1)
                info.wait_for_publish(timeout=4)
                if not info.is_published():
                    raise TimeoutError("MQTT publish unacknowledged")
            finally:
                client.disconnect()
                client.loop_stop()


def mount(app: FastAPI) -> None:
    n = Network(app.state.field)
    app.state.field.network = n
    router = APIRouter(prefix="/api/station")

    @router.get("/status")
    def status() -> Record:
        return n.status()

    @router.get("/routes")
    def routes() -> list[Record]:
        return n.routes()

    @router.post("/routes")
    def route(p: Route) -> Record:
        identifier = uuid.uuid4().hex
        with n.j.connection() as c:
            c.execute("INSERT INTO station_routes VALUES(?,?)", (identifier, p.model_dump_json()))
        n.wake.set()
        return {"id": identifier}

    @router.delete("/routes/{identifier}")
    def remove(identifier: str) -> Record:
        with n.j.connection() as c:
            c.execute("DELETE FROM station_routes WHERE id=?", (identifier,))
            c.execute(
                """
                UPDATE station_outbox SET state= 'disabled' WHERE route=? AND state IN (
                'pending', 'retry' )
                """,
                (identifier,),
            )
        return {"removed": True}

    @router.get("/queue")
    def queue() -> list[Record]:
        return n.queue()

    @router.get("/peers")
    def peers() -> list[Record]:
        with n.j.connection() as c:
            rows = c.execute("SELECT id,name,status,received FROM station_peers").fetchall()
        return [
            dict(r)
            | {
                "status": json.loads(r["status"]) if r["status"] else None,
                "online": time.time() - (r["received"] or 0) < 50,
            }
            for r in rows
        ]

    @router.post("/peers")
    def enroll(p: Peer) -> Record:
        token = secrets.token_urlsafe(32)
        with n.j.connection() as c:
            if c.execute("SELECT 1 FROM station_peers WHERE id=?", (p.id,)).fetchone():
                raise HTTPException(409, "Station already enrolled.")
            c.execute(
                "INSERT INTO station_peers VALUES(?,?,?,NULL,NULL)",
                (p.id, p.name, hashlib.sha256(token.encode()).hexdigest()),
            )
        return {"id": p.id, "token": token}

    @router.delete("/peers/{peer}")
    def revoke(peer: str) -> Record:
        with n.j.connection() as c:
            c.execute("DELETE FROM station_peers WHERE id=?", (peer,))
        return {"revoked": True}

    @router.post("/reports/{peer}")
    async def receive(peer: str, request: Request) -> Record:
        auth = request.headers.get("authorization", "")
        with n.j.connection() as c:
            row = c.execute("SELECT secret_hash FROM station_peers WHERE id=?", (peer,)).fetchone()
        if (
            not row
            or not auth.startswith("Bearer ")
            or not secrets.compare_digest(row[0], hashlib.sha256(auth[7:].encode()).hexdigest())
        ):
            raise HTTPException(401, "Invalid station credential.")
        buf = bytearray()
        async for part in request.stream():
            if len(buf) + len(part) > 65536:
                raise HTTPException(413)
            buf.extend(part)
        try:
            data = json.loads(buf)
        except (UnicodeDecodeError, ValueError):
            raise HTTPException(422) from None
        if not isinstance(data, dict) or data.get("id") != peer:
            raise HTTPException(422, "Station identity mismatch.")
        with n.j.connection() as c:
            c.execute(
                "UPDATE station_peers SET received=?,status=? WHERE id=?",
                (time.time(), json.dumps(data), peer),
            )
        return {"received": True}

    app.include_router(router)

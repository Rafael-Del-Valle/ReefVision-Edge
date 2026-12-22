"""Durable service liveness boundaries, independent of scientific frame timestamps."""

import json
import time
from contextlib import closing
from typing import Any

from reefvision_edge.db import Database


class ServiceHistory:
    def __init__(self, database: Database):
        self.database = database
        self.epoch: int | None = None
        self.last_write = 0.0
        self.last_active: tuple[str, ...] = ()
        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS field_service_epochs (
                     id INTEGER PRIMARY KEY, first_seen REAL NOT NULL, last_confirmed REAL NOT NULL,
                     active_runs TEXT NOT NULL, clean_exit REAL, restart_seen REAL)"""
            )

    def heartbeat(self, now: float, active: tuple[str, ...]) -> None:
        if (
            self.epoch is not None
            and active == self.last_active
            and 0 <= now - self.last_write < 10
        ):
            return
        encoded = json.dumps(active)
        with closing(self.database.connect()) as connection, connection:
            if self.epoch is None:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "UPDATE field_service_epochs SET restart_seen=? "
                    "WHERE clean_exit IS NULL AND restart_seen IS NULL",
                    (now,),
                )
                result = connection.execute(
                    "INSERT INTO field_service_epochs(first_seen,last_confirmed,active_runs) "
                    "VALUES(?,?,?)",
                    (now, now, encoded),
                )
                epoch = result.lastrowid
            else:
                connection.execute(
                    "UPDATE field_service_epochs SET last_confirmed=?,active_runs=? WHERE id=?",
                    (now, encoded, self.epoch),
                )
                epoch = self.epoch
        self.epoch, self.last_write, self.last_active = epoch, now, active

    def close(self) -> None:
        if self.epoch is not None:
            with closing(self.database.connect()) as connection, connection:
                connection.execute(
                    "UPDATE field_service_epochs SET clean_exit=? WHERE id=?",
                    (time.time(), self.epoch),
                )
            self.epoch = None

    def outages(self, limit: int) -> list[dict[str, Any]]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """SELECT last_confirmed,restart_seen,active_runs FROM field_service_epochs
                   WHERE restart_seen IS NOT NULL AND clean_exit IS NULL
                   ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            dict(
                last_confirmed_utc=last,
                restart_seen_utc=seen,
                unobserved_seconds=seen - last if seen >= last else None,
                runs_at_last_confirmation=json.loads(active),
                cause="unknown",
                clock_order_consistent=seen >= last,
            )
            for last, seen, active in rows
        ]

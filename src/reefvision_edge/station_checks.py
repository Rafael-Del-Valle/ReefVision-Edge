"""Operator-requested sample acquisition and local station resource diagnostics."""

from __future__ import annotations

import contextlib
import math
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import cv2
import psutil
from fastapi import APIRouter, HTTPException

from .field_archive import camera_report
from .field_journal import Project, Recording
from .field_service import FieldStation

Record = dict[str, Any]
wait_sample = threading.Event().wait


def projection(
    rate: float | None, free: int | None, reserve: int, age_days: float, review_days: int
) -> Record:
    return dict(
        hours_left=max(0, free - reserve) / rate
        if free is not None and rate and rate > 0
        else None,
        review_due=bool(review_days and age_days >= review_days),
    )


def sample(station: FieldStation, project: Project) -> Record:
    if station.active:
        raise ValueError("End active sessions before testing a camera.")
    if len(project.cameras) != 1 or not project.cameras[0].model_id:
        raise ValueError("Select one source and a registered model for the sample.")
    camera = project.cameras[0].model_copy(update={"recording": {}})
    config = Project.model_validate(
        dict(
            name="Camera check · " + camera.name,
            cameras=[camera],
            video_dir=project.video_dir,
            excel_dir=project.excel_dir,
            free_space_mb=project.free_space_mb,
            recording=Recording.model_validate(
                dict(
                    raw=True,
                    annotated=False,
                    excel=True,
                    predictions=True,
                    codec="MJPG",
                    fps=6,
                    segment_seconds=10,
                )
            ),
        )
    )
    pid = station.j.save(config)["id"]
    try:
        run = station.start(pid)
        try:
            wait_sample(10)
        finally:
            station.stop(run["id"])
        return camera_report(station.j, run["id"])
    finally:
        station.j.archive(pid, True)


def gpu_samples() -> list[Record]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            capture_output=True,
            text=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    values = []
    for line in result.stdout.splitlines():
        numbers = [int(x.strip()) if x.strip().isdigit() else None for x in line.split(",")]
        if len(numbers) == 3:
            values.append(
                dict(utilization=numbers[0], memory_mib=numbers[1], temperature_c=numbers[2])
            )
    return values


def resources(station: FieldStation, rid: str) -> Record:
    cfg = station.j.get_run(rid)["config"]
    try:
        free = shutil.disk_usage(cfg["video_dir"]).free
    except OSError:
        free = None
    reserve = cfg["free_space_mb"] * 1048576
    temps = []
    sensors = getattr(psutil, "sensors_temperatures", None)
    if sensors:
        with contextlib.suppress(OSError, RuntimeError):
            temps = [
                t.current
                for group in sensors().values()
                for t in group
                if t.current is not None and math.isfinite(t.current)
            ]
    return dict(
        cpu_pct=psutil.cpu_percent(interval=0.1),
        rss_mib=psutil.Process().memory_info().rss / 1048576,
        free_bytes=free,
        reserve_bytes=reserve,
        low_space=free is None or free <= reserve * 2,
        gpu=gpu_samples(),
        hottest_sensor_c=max(temps, default=None),
    )


def mount(router: APIRouter, station: FieldStation) -> None:
    checking = threading.Lock()

    @router.post("/check-camera")
    def check(project: Project) -> Record:
        if not checking.acquire(blocking=False):
            raise HTTPException(409, "Another camera check is in progress.")
        try:
            return sample(station, project)
        except (KeyError, OSError, ValueError, RuntimeError, cv2.error) as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            checking.release()

    @router.get("/runs/{rid}/resources")
    def snapshot(rid: str) -> Record:
        try:
            return resources(station, rid)
        except KeyError as exc:
            raise HTTPException(404, "Session unavailable.") from exc

    @router.get("/runs/{rid}/project-storage")
    def storage(rid: str) -> Record:
        try:
            run = station.j.get_run(rid)
        except KeyError as exc:
            raise HTTPException(404, "Session unavailable.") from exc
        with station.j.connection() as db:
            files = db.execute(
                """SELECT i.path FROM field_segment_index i
                        JOIN field_runs r ON i.run=r.id WHERE r.project_id=?""",
                (run["project_id"],),
            )
            total = missing = count = 0
            for (path,) in files:
                try:
                    total += Path(path).stat().st_size
                    count += 1
                except OSError:
                    missing += 1
        return dict(finalized_project_video_bytes=total, available=count, unavailable=missing)

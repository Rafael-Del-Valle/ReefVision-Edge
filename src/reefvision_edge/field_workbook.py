"""Write a field workbook without staging its numeric history as uncompressed XML."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from copy import copy
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import IO, NamedTuple
from zipfile import ZIP64_LIMIT, ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.compat import safe_string
from openpyxl.utils.cell import get_column_letter
from openpyxl.utils.datetime import to_excel


class FieldSheet(NamedTuple):
    name: str
    classes: list[str]
    row_count: int
    records: Iterable[tuple[float, str | None]]


def save_workbook(
    path: str,
    run_id: str,
    sheets: list[FieldSheet],
    single_time: bool,
    *,
    description: str | None = None,
) -> None:
    # Let openpyxl write every package relationship, sheet property, style and literal header.
    # Only the journal's narrow date/numeric row format is streamed into each worksheet.
    workbook = Workbook(write_only=True)
    workbook.properties.identifier = run_id
    workbook.properties.description = description
    stamp = datetime(2000, 1, 1)
    styles: list[int] = []
    template = BytesIO()
    for sheet in sheets:
        ws = workbook.create_sheet(sheet.name)
        header = []
        for label in [*(["Timestamp"] if single_time else ["Date", "Time"]), *sheet.classes]:
            cell = WriteOnlyCell(ws, value=label)
            cell.data_type = "s"
            header.append(cell)
        ws.append(header)
        if sheet.row_count and not styles:
            if single_time:
                cell = WriteOnlyCell(ws, value=stamp)
                cell.number_format = "yyyy-mm-dd hh:mm:ss.000"
                styles.append(cell.style_id)
            else:
                for value in (stamp.date(), stamp.time()):
                    cell = WriteOnlyCell(ws, value=value)  # type: ignore[arg-type]
                    styles.append(cell.style_id)
    workbook.save(template)
    with ZipFile(template) as source, ZipFile(path, "w", ZIP_DEFLATED) as output:
        by_member = {f"xl/worksheets/sheet{i}.xml": s for i, s in enumerate(sheets, 1)}
        for name in source.namelist():
            data = source.read(name)
            sheet_data = by_member.get(name)
            if sheet_data is None:
                output.writestr(name, data)
                continue
            prefix, close, suffix = data.partition(b"</sheetData>")
            if not close:
                raise ValueError("The field workbook template has no worksheet row container.")
            member_info = copy(source.getinfo(name))
            size_bound = len(data) + sheet_data.row_count * (200 + 80 * len(sheet_data.classes))
            if size_bound < ZIP64_LIMIT // 2:
                with output.open(member_info, "w") as member:
                    member.write(prefix)
                    _write_observations(member, sheet_data, single_time, styles)
                    member.write(close + suffix)
                continue
            # Very wide and sparse sheets can have a multi-GB size bound but fit ordinary ZIP.
            # Measure the actual member before choosing its local header, as ZipFile.write does.
            # A large member can spill to the selected workbook volume; ordinary runs stream once.
            with SpooledTemporaryFile(max_size=1 << 20, dir=str(Path(path).parent)) as spool:
                spool.write(prefix)
                _write_observations(spool, sheet_data, single_time, styles)
                spool.write(close + suffix)
                member_info.file_size = spool.tell()
                spool.seek(0)
                with output.open(member_info, "w") as member:
                    shutil.copyfileobj(spool, member)


def _write_observations(
    member: IO[bytes], sheet: FieldSheet, single_time: bool, styles: list[int]
) -> None:
    columns = [get_column_letter(i + len(styles) + 1) for i in range(len(sheet.classes))]
    buffer = bytearray()
    for row, (ts, counts) in enumerate(sheet.records, 2):
        instant = datetime.fromtimestamp(ts, UTC)
        times = (instant.replace(tzinfo=None),) if single_time else (instant.date(), instant.time())
        fields = [f'<row r="{row}">']
        for column, value, style in zip(("A", "B"), times, styles, strict=False):
            serial = safe_string(to_excel(value))  # type: ignore[no-untyped-call]
            fields.append(f'<c r="{column}{row}" s="{style}" t="n"><v>{serial}</v></c>')
        if counts is not None:
            for column, count in zip(columns, json.loads(counts), strict=True):
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid observation count in the field journal.")
                fields.append(f'<c r="{column}{row}" t="n"><v>{safe_string(count)}</v></c>')
        fields.append("</row>")
        buffer.extend("".join(fields).encode("ascii"))
        if len(buffer) >= 65536:
            member.write(buffer)
            buffer.clear()
    member.write(buffer)

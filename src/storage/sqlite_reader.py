"""
storage/sqlite_reader.py

Reads telemetry data from xhwhealthagent SQLite storage.
"""

from __future__ import annotations

import json
import sqlite3

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from collector.models import TelemetryRecord


class SQLiteReader:

    def __init__(
        self,
        database_path: str = "data/telemetry.db",
    ):

        self.database_path = Path(
            database_path
        )


    # ------------------------------------------------

    def load_all(
        self,
    ) -> List[TelemetryRecord]:

        query = """
        SELECT *
        FROM telemetry
        ORDER BY timestamp ASC
        """

        return self._execute(query)


    # ------------------------------------------------

    def load_history(
        self,
        hours: int = 24,
        hostname: Optional[str] = None,
    ):

        start = (
            datetime.now(timezone.utc)
            -
            timedelta(hours=hours)
        )

        if hostname:

            query = """
            SELECT *
            FROM telemetry
            WHERE timestamp >= ?
            AND hostname = ?
            ORDER BY timestamp ASC
            """

            params = (
                start.isoformat(),
                hostname,
            )

        else:

            query = """
            SELECT *
            FROM telemetry
            WHERE timestamp >= ?
            ORDER BY timestamp ASC
            """

            params = (
                start.isoformat(),
            )


        return self._execute(
            query,
            params,
        )


    # ------------------------------------------------

    def latest(
        self,
        limit=100,
    ):

        query = """
        SELECT *
        FROM telemetry
        ORDER BY timestamp DESC
        LIMIT ?
        """

        return self._execute(
            query,
            (limit,),
        )


    # ------------------------------------------------

    def _execute(
        self,
        query,
        params=(),
    ):

        records = []


        with sqlite3.connect(
            self.database_path
        ) as conn:

            conn.row_factory = sqlite3.Row

            cursor = conn.cursor()

            cursor.execute(
                query,
                params,
            )

            rows = cursor.fetchall()


            for row in rows:

                records.append(
                    self._convert(row)
                )


        return records


    # ------------------------------------------------

    def _convert(
        self,
        row,
    ):

        return TelemetryRecord(

            timestamp=datetime.fromisoformat(
                row["timestamp"]
            ),

            hostname=row["hostname"],

            operating_system=row[
                "operating_system"
            ],

            cpu=json.loads(
                row["cpu"]
            ),

            memory=json.loads(
                row["memory"]
            ),

            disk=json.loads(
                row["disk"]
            ),

            network=json.loads(
                row["network"]
            ),

            hardware=json.loads(
                row["hardware"]
            ),

            collector_version=row[
                "collector_version"
            ],
        )

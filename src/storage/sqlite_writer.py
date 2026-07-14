import sqlite3
import json
from pathlib import Path

from collector.models import TelemetryRecord

from .schema import TELEMETRY_TABLE, INDEXES


class SQLiteWriter:


    def __init__(self, database_path="data/telemetry.db"):

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        self.connection = sqlite3.connect(
            self.database_path
        )


        self.initialize()



    def initialize(self):

        cursor = self.connection.cursor()


        cursor.execute(
            TELEMETRY_TABLE
        )


        for index in INDEXES:

            cursor.execute(index)


        self.connection.commit()



    def write(
        self,
        telemetry: TelemetryRecord
    ):


        cursor = self.connection.cursor()


        cursor.execute(

            """
            INSERT INTO telemetry
            (
                timestamp,
                hostname,
                operating_system,

                cpu_json,
                memory_json,
                disk_json,
                network_json,
                hardware_json,

                collector_version
            )

            VALUES (?,?,?,?,?,?,?,?,?)

            """,

            (

                telemetry.timestamp.isoformat(),

                telemetry.hostname,

                telemetry.operating_system,


                json.dumps(
                    telemetry.cpu
                ),

                json.dumps(
                    telemetry.memory
                ),

                json.dumps(
                    telemetry.disk
                ),

                json.dumps(
                    telemetry.network
                ),

                json.dumps(
                    telemetry.hardware
                ),


                telemetry.collector_version

            )

        )


        self.connection.commit()



    def close(self):

        if self.connection:

            self.connection.close()

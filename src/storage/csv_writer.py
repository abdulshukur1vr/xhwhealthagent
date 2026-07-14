import csv
from pathlib import Path

from collector.models import TelemetryRecord



class CSVWriter:


    HEADER = [

        "timestamp",

        "hostname",

        "operating_system",

        "cpu_usage_percent",

        "memory_percent",

        "disk_read_bytes",

        "disk_write_bytes",

        "network_bytes_sent",

        "network_bytes_received",

        "network_errors_in",

        "network_errors_out"

    ]



    def __init__(
        self,
        filename="data/telemetry.csv"
    ):

        self.filename = Path(filename)


        self.filename.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        self.initialize()



    def initialize(self):

        if not self.filename.exists():

            with open(
                self.filename,
                "w",
                newline=""
            ) as f:


                writer = csv.writer(f)

                writer.writerow(
                    self.HEADER
                )



    def write(
        self,
        telemetry: TelemetryRecord
    ):


        with open(
            self.filename,
            "a",
            newline=""
        ) as f:


            writer = csv.writer(f)


            writer.writerow(

                [

                    telemetry.timestamp.isoformat(),

                    telemetry.hostname,

                    telemetry.operating_system,


                    telemetry.cpu.get(
                        "usage_percent",
                        0
                    ),


                    telemetry.memory.get(
                        "percent",
                        0
                    ),


                    telemetry.disk.get(
                        "read_bytes",
                        0
                    ),


                    telemetry.disk.get(
                        "write_bytes",
                        0
                    ),


                    telemetry.network.get(
                        "bytes_sent",
                        0
                    ),


                    telemetry.network.get(
                        "bytes_received",
                        0
                    ),


                    telemetry.network.get(
                        "errors_in",
                        0
                    ),


                    telemetry.network.get(
                        "errors_out",
                        0
                    )

                ]

            )

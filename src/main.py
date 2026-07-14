#!/usr/bin/env python3

import time
import platform
from datetime import datetime

from collector.platform.factory import get_collector

from storage.sqlite_writer import SQLiteWriter
from storage.csv_writer import CSVWriter

def main():

    print("--------------------------------")
    print("Hardware Health Agent")
    print("--------------------------------")

    print(
        "Operating System:",
        platform.platform()
    )

    print(
        "Started:",
        datetime.now()
    )

    print("--------------------------------")


    # Initialize collector
    collector = get_collector()

    sqlite = SQLiteWriter()

    csv = CSVWriter()

    try:

        while True:

            # Collect telemetry
            telemetry = collector.collect()


            sqlite.write(
                telemetry
            )


            csv.write(
                telemetry
            )


            time.sleep(60)


    except KeyboardInterrupt:

        print("\n")
        print("--------------------------------")
        print("Shutdown requested")
        print("Stopping Hardware Health Agent")
        print("--------------------------------")


    finally:

        print(
            "Agent stopped:",
            datetime.now()
        )



if __name__ == "__main__":
    main()


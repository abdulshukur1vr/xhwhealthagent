import psutil


class DiskCollector:


    def collect(self):

        io = psutil.disk_io_counters()


        if io is None:
            return {
                "read_bytes": 0,
                "write_bytes": 0,
                "read_count": 0,
                "write_count": 0,
                "read_errors": 0,
                "write_errors": 0,
            }


        return {

            "read_bytes":
                getattr(
                    io,
                    "read_bytes",
                    0
                ),

            "write_bytes":
                getattr(
                    io,
                    "write_bytes",
                    0
                ),

            "read_count":
                getattr(
                    io,
                    "read_count",
                    0
                ),

            "write_count":
                getattr(
                    io,
                    "write_count",
                    0
                ),

            "read_errors":
                getattr(
                    io,
                    "read_errors",
                    0
                ),

            "write_errors":
                getattr(
                    io,
                    "write_errors",
                    0
                )
        }

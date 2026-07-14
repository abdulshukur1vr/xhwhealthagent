import psutil


class CPUCollector:


    def collect(self):

        freq = psutil.cpu_freq()

        return {

            "usage_percent":
                psutil.cpu_percent(
                    interval=1
                ),

            "cores_physical":
                psutil.cpu_count(
                    logical=False
                ),

            "cores_logical":
                psutil.cpu_count(
                    logical=True
                ),

            "frequency_mhz":
                freq.current
                if freq else None
        }

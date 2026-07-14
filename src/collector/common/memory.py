import psutil


class MemoryCollector:


    def collect(self):

        mem = psutil.virtual_memory()

        swap = psutil.swap_memory()


        return {

            "total":
                mem.total,

            "available":
                mem.available,

            "used":
                mem.used,

            "percent":
                mem.percent,

            "swap_used":
                swap.used,

            "swap_percent":
                swap.percent
        }

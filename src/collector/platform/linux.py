import platform
import socket

from datetime import datetime, timezone

from ..base import CollectorPlugin
from ..models import TelemetryRecord

from ..common.cpu import CPUCollector
from ..common.memory import MemoryCollector
from ..common.disk import DiskCollector
from ..common.network import NetworkCollector


class LinuxCollector(CollectorPlugin):

    name = "linux"


    def __init__(self):

        self.cpu = CPUCollector()
        self.memory = MemoryCollector()
        self.disk = DiskCollector()
        self.network = NetworkCollector()


    def safe_collect(self, collector, name):

        try:

            return collector.collect()

        except Exception as e:

            print(
                f"WARNING: {name} collector failed: {e}"
            )

            return {
                "available": False,
                "error": str(e)
            }


    def collect(self):

        return TelemetryRecord(

            timestamp=datetime.now(timezone.utc),

            hostname=socket.gethostname(),

            operating_system=platform.platform(),


            cpu=self.safe_collect(
                self.cpu,
                "CPU"
            ),


            memory=self.safe_collect(
                self.memory,
                "Memory"
            ),


            disk=self.safe_collect(
                self.disk,
                "Disk"
            ),


            network=self.safe_collect(
                self.network,
                "Network"
            ),


            hardware={

                "architecture":
                    platform.machine(),

                "kernel":
                    platform.release(),

                "distribution":
                    platform.system()

            }

        )

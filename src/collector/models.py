from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any


@dataclass
class TelemetryRecord:

    timestamp: datetime

    hostname: str

    operating_system: str


    cpu: Dict[str, Any] = field(default_factory=dict)

    memory: Dict[str, Any] = field(default_factory=dict)

    disk: Dict[str, Any] = field(default_factory=dict)

    network: Dict[str, Any] = field(default_factory=dict)

    hardware: Dict[str, Any] = field(default_factory=dict)


    collector_version: str = "0.1.0"


    def to_dict(self):

        return {
            "timestamp": self.timestamp.isoformat(),

            "hostname": self.hostname,

            "operating_system": self.operating_system,

            "cpu": self.cpu,

            "memory": self.memory,

            "disk": self.disk,

            "network": self.network,

            "hardware": self.hardware,

            "collector_version":
                self.collector_version
        }

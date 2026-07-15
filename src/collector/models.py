"""
Telemetry data models for xhwhealthagent.

All collectors (macOS, Linux, Windows) produce the same
TelemetryRecord object.

The nested dictionaries intentionally allow platform-specific
metrics while maintaining a stable top-level schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict


SCHEMA_VERSION = "1.0"


@dataclass(slots=True)
class TelemetryRecord:
    """
    Standard telemetry object shared by every component.

    Flow:

    Collector
        ↓
    Event Bus
        ↓
    Storage
        ↓
    Feature Engineering
        ↓
    AI Prediction
        ↓
    Alerts
    """

    # --------------------------------------------------
    # Required fields
    # --------------------------------------------------

    timestamp: datetime
    hostname: str
    operating_system: str

    # --------------------------------------------------
    # Versioning
    # --------------------------------------------------

    schema_version: str = SCHEMA_VERSION
    collector_version: str = "0.1.0"

    # --------------------------------------------------
    # Telemetry
    # --------------------------------------------------

    cpu: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    disk: Dict[str, Any] = field(default_factory=dict)
    network: Dict[str, Any] = field(default_factory=dict)
    hardware: Dict[str, Any] = field(default_factory=dict)

    # --------------------------------------------------
    # AI Results
    # (filled later by predictor.py)
    # --------------------------------------------------

    ai: Dict[str, Any] = field(default_factory=dict)

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    metadata: Dict[str, Any] = field(default_factory=dict)

    # --------------------------------------------------
    # Serialization
    # --------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON/SQLite friendly dictionary."""

        return {
            "timestamp": self.timestamp.isoformat(),
            "hostname": self.hostname,
            "operating_system": self.operating_system,
            "schema_version": self.schema_version,
            "collector_version": self.collector_version,
            "cpu": self.cpu,
            "memory": self.memory,
            "disk": self.disk,
            "network": self.network,
            "hardware": self.hardware,
            "ai": self.ai,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TelemetryRecord":
        """Create a TelemetryRecord from a dictionary."""

        return cls(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            hostname=data["hostname"],
            operating_system=data["operating_system"],
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            collector_version=data.get("collector_version", "0.1.0"),
            cpu=data.get("cpu", {}),
            memory=data.get("memory", {}),
            disk=data.get("disk", {}),
            network=data.get("network", {}),
            hardware=data.get("hardware", {}),
            ai=data.get("ai", {}),
            metadata=data.get("metadata", {}),
        )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def validate(self) -> bool:
        """Validate common telemetry values."""

        cpu = self.cpu.get("usage_percent")

        if cpu is not None and not (0 <= cpu <= 100):
            raise ValueError("CPU usage_percent must be between 0 and 100.")

        memory = self.memory.get("percent")

        if memory is not None and not (0 <= memory <= 100):
            raise ValueError("Memory percent must be between 0 and 100.")

        return True

    # --------------------------------------------------
    # Logging
    # --------------------------------------------------

    def summary(self) -> str:
        """Short human-readable summary."""

        cpu = self.cpu.get("usage_percent", "N/A")
        mem = self.memory.get("percent", "N/A")

        return (
            f"[{self.timestamp.isoformat()}] "
            f"{self.hostname} "
            f"CPU={cpu}% "
            f"MEM={mem}%"
        )

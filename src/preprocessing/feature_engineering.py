"""
processing/feature_engineering.py

Transforms telemetry history into machine-learning features.

Input:
    List[TelemetryRecord]

Output:
    Numerical feature vectors suitable for ML models.
"""

from __future__ import annotations

from collections import deque
from statistics import mean, variance
from typing import Dict, List

import numpy as np

from collector.models import TelemetryRecord


class FeatureEngineer:
    """
    Converts telemetry history into AI features.
    """

    FEATURE_NAMES = [

        # CPU
        "cpu_avg",
        "cpu_max",
        "cpu_min",
        "cpu_variance",
        "cpu_trend",
        "cpu_spikes",

        # Memory
        "memory_avg",
        "memory_variance",
        "memory_trend",

        # Disk
        "disk_error_total",
        "disk_error_trend",

        # Network
        "network_error_total",
        "network_error_trend",

        # Temperature
        "temperature_avg",
        "temperature_trend",
    ]


    def __init__(
        self,
        window_size: int = 60,
    ):
        """
        window_size:
            Number of telemetry samples to keep.

            Example:
                60 samples @ 1 minute = 1 hour history
        """

        self.window_size = window_size

        self.history: deque[TelemetryRecord] = deque(
            maxlen=window_size
        )


    # --------------------------------------------------------

    def add(
        self,
        record: TelemetryRecord,
    ) -> None:
        """
        Add a telemetry record.
        """

        record.validate()

        self.history.append(record)


    # --------------------------------------------------------

    def ready(self) -> bool:
        """
        Enough samples for feature generation?
        """

        return len(self.history) >= self.window_size


    # --------------------------------------------------------

    def validate_history(self):

        if not self.history:
            raise RuntimeError(
                "No telemetry history available"
            )


    # --------------------------------------------------------

    def cpu_history(self):

        return [
            r.cpu.get(
                "usage_percent",
                0.0
            )
            for r in self.history
        ]


    def memory_history(self):

        return [
            r.memory.get(
                "percent",
                0.0
            )
            for r in self.history
        ]


    def disk_error_history(self):

        return [
            r.disk.get("read_errors", 0)
            +
            r.disk.get("write_errors", 0)
            for r in self.history
        ]


    def network_error_history(self):

        errors = []

        for r in self.history:

            rx = r.network.get(
                "rx_errors",
                r.network.get(
                    "errors_in",
                    0
                )
            )

            tx = r.network.get(
                "tx_errors",
                r.network.get(
                    "errors_out",
                    0
                )
            )

            errors.append(
                rx + tx
            )

        return errors


    def temperature_history(self):

        return [
            r.hardware.get(
                "temperature_c",
                0
            )
            for r in self.history
        ]


    # --------------------------------------------------------

    @staticmethod
    def trend(
        values: List[float],
    ) -> float:
        """
        Simple linear trend.

        Positive:
            increasing

        Negative:
            decreasing
        """

        if len(values) < 2:
            return 0.0


        x = np.arange(
            len(values)
        )

        slope = np.polyfit(
            x,
            values,
            1,
        )[0]

        return float(slope)


    # --------------------------------------------------------

    @staticmethod
    def spike_count(
        values,
        threshold,
    ):

        return sum(
            1
            for value in values
            if value > threshold
        )


    # --------------------------------------------------------

    def generate(
        self,
    ) -> Dict[str, float]:
        """
        Produce engineered features.
        """

        self.validate_history()


        cpu = self.cpu_history()

        mem = self.memory_history()

        disk = self.disk_error_history()

        net = self.network_error_history()

        temp = self.temperature_history()


        return {

            # CPU

            "cpu_avg":
                mean(cpu),

            "cpu_max":
                max(cpu),

            "cpu_min":
                min(cpu),

            "cpu_variance":
                variance(cpu)
                if len(cpu) > 1
                else 0,

            "cpu_trend":
                self.trend(cpu),

            "cpu_spikes":
                self.spike_count(
                    cpu,
                    90,
                ),


            # Memory

            "memory_avg":
                mean(mem),

            "memory_variance":
                variance(mem)
                if len(mem) > 1
                else 0,

            "memory_trend":
                self.trend(mem),


            # Disk

            "disk_error_total":
                sum(disk),

            "disk_error_trend":
                self.trend(disk),


            # Network

            "network_error_total":
                sum(net),

            "network_error_trend":
                self.trend(net),


            # Temperature

            "temperature_avg":
                mean(temp),

            "temperature_trend":
                self.trend(temp),
        }


    # --------------------------------------------------------

    def feature_vector(self) -> np.ndarray:
        """
        Convert engineered features into a NumPy vector.
        """

        features = self.generate()


        return np.array(
            [
                features[name]
                for name in self.FEATURE_NAMES
            ],
            dtype=np.float32,
        )


    # --------------------------------------------------------

    def sliding_window(self) -> np.ndarray:
        """
        Return CNN/LSTM input tensor.

        Shape:

            (window_size, 5)

        Features:

            CPU
            Memory
            Disk Errors
            Network Errors
            Temperature
        """

        rows = []


        for record in self.history:

            network_errors = (
                record.network.get(
                    "rx_errors",
                    record.network.get(
                        "errors_in",
                        0
                    )
                )
                +
                record.network.get(
                    "tx_errors",
                    record.network.get(
                        "errors_out",
                        0
                    )
                )
            )


            rows.append([

                record.cpu.get(
                    "usage_percent",
                    0
                ),

                record.memory.get(
                    "percent",
                    0
                ),

                record.disk.get(
                    "read_errors",
                    0
                )
                +
                record.disk.get(
                    "write_errors",
                    0
                ),

                network_errors,

                record.hardware.get(
                    "temperature_c",
                    0
                ),
            ])


        return np.array(
            rows,
            dtype=np.float32,
        )

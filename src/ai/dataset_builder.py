"""
ai/dataset_builder.py

Builds numpy training data from telemetry history.

Output:

X:
    (samples, sequence_length, features)

y:
    (samples,)
"""

from __future__ import annotations


import numpy as np


from preprocessing.feature_engineering import FeatureEngineer



class TelemetryDatasetBuilder:


    def __init__(
        self,
        window_size: int = 10,
    ):

        self.window_size = window_size



    # ---------------------------------------------


    def build(
        self,
        records,
    ):

        X = []

        y = []


        for i in range(
            len(records) - self.window_size + 1
        ):


            window = records[
                i:
                i + self.window_size
            ]


            engineer = FeatureEngineer(
                window_size=self.window_size
            )


            for record in window:

                engineer.add(record)



            X.append(
                engineer.sliding_window()
            )


            y.append(
                self.create_label(
                    window
                )
            )


        return (

            np.array(
                X,
                dtype=np.float32,
            ),

            np.array(
                y,
                dtype=np.float32,
            )

        )



    # ---------------------------------------------


    def create_label(
        self,
        window,
    ):


        for record in window:


            if record.disk.get(
                "read_errors",
                0
            ) > 0:

                return 1.0



            if record.disk.get(
                "write_errors",
                0
            ) > 0:

                return 1.0



            if record.memory.get(
                "percent",
                0
            ) > 95:

                return 1.0



            if record.hardware.get(
                "temperature_c",
                0
            ) > 80:

                return 1.0



        return 0.0

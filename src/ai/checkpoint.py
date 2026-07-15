"""
ai/checkpoint.py

Model checkpoint management for xhwhealthagent.

Responsibilities:

- Save model checkpoints
- Load checkpoints
- Store training metadata
- Track model versions
- Keep AI artifacts organized
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch


class CheckpointManager:
    """
    Handles AI model persistence.

    Example:

        checkpoint = CheckpointManager(
            "models/cnn_lstm_v1"
        )

        checkpoint.save(
            model,
            metadata
        )
    """

    def __init__(
        self,
        directory: str,
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model_file = (
            self.directory /
            "model.pt"
        )

        self.metadata_file = (
            self.directory /
            "metadata.json"
        )


    # --------------------------------------------------

    def save(
        self,
        model,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Save model and metadata.
        """

        torch.save(
            model.state_dict(),
            self.model_file,
        )


        checkpoint_metadata = {

            "created":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "model":
                model.__class__.__name__,

            "version":
                metadata.get(
                    "version",
                    "1.0",
                )
                if metadata
                else "1.0",

            "training":
                metadata
                if metadata
                else {},
        }


        with open(
            self.metadata_file,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                checkpoint_metadata,
                file,
                indent=4,
            )


    # --------------------------------------------------

    def load(
        self,
        model,
        device="cpu",
    ):
        """
        Load model weights.
        """

        state = torch.load(
            self.model_file,
            map_location=device,
        )

        model.load_state_dict(
            state
        )

        model.eval()

        return model


    # --------------------------------------------------

    def metadata(self) -> Dict[str, Any]:
        """
        Read checkpoint metadata.
        """

        if not self.metadata_file.exists():

            return {}


        with open(
            self.metadata_file,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)


    # --------------------------------------------------

    def exists(self) -> bool:
        """
        Check if checkpoint exists.
        """

        return (
            self.model_file.exists()
            and
            self.metadata_file.exists()
        )


    # --------------------------------------------------

    def remove(self):
        """
        Delete checkpoint.
        """

        if self.model_file.exists():

            self.model_file.unlink()


        if self.metadata_file.exists():

            self.metadata_file.unlink()

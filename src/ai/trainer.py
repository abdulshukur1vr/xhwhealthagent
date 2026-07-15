"""
Training engine for xhwhealthagent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader


class Trainer:
    """
    Generic trainer for any AIModel based on torch.nn.Module.
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        epochs: int = 100,
        device: Optional[str] = None,
    ):

        self.model = model

        self.learning_rate = learning_rate

        self.epochs = epochs

        if device is None:

            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        else:

            self.device = device

        self.model.to(self.device)

        self.optimizer = Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )

        self.loss_function = nn.BCELoss()

        self.history = {
            "train_loss": [],
            "validation_loss": [],
        }

    # -------------------------------------------------------

    def train_epoch(
        self,
        loader: DataLoader,
    ):

        self.model.train()

        total_loss = 0.0

        for X, y in loader:

            X = X.to(self.device)

            y = y.to(self.device)

            y = y.unsqueeze(1)

            self.optimizer.zero_grad()

            prediction = self.model(X)

            loss = self.loss_function(
                prediction,
                y,
            )

            loss.backward()

            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(loader)

    # -------------------------------------------------------

    def validate(
        self,
        loader: DataLoader,
    ):

        self.model.eval()

        total_loss = 0.0

        with torch.no_grad():

            for X, y in loader:

                X = X.to(self.device)

                y = y.to(self.device)

                y = y.unsqueeze(1)

                prediction = self.model(X)

                loss = self.loss_function(
                    prediction,
                    y,
                )

                total_loss += loss.item()

        return total_loss / len(loader)

    # -------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: Optional[DataLoader] = None,
    ) -> Dict:

        best_loss = float("inf")

        for epoch in range(self.epochs):

            train_loss = self.train_epoch(
                train_loader
            )

            self.history["train_loss"].append(
                train_loss
            )

            if validation_loader:

                validation_loss = self.validate(
                    validation_loader
                )

                self.history[
                    "validation_loss"
                ].append(validation_loss)

                if validation_loss < best_loss:

                    best_loss = validation_loss

                    self.model.is_trained = True

            print(
                f"Epoch {epoch+1}/{self.epochs} "
                f"Train={train_loss:.4f}"
            )

        return self.history

    # -------------------------------------------------------

    def save_checkpoint(
        self,
        path: str,
    ):

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "history": self.history,
            },
            path,
        )

    # -------------------------------------------------------

    def load_checkpoint(
        self,
        path: str,
    ):

        checkpoint = torch.load(
            path,
            map_location=self.device,
        )

        self.model.load_state_dict(
            checkpoint["model"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.history = checkpoint["history"]

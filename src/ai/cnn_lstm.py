"""
ai/cnn_lstm.py

CNN-LSTM model for hardware health prediction.

Input Shape:
    (batch_size, sequence_length, num_features)

Example:
    (32, 60, 5)

Outputs:

Health score

Failure probability

Risk class
"""

from pathlib import Path

import torch
import torch.nn as nn

from .model import AIModel


class CNNLSTM(AIModel, nn.Module):
    """
    CNN-LSTM hybrid model.

    CNN:
        Learns short-term telemetry patterns.

    LSTM:
        Learns long-term temporal behaviour.

    FC:
        Produces prediction.
    """


    def __init__(
        self,
        input_features: int = 5,
        hidden_size: int = 64,
        lstm_layers: int = 2,
        cnn_channels: int = 32,
        dropout: float = 0.3,
        output_size: int = 1,
    ):

        # Initialize both parent classes

        AIModel.__init__(
            self,
            "cnn_lstm",
        )

        nn.Module.__init__(
            self,
        )


        # -------------------------------------------------
        # CNN
        # -------------------------------------------------

        self.conv1 = nn.Conv1d(
            in_channels=input_features,
            out_channels=cnn_channels,
            kernel_size=3,
            padding=1,
        )


        self.relu = nn.ReLU()


        self.pool = nn.MaxPool1d(
            2
        )


        # -------------------------------------------------
        # LSTM
        # -------------------------------------------------

        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout,
        )


        # -------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )


        self.fc = nn.Linear(
            hidden_size,
            output_size,
        )


        self.sigmoid = nn.Sigmoid()



    # ---------------------------------------------------------

    def forward(
        self,
        x,
    ):
        """
        Forward pass.

        Input:

            (batch, sequence, features)

        CNN expects:

            (batch, features, sequence)
        """


        x = x.transpose(
            1,
            2,
        )


        x = self.conv1(
            x
        )


        x = self.relu(
            x
        )


        x = self.pool(
            x
        )


        x = x.transpose(
            1,
            2,
        )


        output, (hidden, _) = self.lstm(
            x
        )


        x = hidden[-1]


        x = self.dropout(
            x
        )


        x = self.fc(
            x
        )


        x = self.sigmoid(
            x
        )


        return x


    # ---------------------------------------------------------

    def predict(
        self,
        X,
    ):

        self.eval()


        #
        # Use the same device as the model
        #

        device = next(
            self.parameters()
        ).device


        with torch.no_grad():

            X = torch.tensor(
                X,
                dtype=torch.float32,
                device=device,
            )


            if len(X.shape) == 2:

                X = X.unsqueeze(0)


            prediction = self.forward(
                X
            )


        return prediction.cpu().numpy()


    # ---------------------------------------------------------

    def predict_same_device(
        self,
        X,
    ):

        self.eval()


        with torch.no_grad():

            X = torch.tensor(
                X,
                dtype=torch.float32,
            )


            if len(X.shape) == 2:

                X = X.unsqueeze(0)


            prediction = self.forward(
                X
            )


        return prediction.numpy()



    # ---------------------------------------------------------

    def predict_proba(
        self,
        X,
    ):

        return self.predict(
            X
        )



    # ---------------------------------------------------------

    def fit(
        self,
        X,
        y,
        **kwargs,
    ):
        """
        Training implementation placeholder.

        Real training should be handled
        by trainer.py.
        """

        raise NotImplementedError(
            "Use trainer.py for CNN-LSTM training."
        )


    # ---------------------------------------------------------
    
    def save(self, path):

        torch.save(
            {
                "model_state": self.state_dict(),
                "config": {
                    "input_features": self.conv1.in_channels,
                    "hidden_size": self.lstm.hidden_size,
                    "lstm_layers": self.lstm.num_layers,
                    "cnn_channels": self.conv1.out_channels,
                    "output_size": self.fc.out_features,
                },
            },
            Path(path),
        )

    # ---------------------------------------------------------

    def save_only_model(
        self,
        path,
    ):

        torch.save(
            self.state_dict(),
            Path(path),
        )



    # ---------------------------------------------------------

    @classmethod
    def load_traditional(
        cls,
        path,
    ):

        model = cls()


        model.load_state_dict(
            torch.load(
                Path(path),
                map_location="cpu",
            )
        )


        model.eval()

        model.is_trained = True


        return model


    # --------------------------------------------------------
    
    @classmethod
    def load(
        cls,
        path,
    ):

        checkpoint = torch.load(
            Path(path),
            map_location="cpu",
        )


        #
        # New format:
        #
        # {
        #     "model_state": {},
        #     "config": {}
        #     }
        #

        if "model_state" in checkpoint:


            model = cls(
                input_features=checkpoint["config"]["input_features"],
                hidden_size=checkpoint["config"]["hidden_size"],
                lstm_layers=checkpoint["config"]["lstm_layers"],
                cnn_channels=checkpoint["config"]["cnn_channels"],
                output_size=checkpoint["config"]["output_size"],
            )


            model.load_state_dict(
                checkpoint["model_state"]
            )


        # 
        # Backward compatibility
        #
        # Old format:
        #
        # state_dict only
        #

        else:

            model = cls()

            model.load_state_dict(
                checkpoint
            )


        model.eval()

        model.is_trained = True


        return model

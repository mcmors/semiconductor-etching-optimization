
"""
Neural network architecture for semiconductor
etching surrogate modeling.
"""

import torch
import torch.nn as nn


class EtchingNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            # First hidden layer
            nn.Linear(4, 128),
            nn.SiLU(),

            # Second hidden layer
            nn.Linear(128, 128),
            nn.SiLU(),

            # Third hidden layer
            nn.Linear(128, 64),
            nn.SiLU(),

            # Output layer
            nn.Linear(64, 2)
        )

    def forward(self, x):

        return self.network(x)


if __name__ == "__main__":

    model = EtchingNN()

    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{total_parameters:,}"
    )

    # Test the network with 10 input samples
    x = torch.randn(10, 4)

    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

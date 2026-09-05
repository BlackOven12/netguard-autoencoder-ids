import torch.nn as nn


class NetGuardAutoencoder(nn.Module):
    def __init__(self, input_dim=8):
        super(NetGuardAutoencoder, self).__init__()

        # Encoder: Dimensionality reduction 8 -> 6 -> 3
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 6), nn.ReLU(True), nn.Linear(6, 3), nn.ReLU(True)
        )

        # Decoder: Recovering 3 -> 6 -> 8
        self.decoder = nn.Sequential(
            nn.Linear(3, 6), nn.ReLU(True), nn.Linear(6, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

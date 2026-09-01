"""VAE architectures for tabular data and the retained TCGA task."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import ExperimentConfig, canonical_dataset_name


class TabularVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder_backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_backbone(x)
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


class ResidualFFBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * hidden_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * hidden_mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def _mlp_stack(dims: list[int], dropout: float = 0.2) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index, (input_dim, output_dim) in enumerate(zip(dims[:-1], dims[1:]), start=1):
        layers.extend(
            [
                nn.Linear(input_dim, output_dim),
                nn.GELU(),
                nn.LayerNorm(output_dim),
                nn.Dropout(dropout),
            ]
        )
        if index % 2 == 0:
            layers.append(ResidualFFBlock(output_dim, hidden_mult=2, dropout=dropout))
    return nn.Sequential(*layers)


class TcgaVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 128,
        enc_hidden: tuple[int, ...] = (4096, 1024, 256),
        dec_hidden: tuple[int, ...] = (256, 1024, 4096),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder_backbone = _mlp_stack([input_dim, *enc_hidden], dropout)
        self.fc_mu = nn.Linear(enc_hidden[-1], latent_dim)
        self.fc_logvar = nn.Linear(enc_hidden[-1], latent_dim)
        self.decoder_backbone = _mlp_stack([latent_dim, *dec_hidden], dropout)
        self.decoder_out = nn.Linear(dec_hidden[-1], input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_backbone(x)
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_out(self.decoder_backbone(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reconstruction = F.mse_loss(recon_x, x, reduction="none").view(x.size(0), -1).sum(dim=1).mean()
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    return reconstruction + beta * kl, reconstruction, kl


def build_model(config: ExperimentConfig, input_dim: int):
    key = canonical_dataset_name(config.dataset)
    latent_dim = config.hyperparams.latent_dim
    if key in {"creditcard", "backdoor", "census"}:
        return TabularVAE(input_dim=input_dim, latent_dim=latent_dim)
    if key == "tcga":
        return TcgaVAE(input_dim=input_dim, latent_dim=latent_dim)
    raise ValueError(key)


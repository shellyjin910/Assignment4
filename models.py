# models.py
import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Input:  z ~ N(0,1), shape (B, 100)
    FC:     100 -> 7*7*128, reshape to (B,128,7,7)
    Deconv: 128 -> 64 (k=4,s=2,p=1) + BN + ReLU  -> 14x14
    Deconv: 64  -> 1  (k=4,s=2,p=1) + Tanh       -> 28x28
    """
    def __init__(self, z_dim: int = 100):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim, 7 * 7 * 128),
            nn.ReLU(True),
            nn.Unflatten(1, (128, 7, 7)),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """
    Input:  image (B,1,28,28)
    Conv:   1  -> 64  (k=4,s=2,p=1) + LeakyReLU(0.2) -> 14x14
    Conv:   64 -> 128 (k=4,s=2,p=1) + BN + LeakyReLU -> 7x7
    Flatten + Linear -> 1 (logit; no Sigmoid, used with BCEWithLogitsLoss)
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Linear(128 * 7 * 7, 1)

    def forward(self, x):
        h = self.features(x)
        h = h.view(x.size(0), -1)
        logit = self.classifier(h)  # shape (B,1)
        return logit.squeeze(1)     # shape (B,)


def init_weights(module):
    """
    DCGAN-style initialization: Conv/ConvT/Linear ~ N(0, 0.02); BN weight ~ N(1, 0.02), bias = 0
    """
    classname = module.__class__.__name__
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias.data)
    elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.zeros_(module.bias.data)

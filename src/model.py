"""Архітектура легкої згорткової мережі для класифікації Mel-спектрограм."""
import torch.nn as nn

ARCHITECTURE = "CNN (3 conv-blocks, 16-32-64) + FC-128"


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class KWSNet(nn.Module):
    """Keyword Spotting Net: вхід (B, 1, n_mels, frames) -> логіти класів."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.pool(self.features(x))
        return self.classifier(x)

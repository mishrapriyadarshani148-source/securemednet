"""
model.py
---------
A small, generic CNN for image classification. Works for any number of
classes and adapts to grayscale or RGB input (see config.CHANNELS).

Kept intentionally simple (a few conv blocks) so it trains reasonably
fast on CPU during federated rounds across multiple simulated hospitals.
"""

import torch
import torch.nn as nn

import config


class SimpleCNN(nn.Module):
    def __init__(self, num_classes, in_channels=None, img_size=None):
        super().__init__()
        in_channels = in_channels or config.CHANNELS
        img_size = img_size or config.IMG_SIZE

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # img_size / 2

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # img_size / 4

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # img_size / 8
        )

        reduced = img_size // 8
        flat_dim = 64 * reduced * reduced

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(num_classes):
    model = SimpleCNN(num_classes=num_classes)
    return model.to(config.DEVICE)

"""
hospital.py
------------
Simulates one hospital node in the federated network.

Each Hospital:
- Owns a private local DataLoader (its patients' data, never shared).
- Receives global model weights from the central server each round.
- Trains locally for a few epochs.
- Returns ONLY the updated weights (not any data) to the server.
"""

import copy

import torch
import torch.nn as nn

import config
from fed_utils import get_weights, set_weights


class Hospital:
    def __init__(self, name, dataset, loader):
        self.name = name
        self.dataset = dataset
        self.loader = loader

    @property
    def n_samples(self):
        return len(self.dataset)

    def local_train(self, model_template, global_weights, local_epochs=None, lr=None):
        """Train a local copy of the model on this hospital's private data.

        Returns (updated_state_dict, n_samples).
        """
        local_epochs = local_epochs or config.LOCAL_EPOCHS
        lr = lr or config.LEARNING_RATE

        local_model = copy.deepcopy(model_template).to(config.DEVICE)
        set_weights(local_model, global_weights)
        local_model.train()

        optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for _ in range(local_epochs):
            for images, labels in self.loader:
                images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
                optimizer.zero_grad()
                outputs = local_model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        return get_weights(local_model), self.n_samples

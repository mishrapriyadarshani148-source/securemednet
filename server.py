"""
server.py
----------
The central aggregation server (stands in for the FastAPI aggregation
service described in the project abstract).

Responsibilities each round:
1. Broadcast current global weights to every hospital.
2. Collect locally-trained weight updates (never raw data).
3. Aggregate them with Federated Averaging (fed_utils.federated_average).
4. Evaluate the new global model on a held-out test set.
"""

import torch

import config
from fed_utils import get_weights, set_weights, federated_average


class CentralServer:
    def __init__(self, global_model, hospitals, test_loader):
        self.global_model = global_model
        self.hospitals = hospitals
        self.test_loader = test_loader
        self.history = []  # test accuracy after each round

    def run_round(self, local_epochs=None, lr=None):
        global_weights = get_weights(self.global_model)

        updates, sample_counts = [], []
        for hospital in self.hospitals:
            weights, n_samples = hospital.local_train(
                self.global_model, global_weights,
                local_epochs=local_epochs, lr=lr,
            )
            updates.append(weights)
            sample_counts.append(n_samples)
            print(f"    [{hospital.name}] trained locally on {n_samples} samples")

        new_weights = federated_average(updates, sample_counts)
        set_weights(self.global_model, new_weights)

        acc = self.evaluate()
        self.history.append(acc)
        return acc

    @torch.no_grad()
    def evaluate(self):
        self.global_model.eval()
        correct, total = 0, 0
        for images, labels in self.test_loader:
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            outputs = self.global_model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return correct / total if total > 0 else 0.0

    def run(self, n_rounds=None, local_epochs=None, lr=None, verbose=True):
        n_rounds = n_rounds or config.GLOBAL_ROUNDS
        for r in range(1, n_rounds + 1):
            print(f"\n  Round {r}/{n_rounds}")
            acc = self.run_round(local_epochs=local_epochs, lr=lr)
            if verbose:
                print(f"  -> Global model test accuracy: {acc:.3f}")
        return self.history

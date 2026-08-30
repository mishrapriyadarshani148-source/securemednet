"""
main.py
--------
SecureMedNet - Privacy-Preserving Medical Network
Federated learning simulation across multiple hospitals.

USAGE:
    1. Put your dataset in data/<class_name>/*.jpg  (2 or more classes)
    2. pip install -r requirements.txt
    3. python main.py

No dataset is bundled -- this script will check for one and give clear
instructions if it's missing.
"""

import random

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

import config
from data_utils import (
    check_dataset_present, load_full_dataset, train_test_split,
    split_among_hospitals, make_loader,
)
from model import build_model
from hospital import Hospital
from server import CentralServer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed(config.SEED)

    print("=" * 60)
    print("SecureMedNet: Privacy-Preserving Federated Learning")
    print("=" * 60)
    print(f"Device: {config.DEVICE}")

    # 1. Check dataset is present
    ok, message = check_dataset_present()
    print(f"\n[Dataset check] {message}")
    if not ok:
        print(
            "\nNo usable dataset found. Add your images under "
            f"'{config.DATA_DIR}/' as described above, then rerun "
            "python main.py.\n"
        )
        return

    # 2. Load dataset
    full_dataset, class_names = load_full_dataset()
    print(f"Classes detected: {class_names}")

    train_set, test_set = train_test_split(full_dataset)
    print(f"Train samples: {len(train_set)} | Test samples: {len(test_set)}")

    # 3. Split training data across simulated hospitals (data stays local)
    hospital_subsets = split_among_hospitals(train_set)
    hospitals = []
    for i, subset in enumerate(hospital_subsets):
        loader = make_loader(subset, shuffle=True)
        hospital = Hospital(name=f"Hospital_{i+1}", dataset=subset, loader=loader)
        hospitals.append(hospital)
        print(f"  {hospital.name}: {hospital.n_samples} local samples")

    test_loader = make_loader(test_set, shuffle=False)

    # 4. Build global model
    global_model = build_model(num_classes=len(class_names))

    # 5. Run federated training
    print("\nStarting federated training...")
    server = CentralServer(global_model, hospitals, test_loader)
    history = server.run()

    print(f"\nFinal federated model accuracy: {history[-1]:.3f}")

    # 6. Detailed evaluation report on the test set
    global_model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(config.DEVICE)
            outputs = global_model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\nClassification report (final global model on held-out test set):")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 7. Save trained global model
    torch.save(global_model.state_dict(), config.CHECKPOINT_PATH)
    print(f"Saved global model weights to {config.CHECKPOINT_PATH}")

    # 8. Plot accuracy over rounds
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.xlabel("Federated Round")
    plt.ylabel("Test Accuracy")
    plt.title("SecureMedNet: Global Model Accuracy over Federated Rounds")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.ACCURACY_PLOT_PATH, dpi=150)
    print(f"Saved training curve to {config.ACCURACY_PLOT_PATH}")


if __name__ == "__main__":
    main()

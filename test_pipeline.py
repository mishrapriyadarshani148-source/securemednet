"""
test_pipeline.py
------------------
Sanity-check script: generates a small folder of throwaway random
images (NOT a real dataset) and runs the full federated pipeline on
them, just to confirm your environment/code is wired correctly before
you plug in your real dataset.

Run this FIRST after `pip install -r requirements.txt`:

    python test_pipeline.py

If it completes and prints a final accuracy (even a poor one -- the
images are random noise, so ~50% accuracy is expected and fine), your
setup works. Then delete sample_test_data/ and add your real dataset
under data/ as described in README.md, and run `python main.py`.
"""

import os
import shutil

import numpy as np
from PIL import Image

import config

SAMPLE_DIR = "sample_test_data"
CLASSES = ["class_a", "class_b"]
IMAGES_PER_CLASS = 30


def generate_dummy_dataset():
    if os.path.exists(SAMPLE_DIR):
        shutil.rmtree(SAMPLE_DIR)

    rng = np.random.default_rng(0)
    for cls in CLASSES:
        folder = os.path.join(SAMPLE_DIR, cls)
        os.makedirs(folder, exist_ok=True)
        for i in range(IMAGES_PER_CLASS):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(
                os.path.join(folder, f"{cls}_{i:03d}.png")
            )
    print(f"Generated dummy test dataset at '{SAMPLE_DIR}/' "
          f"({len(CLASSES)} classes x {IMAGES_PER_CLASS} images)")


def main():
    generate_dummy_dataset()

    # Point the pipeline at the dummy dataset and shrink settings so
    # this smoke test runs in seconds, not minutes.
    config.DATA_DIR = SAMPLE_DIR
    config.GLOBAL_ROUNDS = 2
    config.LOCAL_EPOCHS = 1
    config.N_HOSPITALS = 2
    config.NON_IID = False
    config.IMG_SIZE = 64

    # Import AFTER overriding config so modules pick up the test settings
    from data_utils import (
        check_dataset_present, load_full_dataset, train_test_split,
        split_among_hospitals, make_loader,
    )
    from model import build_model
    from hospital import Hospital
    from server import CentralServer

    ok, message = check_dataset_present()
    print(f"[Dataset check] {message}")
    assert ok, "Dummy dataset generation failed"

    full_dataset, class_names = load_full_dataset()
    train_set, test_set = train_test_split(full_dataset)
    print(f"Train: {len(train_set)} | Test: {len(test_set)} | Classes: {class_names}")

    hospitals = []
    for i, subset in enumerate(split_among_hospitals(train_set)):
        loader = make_loader(subset, shuffle=True)
        hospitals.append(Hospital(f"Hospital_{i+1}", subset, loader))
        print(f"  Hospital_{i+1}: {len(subset)} samples")

    test_loader = make_loader(test_set, shuffle=False)
    global_model = build_model(num_classes=len(class_names))

    server = CentralServer(global_model, hospitals, test_loader)
    history = server.run()

    print(f"\nSmoke test complete. Final accuracy: {history[-1]:.3f}")
    print("(Random noise images, so accuracy near chance level is expected & fine.)")
    print("\nIf you saw this message with no errors, your setup works correctly.")
    print(f"You can now delete '{SAMPLE_DIR}/' and add your real dataset under "
          f"'data/' as described in README.md.")


if __name__ == "__main__":
    main()

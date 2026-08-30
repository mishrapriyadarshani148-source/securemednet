"""
config.py
----------
All tunable settings in one place. Adjust these once your dataset is in
place under DATA_DIR.
"""

import torch

# --------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------
# Expected layout (standard torchvision ImageFolder format), works for
# ANY disease / class set, not just brain tumors:
#
#   data/
#     class_1/   e.g. "tumor"        img001.jpg, img002.jpg, ...
#     class_2/   e.g. "no_tumor"     img001.jpg, img002.jpg, ...
#     class_3/   (optional, for multi-class problems)
#
DATA_DIR = "data"
IMG_SIZE = 128          # images are resized to IMG_SIZE x IMG_SIZE
CHANNELS = 3            # 3 = RGB, 1 = grayscale (see data_utils.py)
TEST_SPLIT = 0.2        # fraction of data held out for evaluation

# --------------------------------------------------------------------
# Federated learning setup
# --------------------------------------------------------------------
N_HOSPITALS = 3          # number of simulated hospitals
NON_IID = True           # True = hospitals get skewed class distributions
                          # (realistic: different hospitals see different
                          # case mixes). False = random even split.

GLOBAL_ROUNDS = 15       # number of federated communication rounds
LOCAL_EPOCHS = 2         # local training epochs per hospital, per round
BATCH_SIZE = 16
LEARNING_RATE = 1e-3

# --------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "global_model.pth"
ACCURACY_PLOT_PATH = "federated_accuracy.png"

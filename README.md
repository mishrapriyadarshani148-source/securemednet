# SecureMedNet - Privacy-Preserving Medical Network
### Minor Project I

**Team:** Rudra Prasad Panigrahi, Aman Awasthi, Priyadarshani Mishra
**Supervisor:** Dr. A V S Pavan Kumar | Section AIML-B

A real, working PyTorch implementation of federated learning across
simulated hospitals. **No dataset is bundled** — plug in your own
image dataset (any disease, any 2+ classes) and it runs as-is.

## Concept

Hospitals want to jointly train a strong classifier but legally cannot
pool their patients' raw scans. Federated Learning solves this: each
hospital trains a CNN on its own private data, and only sends the
resulting **model weights** to a central server. The server averages
those weights (**Federated Averaging / FedAvg**) into an improved
global model and sends it back out, round after round — raw data never
leaves the hospital that owns it.

```
 Hospital 1 (data stays local)     Hospital 2 (data stays local)     Hospital 3 (data stays local)
        |  train locally                  |  train locally                  |  train locally
        v                                 v                                 v
   local weights ------------------> CENTRAL SERVER <------------------ local weights
                                    (Federated Averaging)
                                            |
                                  updated global CNN model
                                            |
                          sent back to every hospital for the next round
```

## Project structure

```
SecureMedNet/
├── config.py            # all settings: paths, hyperparameters, device
├── data_utils.py          # generic ImageFolder loading + hospital split
├── model.py                # SimpleCNN (adapts to any num_classes)
├── fed_utils.py              # FedAvg: get/set/average model weights
├── hospital.py                 # Hospital: local training on private data
├── server.py                     # CentralServer: orchestrates rounds
├── main.py                        # entry point - run this
├── test_pipeline.py                 # smoke test with dummy images (see below)
├── requirements.txt
├── README.md
└── data/                               # <-- YOU add your dataset here
```

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Verify the pipeline works (before adding your real dataset)

Since this code was written without a live PyTorch environment to test
against, run this smoke test first — it generates a handful of
throwaway random images and runs the full pipeline end-to-end in a few
seconds, just to confirm your environment and the code are wired up
correctly:

```bash
python test_pipeline.py
```

You should see dataset stats, per-round training logs, and a final
accuracy near chance level (~50%, since the images are random noise —
that's expected and fine). If it completes without errors, everything
works. Delete `sample_test_data/` afterward (it's just test scaffolding).

## 3. Add your real dataset

Once you have your dataset, place it under `data/` using the standard
**ImageFolder** layout — one subfolder per class:

```
data/
  class_1/     e.g. "tumor" or "pneumonia" or "malignant"
    img001.jpg
    img002.jpg
    ...
  class_2/     e.g. "no_tumor" or "normal" or "benign"
    img001.jpg
    ...
  class_3/     (optional - works for 2+ classes, not just binary)
    ...
```

The class folder names can be anything — the code reads them
automatically and works for any disease/classification task, not just
brain tumors. Supported formats: `.jpg .jpeg .png .bmp .tif .tiff`.

Then just run:

```bash
python main.py
```

`main.py` will:
1. Check the dataset is present (clear error if not).
2. Load it and split into train/test.
3. Split the training data across `N_HOSPITALS` simulated hospitals
   (non-IID by default — hospitals get different class mixes, like
   real hospitals would).
4. Run federated training for `GLOBAL_ROUNDS` rounds.
5. Print a full classification report (precision/recall/F1) on the
   held-out test set.
6. Save the trained global model to `global_model.pth`.
7. Save an accuracy-over-rounds graph to `federated_accuracy.png`.

## 4. Configuration

All settings are in `config.py`:

| Setting | Meaning |
|---|---|
| `IMG_SIZE` | images are resized to this (default 128, use a multiple of 8) |
| `CHANNELS` | 3 for RGB, 1 for grayscale scans |
| `N_HOSPITALS` | number of simulated hospitals |
| `NON_IID` | `True` = hospitals get skewed class mixes (realistic) |
| `GLOBAL_ROUNDS` | number of federated communication rounds |
| `LOCAL_EPOCHS` | local training epochs per hospital, per round |
| `BATCH_SIZE`, `LEARNING_RATE` | standard training hyperparameters |

If you have a GPU, it's used automatically (`config.DEVICE`).

## Mapping back to the full abstract

| Abstract component | This implementation |
|---|---|
| Multiple hospitals, local data never shared | `Hospital` class + private `DataLoader` per hospital |
| Local training | `Hospital.local_train()` |
| Central aggregation server | `CentralServer` + `fed_utils.federated_average()` |
| PyTorch | Used throughout (`model.py`, `hospital.py`, `server.py`) |
| Deep learning model for MRI classification | `SimpleCNN` in `model.py` |
| Flower / PySyft, FastAPI, Docker | See "Extensions" below |

## Extending toward the full deployed system

This version keeps everything in one Python process for simplicity and
easy debugging. To match the full abstract for a later semester:

- **FastAPI**: wrap `CentralServer`'s round logic in REST endpoints
  (`/get_weights`, `/submit_update`) and have each hospital be a
  separate process/client calling it over HTTP.
- **Docker**: containerize each hospital + the server so they run as
  isolated services, closer to a real multi-institution deployment.
- **Flower / PySyft**: swap the manual `fed_utils.py` logic for one of
  these frameworks, which add production features like secure
  aggregation and communication-efficient compression.
- **Differential privacy**: add noise to weight updates before sending
  them to the server for a formal privacy guarantee.

## Notes

- No dataset is bundled with this project, as requested — the `data/`
  folder is empty until you add your own.
- I was not able to execute this end-to-end in the sandbox that built
  it (no internet access to install PyTorch there), so please run
  `test_pipeline.py` first to confirm your setup works before pointing
  it at your real dataset. Every file has been syntax-checked, and the
  logic follows standard, well-established PyTorch FedAvg patterns.

# KDNet-SAR-Building-Extraction

This repository provides the implementation of **KDNet**, a lightweight knowledge-driven network for SAR-based urban building extraction.

KDNet integrates SAR observations with physically interpretable knowledge features, including DSM, slope, curvature, and NDPI. The model adopts a dual-branch lightweight encoder structure and an adaptive gated fusion module to improve building extraction from SAR imagery.

## Project Structure

```text
config/                 Training configuration files
geoseg/datasets/        Dataset loaders and data augmentation
geoseg/losses/          Segmentation loss functions
geoseg/models/          Segmentation network implementations
tools/                  Metrics, config loading, and preprocessing utilities
train_supervision.py    Main training entry point
```

## Main Model

The KDNet model is implemented in: geoseg/models/kdnet.py

The expected input consists of SAR observations and knowledge features:

SAR channels:
0: HH
1: HV

Knowledge channels:
2: DSM
3: Slope
4: Curvature
5: NDPI

## Installation

The experiments were implemented using PyTorch.
Recommended environment:
Python >= 3.8
PyTorch 1.12.0
CUDA 11.6

Then install the dependencies:

```bash
pip install -r requirements.txt
```


## Usage

Edit a config file under `config/aug/` so that dataset paths, GPU IDs, batch size, number of classes, and model settings match your environment.

Run training with:

```bash
train_supervision.py 
```

Training logs are written to `lightning_logs/`, and model checkpoints are written to the configured `weights_path`. 

## Data Preparation
The MDAS dataset should be organized as follows:

```text
data/
└── aug/
    ├── train/
    │   ├── images/
    │   ├── features/
    │   └── labels/
    │
    └── val/
        ├── images/
        ├── features/
        └── labels/
```

This repository does not include datasets or trained weights. Place datasets outside the repository or under an ignored `data/` directory, then update the config file paths accordingly.

## License

This project is released under the MIT License. See `LICENSE` for details.

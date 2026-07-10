# Remote Sensing Semantic Segmentation

This repository contains PyTorch Lightning code for remote sensing semantic segmentation experiments. It includes dataset loaders, segmentation models, loss functions, training configuration files, and patch-splitting utilities.

## Project Structure

```text
config/                 Training configuration files
geoseg/datasets/        Dataset loaders and data augmentation
geoseg/losses/          Segmentation loss functions
geoseg/models/          Segmentation network implementations
tools/                  Metrics, config loading, and preprocessing utilities
train_supervision.py    Main training entry point
```

## Supported Components

- Models including UNetFormer, FTUNetFormer, DCSwin, BANet, ABCNet, A2FPN, MANet, PyramidMamba, and KDNet variants.
- Dataset utilities for AugDataset, LoveDA, Potsdam, Vaihingen, and UAVID-style data.
- Common segmentation metrics including mIoU, F1, and OA.
- Patch split and mask conversion tools for remote sensing datasets.

## Installation

Create a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version from the official PyTorch instructions if needed.

## Usage

Edit a config file under `config/aug/` so that dataset paths, GPU IDs, batch size, number of classes, and model settings match your environment.

Run training with:

```bash
python train_supervision.py -c config/aug/unetformer.py
```

Training logs are written to `lightning_logs/`, and model checkpoints are written to the configured `weights_path`. These generated outputs are ignored by Git.

## Data

This repository does not include datasets or trained weights. Place datasets outside the repository or under an ignored `data/` directory, then update the config file paths accordingly.

## License

This project is released under the MIT License. See `LICENSE` for details.

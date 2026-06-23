# Efficient-Dehaze-Project

Efficient Single Image Dehazing using Dynamic Token Reduction and Vision Transformers

---

## Overview

This project presents an efficient image dehazing framework based on Vision Transformers and adaptive token reduction techniques.

While transformer-based image restoration models achieve state-of-the-art performance, their computational complexity grows rapidly due to dense self-attention operations. To address this limitation, this project introduces a lightweight dehazing architecture that selectively preserves informative visual tokens while reducing redundant computations.

The proposed framework combines:

* Restormer-based image restoration
* Dynamic token reduction
* Adaptive feature aggregation (DynaPool)
* Lightweight transformer design
* FLOPs and parameter analysis

The objective is to improve computational efficiency while maintaining competitive dehazing performance.

---

## Key Features

* Single Image Dehazing
* Vision Transformer Architecture
* Dynamic Token Reduction
* Adaptive Pooling Mechanism (DynaPool)
* FLOPs and Parameter Benchmarking
* Automated Training Visualization
* Checkpoint Management
* Sample Image Generation During Training

---

## Project Structure

```text
Efficient-Dehaze-Project/
├── checkpoints/
├── data/
├── logs/
├── models/
│   └── dynapool_restormer.py
├── results/
├── scripts/
├── dataset.py
├── train.py
├── eval.py
└── requirements.txt
```

---

## Model Architecture

The proposed architecture is based on a Restormer backbone enhanced with a dynamic token reduction module.

Pipeline:

```text
Hazy Image
     ↓
Patch Embedding
     ↓
Dynamic Token Reduction
     ↓
Transformer Blocks
     ↓
DynaPool Aggregation
     ↓
Image Reconstruction
     ↓
Dehazed Output
```

The token reduction module retains only the most informative tokens according to a predefined keep ratio.

---

## Installation

### Create Environment

```bash
python -m venv dehaze_env
source dehaze_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Example training command:

```bash
python train.py \
    --data_dir ./data \
    --batch_size 8 \
    --image_size 256 \
    --epochs 150 \
    --lr 2e-4 \
    --keep_ratio 0.5
```

---

## Hyperparameters

| Parameter     | Default |
| ------------- | ------- |
| Batch Size    | 8       |
| Image Size    | 256     |
| Learning Rate | 2e-4    |
| Epochs        | 50      |
| Keep Ratio    | 0.5     |

---

## Training Outputs

During training the framework automatically generates:

### Checkpoints

```text
checkpoints/
├── efficient_dehaze_epoch_10.pth
├── efficient_dehaze_epoch_20.pth
└── ...
```

### Sample Restoration Results

```text
results/
├── epoch_10_samples.png
├── epoch_20_samples.png
└── ...
```

### Training Statistics

```text
logs/
├── loss_curve.png
└── training_history.csv
```

---

## Computational Analysis

The training script automatically measures:

* Number of Parameters
* FLOPs
* Token Retention Ratio

Example output:

```text
Token Keep Ratio : 50%
Parameters       : X.XX M
FLOPs            : X.XX G
```

These statistics are exported for experimental comparison and ablation studies.

---

## Experimental Datasets

The model is designed for standard image dehazing benchmarks including:

* O-HAZE
* I-HAZE

Additional paired haze datasets can also be used by modifying the dataset loader.

---

## Research Motivation

Transformer-based image restoration models often suffer from excessive computational cost due to attention operations across all image tokens.

This project investigates whether dynamic token reduction can:

1. Reduce computational complexity.
2. Lower FLOPs.
3. Maintain restoration quality.
4. Improve efficiency-performance trade-offs.

---

## Future Work

* Dynamic token selection based on attention scores
* Multi-scale token reduction
* Diffusion Transformer integration
* Real-time edge deployment
* Adaptive keep-ratio learning

---

## License

MIT License

---

## Author

Youngeun Kim

Department of Artificial Intelligence

Jeonju University

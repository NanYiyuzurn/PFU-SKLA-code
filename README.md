# PFU-SKLA

Official code framework for **PFU-SKLA**, a personalized federated unlearning method based on selective key-layer adaptation.

This repository has been cleaned and reorganized to keep only the code path related to **PFU-SKLA**. Legacy multi-algorithm entry points, analysis scripts, figures, and auxiliary artifacts have been removed so that the project can serve as a compact and focused research codebase.

## Overview

PFU-SKLA follows a two-stage pipeline:

1. **Federated pretraining**
   - Train a global model under the federated setting.
   - Estimate layer importance during training.
2. **Selective unlearning**
   - Identify key layers according to the PFU-SKLA selection strategy.
   - Attach sparse LoRA adapters only to the selected layers.
   - Perform unlearning for the target forgetting scenario.

The current framework supports three forgetting settings:

- `client`: client-level unlearning
- `class`: class-level unlearning
- `sample`: sample-level / backdoor unlearning

## Repository Structure

```text
PFU-SKLA-code/
├── main_PFU_SKLA.py
├── algs/
│   ├── pfu_skla.py
│   ├── fused_unlearning.py
│   └── fl_base.py
├── dataset/
│   ├── data_utils.py
│   └── generate_data.py
├── models/
│   ├── Model_base.py
│   ├── LeNet_FashionMNIST.py
│   ├── CNN_Cifar10.py
│   ├── CNN_Cifar100.py
│   └── ViT_Cifar100.py
├── alg_utils/
│   └── ada_hessian.py
├── utils.py
├── noniid_data_save.py
└── requirements.txt
```

## Main Files

- `main_PFU_SKLA.py`
  - Main training and unlearning entry point.
  - Handles argument parsing, data preparation, PFU-SKLA pretraining, and the three forgetting pipelines.
- `algs/pfu_skla.py`
  - Public algorithm entry for the `PFUSKLA` class.
- `algs/fused_unlearning.py`
  - Core implementation of PFU-SKLA, including key-layer selection and unlearning routines.
- `algs/fl_base.py`
  - Base federated learning utilities, local training, evaluation, and aggregation.
- `utils.py`
  - Model initialization, evaluation helpers, sampling utilities, and attack preprocessing functions.

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

The current framework is organized around the image datasets already supported by the codebase:

- CIFAR-10
- CIFAR-100
- FashionMNIST

Dataset downloading and partitioning are handled by the code in `dataset/`.

## Quick Start

Run PFU-SKLA with client-level unlearning:

```bash
python main_PFU_SKLA.py --data_name cifar100 --forget_paradigm client
```

Run PFU-SKLA with class-level unlearning:

```bash
python main_PFU_SKLA.py --data_name cifar100 --forget_paradigm class
```

Run PFU-SKLA with sample-level unlearning:

```bash
python main_PFU_SKLA.py --data_name cifar100 --forget_paradigm sample
```

## Key Arguments

- `--data_name`
  - Dataset name, such as `cifar10`, `cifar100`, or `fashionmnist`.
- `--forget_paradigm`
  - Forgetting setting: `client`, `class`, or `sample`.
- `--save_path`
  - Directory name used for checkpoints and result files.
- `--pretrain_global_epoch`
  - Number of federated pretraining rounds.
- `--global_epoch`
  - Number of unlearning rounds.
- `--local_epoch`
  - Number of local update epochs per client.
- `--pfu_skla_num_key_layers`
  - Total number of selected key layers.
- `--pfu_skla_encoder_topk`
  - Number of selected encoder layers.
- `--pfu_skla_classifier_topk`
  - Number of selected classifier layers.

Example:

```bash
python main_PFU_SKLA.py \
  --data_name cifar100 \
  --forget_paradigm client \
  --pfu_skla_num_key_layers 2 \
  --pfu_skla_encoder_topk 1 \
  --pfu_skla_classifier_topk 1
```

## Method Pipeline

The retained code implements the following workflow:

1. Build federated client data loaders.
2. Initialize the backbone model.
3. Perform PFU-SKLA pretraining.
4. Compute layer sensitivity and select key layers.
5. Insert sparse LoRA adapters on selected layers only.
6. Run unlearning under the chosen forgetting setting.
7. Evaluate forgetting and retention behavior.

## Notes

- This repository is a **cleaned PFU-SKLA-only framework**.
- Historical multi-method scripts and non-code artifacts have been removed intentionally.
- The internal file `algs/fused_unlearning.py` is kept as the main implementation file for compatibility with the current code organization, while the exposed algorithm interface is unified under **PFU-SKLA**.

## Citation

If you use this codebase in your research, please cite the corresponding PFU-SKLA paper.

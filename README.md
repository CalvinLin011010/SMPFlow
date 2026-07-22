# SMPFlow

This repository contains the anonymized implementation of **SMPFlow: Spectral Multi-Proposal Flow for Sequential Recommendation** together with the processed YooChoose benchmark used by the release example.

SMPFlow builds a history-conditioned source for conditional Flow Matching. It combines contextual, low-frequency, and spectral-residual sequence views into a source anchor, expands the anchor into deterministic proposals, and refines every proposal with a conditional velocity field. The proposals are deterministic continuation hypotheses; they are not posterior or uncertainty samples.

## Repository Contents

```text
.
|-- SMPFlow.py
|-- layers.py
|-- metrics.py
|-- evaluation.py
|-- run_yoochoose.sh
|-- requirements.txt
|-- SHA256SUMS
`-- data/
    `-- yoochoose/
        |-- README.md
        |-- data_statis.df
        |-- train_data.df
        |-- val_data.df
        `-- test_data.df
```

`SMPFlow.py` contains model construction, training, checkpointing, and evaluation. `layers.py` contains the self-attention and feed-forward layers. `metrics.py` and `evaluation.py` contain ranking, diversity, and item-frequency evaluation utilities.

## Environment

The reference environment uses Linux and Python 3.9. A CUDA-capable GPU is recommended for full training, but the implementation also falls back to CPU.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CUDA installation, install the PyTorch build compatible with the local CUDA driver before installing the remaining packages if the default PyPI wheel is unsuitable.

## YooChoose Run

Run the released YooChoose configuration from the repository root:

```bash
bash run_yoochoose.sh
```

The launcher accepts environment overrides without editing the file:

```bash
GPU=1 SEED=3407 EPOCHS=800 OUTPUT_DIR=outputs/yoochoose_seed3407 bash run_yoochoose.sh
```

Set `GPU` to the physical GPU exposed to the process. Set `GPU` to an empty value to force CPU execution. Full training on CPU is not practical for this dataset.

The script writes console and TensorBoard logs under `OUTPUT_DIR`, model checkpoints under `OUTPUT_DIR/checkpoints`, and the consolidated metric CSV in the repository root. Best checkpoints are selected by validation HR at the corresponding cutoff; test HR is never used as a checkpoint-selection signal.

## Released Hyperparameters

The launcher exposes every parameter used for the YooChoose release configuration.

| Component | Setting |
|---|---:|
| Hidden size | 64 |
| Maximum history length | 10 |
| Attention heads | 1 |
| Dropout | 0.1 |
| Batch size | 256 |
| Evaluation batch size | 100 |
| Optimizer | AdamW |
| Learning rate | 0.00007 |
| Weight decay | 0.00000001 |
| Random seed | 3407 |
| Spectral cutoff `z` | 3 |
| Time distribution | Beta(2, 5) |
| Number of proposals `K` | 4 |
| Proposal scale | 0.08 |
| Include the base anchor | True |
| Training responsibility | Softmin |
| Responsibility temperature | 0.10 |
| Inference logit aggregation | LogSumExp |
| Source MSE weight | 0.05 |
| Source ranking weight | 0.10 |
| Direction diversity weight | 0.003 |
| Training source jitter | 0.0 |
| Evaluation source jitter | 0.0 |
| Flow ODE integrator | Heun |
| Fixed integration steps | 20 |
| Padding item ID | 9514 |
| Maximum epochs | 800 |
| Validation patience | 300 epochs |

The implementation also supports Euler, RK4, and adaptive RK45 through `--sampler`. Fixed-step solvers use `--sampler_steps`; RK45 uses `--rtol` and `--atol`.

## Model Objective

For a target embedding `x_0` and a history-conditioned proposal `x_1`, training samples a continuous time and constructs the linear path

```text
x_t = (1 - t) x_0 + t x_1.
```

The velocity field predicts `x_1 - x_0`. The total objective combines proposal-weighted Flow Matching, source-to-target MSE, source-level item ranking, and proposal-direction diversity. At inference, every proposal is integrated backward from `t = 1` to `t = eps`, converted to catalog logits, and aggregated across proposals.

## Data

The included files are processed YooChoose interaction sequences. See `data/yoochoose/README.md` for schema, split statistics, padding conventions, and integrity hashes. The files are Python pickle objects and should only be loaded from a trusted source.

YooChoose is a third-party public benchmark. Its original terms and attribution requirements continue to apply; this repository does not relicense the dataset.

## Integrity Check

From the repository root, verify all processed data files with:

```bash
sha256sum --check SHA256SUMS
```

## Reproducibility Scope

This package contains the model code, the released YooChoose parameterization, and the processed train/validation/test splits. It does not contain pretrained checkpoints or claimed experimental outputs. A syntax check or short smoke run verifies the software path only and is not evidence of the reported recommendation quality.

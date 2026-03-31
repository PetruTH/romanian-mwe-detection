# Romanian Multiword Expression Detection

Reproduction of the paper: **"Romanian Multiword Expression Detection Using Multilingual Adversarial Training and Lateral Inhibition"** (Avram et al., 2023) — [arXiv:2304.11350](https://arxiv.org/abs/2304.11350)

## Overview

This project implements a system for detecting verbal multiword expressions (VMWEs) in Romanian text using the PARSEME 1.2 shared task data. The key contributions are:

1. **Lateral Inhibition Layer** — A biologically-inspired neural layer that creates language-independent embeddings by gating embedding dimensions based on cross-dimensional interactions
2. **Adversarial Training** — Domain-adversarial training (DANN) with gradient reversal to force the feature extractor to produce language-independent representations
3. **Multilingual Training** — Combining all 14 PARSEME 1.2 languages to improve Romanian MWE detection

### Key Results (from the paper)

| Model | Global F1 | Unseen F1 |
|-------|-----------|-----------|
| RoBERT (monolingual) | 92.21% | **60.56%** |
| XLM-RoBERTa (monolingual) | 91.09% | 56.61% |
| XLM-RoBERTa + Adv + LI (multilingual) | 91.53% | 59.36% |

## Architecture

```
Input tokens → BERT/XLM-R (Feature Extractor F) → embeddings
                                                      │
                                           ┌──────────┴──────────┐
                                           ▼                      ▼
                                [Lateral Inhibition]      Gradient Reversal (GRL)
                                           │                      │
                                           ▼                      ▼
                                  Classifier C              Language Disc. LG
                                  (MWE labels)              (language labels)
```

### Lateral Inhibition (Equation 1)
```
Y = X · Diag(H(X · ZeroDiag(W^T) + b))
```
- **ZeroDiag**: Removes self-connections (no dimension inhibits itself)
- **H**: Heaviside step function (binary gate)
- **Surrogate gradient**: Uses parameterized sigmoid for backpropagation

### Adversarial Training (Equation 2)
```
θ_F = θ_F - α · (∂L_y/∂θ_F - λ · ∂L_lg/∂θ_F)
```
- The GRL negates gradients from the language discriminator
- Forces the encoder to produce language-independent features

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd romanian-mwe-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
# or for development:
pip install -e ".[dev]"
```

## Data

Download the PARSEME 1.2 shared task data:

```bash
# Option 1: Using the download script
python scripts/download_data.py

# Option 2: Using bash
bash scripts/download_data.sh

# Option 3: Manual download
git clone --depth 1 https://gitlab.com/parseme/sharedtask-data.git data/raw/sharedtask-data
```

The data should be at `data/raw/sharedtask-data/1.2/` with subdirectories for each language (RO, FR, DE, etc.), each containing `train.cupt`, `dev.cupt`, and `test.cupt`.

## Usage

### Run a specific experiment

```bash
# Monolingual RoBERT (best monolingual model)
python -m src.main --experiment monolingual_robert

# Multilingual XLM-RoBERTa with adversarial training + lateral inhibition
python -m src.main --experiment multilingual_xlmr_adv_li
```

### Run all experiments

```bash
# All experiments from the paper
python -m src.main --run_all

# Only monolingual experiments (Table 1)
bash scripts/run_experiment.sh --monolingual

# Only multilingual experiments (Table 2)
bash scripts/run_experiment.sh --multilingual
```

### Evaluate a trained model

```bash
python -m src.main --evaluate --model_dir outputs/monolingual_robert/best_model
```

### Custom configuration

```bash
python -m src.main --experiment monolingual_xlmr \
    --learning_rate 3e-5 \
    --batch_size 32 \
    --num_epochs 30
```

## Project Structure

```
romanian-mwe-detection/
├── configs/
│   ├── base_config.yaml          # Default hyperparameters
│   └── experiment_config.yaml    # All experiment configurations
├── src/
│   ├── main.py                   # Entry point
│   ├── data/
│   │   ├── dataset.py            # PARSEME .cupt parsing & PyTorch datasets
│   │   ├── preprocessing.py      # Romanian diacritics normalization
│   │   └── tokenization.py       # Subword tokenization alignment
│   ├── models/
│   │   ├── mwe_classifier.py     # Full model (BERT + LI + classifier + discriminator)
│   │   ├── lateral_inhibition.py # Lateral inhibition layer (Eq. 1)
│   │   ├── gradient_reversal.py  # Gradient reversal layer (DANN)
│   │   └── adversarial_trainer.py # Lambda annealing scheduler
│   ├── training/
│   │   ├── train.py              # Training loop
│   │   ├── evaluate.py           # PARSEME-style MWE evaluation
│   │   └── adversarial_loss.py   # Combined MWE + adversarial loss
│   └── utils/
│       ├── config.py             # Configuration management
│       ├── logging_utils.py      # Logging setup
│       └── metrics.py            # MWE-level P/R/F1 metrics
├── scripts/
│   ├── download_data.py          # Download PARSEME data
│   ├── download_data.sh          # Bash download script
│   └── run_experiment.sh         # Run experiments
├── tests/
│   ├── test_data.py              # Data pipeline tests
│   └── test_models.py            # Model architecture tests
├── data/raw/                     # Downloaded PARSEME data
├── outputs/                      # Training outputs & saved models
├── requirements.txt
└── setup.py
```

## Experiments

All 12 experiments from the paper are defined in `configs/experiment_config.yaml`:

### Table 1: Monolingual Training
- `monolingual_robert` — RoBERT (Romanian BERT)
- `monolingual_distil_robert` — Distil-RoBERT
- `monolingual_mbert` — M-BERT
- `monolingual_xlmr` — XLM-RoBERTa

### Table 2: Multilingual Training
- `multilingual_mbert` — M-BERT baseline
- `multilingual_mbert_li` — M-BERT + Lateral Inhibition
- `multilingual_mbert_adv` — M-BERT + Adversarial Training
- `multilingual_mbert_li_adv` — M-BERT + LI + Adv
- `multilingual_xlmr` — XLM-RoBERTa baseline
- `multilingual_xlmr_li` — XLM-RoBERTa + LI
- `multilingual_xlmr_adv` — XLM-RoBERTa + Adv
- `multilingual_xlmr_adv_li` — XLM-RoBERTa + Adv + LI (**best multilingual**)

## MWE Types (Romanian)

| Type | Description | Example |
|------|-------------|---------|
| VID | Verbal idiom | "fura somnul" (fall asleep) |
| LVC.full | Light verb construction (full) | "da citire" (read) |
| LVC.cause | Light verb construction (causative) | "da foc" (put on fire) |
| IRV | Inherently reflexive verb | "se gândi" (think) |

## Citation

```bibtex
@article{avram2023romanian,
  title={Romanian Multiword Expression Detection Using Multilingual 
         Adversarial Training and Lateral Inhibition},
  author={Avram, Andrei-Marius and Barbu Mititelu, Verginica and 
          Cercel, Dumitru-Clementin},
  journal={arXiv preprint arXiv:2304.11350},
  year={2023}
}
```

## Docker — Annotation Server

Deploy the annotation-only UI on any server with Docker. This builds a lightweight image (~50 MB) with no ML dependencies — only Flask + the golden dataset.

```bash
# Build and start
docker compose up -d --build

# The annotation UI is available at:
# http://<server-ip>:5000/annotate
```

Annotations are persisted on the host in `outputs/annotations/` (one JSON file per annotator).

To stop:

```bash
docker compose down
```

## License

MIT License

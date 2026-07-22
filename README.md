# ReGEN


## Project Structure

```
ReGEN/
├── RQ-VAE/          # Index training module
│   ├── main.py      # Training entry point
│   ├── trainer.py   # Trainer
│   ├── models/      # Model definitions
│   └── datasets.py  # Dataset processing
├── GR_train/        # Generative retrieval model training module
│   ├── finetune.py  # English model training
│   ├── finetune_mt5.py  # Multilingual model training
│   ├── test.py      # English model testing
│   ├── test_mt5.py  # Multilingual model testing
│   └── data.py      # Data processing
└── data_process/    # Data preprocessing scripts
```

## Requirements

- Python 3.8+
- PyTorch 1.10+
- transformers
- Other dependencies can be found in requirements.txt files of each module

## Quick Start

### 1. Index Training

First, train the RQ-VAE model to generate indices:

```bash
cd RQ-VAE
bash train_tokenizer.sh
```

After training, generate SIDs (Semantic IDs):

```bash
cd RQ-VAE
bash tokenize.sh
```

### 2. Generative Retrieval Model Training

#### English Version

```bash
cd GR_train
bash train.sh
```

#### Multilingual Version

```bash
cd GR_train
bash train_mt5.sh
```

### 3. Model Inference

#### English Version

```bash
cd GR_train
bash test.sh
```

#### Multilingual Version

```bash
cd GR_train
bash test_mt5.sh
```


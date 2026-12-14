# CSI-KT

This repository contains the full knowledge tracing model. The forward pass in [model.py](model.py) combines SAQR, a Wasserstein Transformer adapted from the UKT backbone, and TPSR. It returns a probability for each knowledge component (KC) token and a scalar auxiliary loss.

| File | Responsibility |
| --- | --- |
| [model.py](model.py) | `CSIKT.forward`, SAQR, Wasserstein attention, Time3, TPSR and the prediction head |
| [main.py](main.py) | Preparation, training, validation, checkpoint loading and testing |
| [data.py](data.py) | Student histories, fold isolation, peer matching, support counts and sequence views |
| [metadata.py](metadata.py) | Structural tokens from problem steps or subject hierarchies |
| [preprocess.py](preprocess.py) | Dataset readers, ID mapping and student splits |
| [test_csi.py](test_csi.py) | Synthetic checks including training and checkpoint reload for all three input formats |

## Installation and quick check

Run from this directory in a fresh Python 3.13 environment. The pinned dependencies were tested on CPU. For GPU training, install a PyTorch build compatible with the local CUDA environment.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests create temporary synthetic data. Their scores are only for checking execution.

## Data

Supply the original benchmark files locally. Raw data, student histories and trained weights are excluded from this distribution.

```text
data/
  algebra2005/
    algebra_2005_2006_train.txt
  bridge2algebra2006/
    bridge_to_algebra_2006_2007_train.txt
  nips_task34/
    train_task_3_4.csv
    metadata/
      answer_metadata_task_3_4.csv
      question_metadata_task_3_4.csv
      subject_metadata.csv
```

Run preparation once per dataset, using its directory name as the dataset argument.

```bash
python main.py prepare --dataset algebra2005
python main.py prepare --dataset bridge2algebra2006
python main.py prepare --dataset nips_task34
```

Preparation writes `train_valid.csv`, `test.csv` and `keyid2idx.json` inside each dataset directory. Histories use one row per student with columns `uid`, `fold`, `questions`, `concepts`, `responses`, `timestamps` and `is_repeat`. Sequence fields are comma-separated. Times are in milliseconds. Naive raw timestamps are interpreted as UTC. The mapping supplies zero-based question and concept IDs and `max_concepts`.

If these three prepared files already exist from the original pipeline, skip preparation. Keep the original raw structural metadata for training. The loader derives standard chunks and sliding windows directly from unpadded histories. It ignores precomputed sequence CSVs and caches. Custom splits or chunking require a separate consistency check.

## Training and testing

```bash
python main.py train --dataset algebra2005 --fold 0
python main.py test --dataset algebra2005 --fold 0
```

Use `--data PATH` for the parent of the dataset directories and `--output PATH` for the run directory. CUDA is selected when available. Use `--device cpu` for CPU execution. To reproduce the five validation folds, run training once per fold from 0 through 4 for each dataset.

Training selects the checkpoint with the highest validation AUC, reloads it and evaluates the held-out students under both protocols. It writes `best.pt` and `metrics.json` to `outputs/<dataset>/fold<fold>_seed<seed>/`. A second run requires a fresh output directory. The test command prints metrics without modifying the checkpoint.

For an original full-model state dictionary, supply `test --checkpoint PATH` with the corresponding dataset, fold and original prepared files. Bare weights carry no fold provenance. The loader maps the original names and checks all active tensors strictly.

## Reproduction details

- Split by student with random state 1024, hold out 20% for testing and divide the remainder into five folds. Retain histories with at least three interactions. Standard chunks have length 200 and discard tails of length one or two.
- SAQR counts original attempts in the four training folds after chunking, using `is_repeat == 0`. Each question receives a shared KC prior. Its private residual has weight `log1p(count) / log1p(max_count)`. Available structural features receive the complementary weight. Static question–KC pairs come from the train/validation sequences without responses. Semantic distillation uses a detached teacher and weight 0.05.
- TPSR combines elapsed time since the same KC, elapsed time since the preceding token and prior KC practice count with four peer features. Match on KC, local and global exposure stages, and local and global pre-response mastery bins. Training excludes the query student's entire UID hash group. Validation and test queries use only the training library. Empty matches yield zeros.
- A multi-KC response updates the peer history once after all siblings have been queried. The Transformer and Time3 use token ordering within each chunk. As in the reference protocol, an earlier KC token from the same question can appear in a later sibling's history. Report results as KC-token metrics.
- The model uses four layers, four heads, width 256, feed-forward width 64 and dropout 0.1. Initialization and dropout draws preserve the reference random stream. The second layer normalization operates on the feed-forward outputs directly.
- Defaults are seed 42, batch size 32, Adam with learning rate 0.0001 and weight decay 0.00001, up to 200 epochs. Batches follow the prepared row order. Early stopping waits ten epochs for an AUC increase greater than 0.001, while every new maximum is saved.
- Standard evaluation scores all valid tokens after the first in each chunk. Window evaluation scores the initial window the same way and only the newest token in each subsequent window. Both report ROC AUC and accuracy at a threshold of 0.5.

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

## Environment Setup and Verification

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

## Data Preparation

Run the following command once for each dataset:

```bash
python main.py prepare --dataset algebra2005
python main.py prepare --dataset bridge2algebra2006
python main.py prepare --dataset nips_task34
```

## Model Training and Testing

Example using Algebra2005, Fold 0:

```bash
python main.py train --dataset algebra2005 --fold 0
python main.py test --dataset algebra2005 --fold 0
```

Replace `--dataset` with the corresponding dataset name to run other datasets.

## GPU / CPU Execution

```bash
# Run on a specific GPU
CUDA_VISIBLE_DEVICES=0 python main.py train --dataset algebra2005 --fold 0

# Run on CPU
python main.py train --dataset algebra2005 --fold 0 --device cpu
```

## Custom Data and Output Paths

```bash
python main.py train --dataset algebra2005 --fold 0 \
  --data PATH \
  --output PATH
```

- `--data`: Parent directory containing the dataset folders.
- `--output`: Directory for saving model checkpoints and experimental results.

## Testing with a Pretrained Checkpoint

```bash
python main.py test --dataset algebra2005 --fold 0 \
  --checkpoint PATH
```

Replace `PATH` with the path to the pretrained model checkpoint.

Use the corresponding dataset, fold, and original prepared data files when evaluating a checkpoint.

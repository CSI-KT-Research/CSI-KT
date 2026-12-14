"""Single entry point for CSI-KT preprocessing, training and evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import LENGTH, PeerLibrary, Sequences, configure_saqr, histories
from metadata import RAW_FILES
from model import CSIKT
from preprocess import prepare


def convert_state(state):
    """Accept original full checkpoints, skipping only known inactive tensors."""
    unused = {
        "qa_embed_diff.weight", "skhim_item_problem_parent", "skhim_problem_child_count",
        "skhim_problem_confidence", "skhim_item_semantic_problem",
        "skhim_item_semantic_section", "skhim_item_semantic_template",
        "post_temporal_fusion.jtes_gap_thresholds_ms",
        "post_temporal_fusion.output_norm.weight", "post_temporal_fusion.output_norm.bias",
        "post_temporal_fusion.uncert_gate.weight", "post_temporal_fusion.uncert_gate.bias",
    }

    def rename(key):
        if key.startswith(("kc_item_prior.", "item_private_coeff.", "item_modulation_basis",
                           "semantic_token_coeff.", "semantic_modulation_basis", "skhim_")):
            return "saqr." + key.removeprefix("skhim_")
        return (key.replace("post_temporal_fusion.", "tpsr.")
                .replace("population_feat.encoder.", "peer_encoder.")
                .replace("evidence_proj.", "peer_proj.")
                .replace("te_source_logits", "source_logits")
                .replace("model.blocks_2.", "backbone.layers.")
                .replace("model.", "backbone."))

    return {rename(k): v for k, v in state.items() if k not in unused}


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, batch, device):
    *inputs, selected = [x.to(device) for x in batch]
    probabilities, aux = model(*inputs)
    return probabilities[selected], inputs[2][selected], aux


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        p, y, _ = predict(model, batch, device)
        labels.append(y.cpu())
        scores.append(p.cpu())
    y = torch.cat(labels).numpy()
    p = torch.cat(scores).numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("AUC requires both correct and incorrect answers")
    return {"auc": float(roc_auc_score(y, p)), "acc": float(accuracy_score(y, p >= 0.5)),
            "targets": len(y)}


def train(model, train_loader, valid_loader, args, checkpoint, provenance):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best, reference, improved = -1.0, -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            p, y, aux = predict(model, batch, args.device)
            loss = F.binary_cross_entropy(p.double(), y.double()) + aux
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        valid = evaluate(model, valid_loader, args.device)
        print(json.dumps({"epoch": epoch, "validation": valid}), flush=True)
        auc = valid["auc"]
        if auc > best:
            best = auc
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "source": provenance,
                        "epoch": epoch, "validation": valid, "seed": args.seed,
                        "batch_size": args.batch_size}, temp)
            temp.replace(checkpoint)
        if auc > reference + 0.001:
            reference, improved = auc, epoch
        if epoch - improved >= 10:
            break


def history_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    root = args.data / args.dataset
    if args.action == "prepare":
        prepare(root, args.dataset)
        return

    seed_all(args.seed)
    mapping_bytes = (root / "keyid2idx.json").read_bytes()
    mapping = json.loads(mapping_bytes)
    provenance = {"dataset": args.dataset, "fold": args.fold,
                  "mapping": hashlib.sha256(mapping_bytes).hexdigest(),
                  "histories": history_digest(root / "train_valid.csv")}
    output = args.output / args.dataset / f"fold{args.fold}_seed{args.seed}"
    checkpoint = args.checkpoint or output / "best.pt"
    if args.action == "train" and checkpoint.exists():
        raise FileExistsError(f"{checkpoint} exists. Choose another --output directory.")
    if args.action == "test" and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    students = histories(root / "train_valid.csv")
    training = [h for h in students if h.fold != args.fold]
    validation = [h for h in students if h.fold == args.fold]
    if not training or not validation:
        raise ValueError("Missing training or validation students")
    model = CSIKT(len(mapping["concepts"]), len(mapping["questions"]), mapping["max_concepts"], LENGTH)

    def loader(group, window=False):
        return DataLoader(Sequences(group, window), batch_size=args.batch_size, shuffle=False)

    if args.action == "train":
        output.mkdir(parents=True, exist_ok=True)
        library = PeerLibrary(training)
        library.attach(training, training=True)
        library.attach(validation)
        configure_saqr(model, root, args.dataset, mapping, students, args.fold)
        train(model.to(args.device), loader(training), loader(validation), args, checkpoint, provenance)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "source" in state:
        if state["source"] != provenance:
            raise ValueError("Checkpoint dataset, fold, mapping or training histories differ")
        model.load_state_dict(state["model"])
    else:
        # Standalone state_dict from the original full model.
        model.load_state_dict(convert_state(state))
    model.to(args.device)
    test = histories(root / "test.csv", test=True)
    if {h.uid for h in test} & {h.uid for h in students}:
        raise ValueError("Test students overlap with train/validation")
    if args.action == "test":
        library = PeerLibrary(training)
    library.attach(test)
    results = {"dataset": args.dataset, "fold": args.fold,
               "epoch": state.get("epoch"), "validation": state.get("validation"),
               "seed": state.get("seed"), "training_batch_size": state.get("batch_size"),
               "test": evaluate(model, loader(test), args.device),
               "window_test": evaluate(model, loader(test, window=True), args.device)}
    print(json.dumps(results, indent=2))
    if args.action == "train":
        (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "test"])
    parser.add_argument("--dataset", choices=RAW_FILES, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path, help="Optional model file for test")
    args = parser.parse_args(argv)
    if args.action != "test" and args.checkpoint:
        parser.error("--checkpoint applies only to test")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())

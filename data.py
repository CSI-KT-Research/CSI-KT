"""Fold isolation, causal peer retrieval, SAQR statistics and sequence views."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from metadata import semantic_tokens


LENGTH = 200
MIN_LENGTH = 3


@dataclass
class History:
    uid: str
    fold: int
    tokens: torch.Tensor  # [question, concept, response, milliseconds, repeat] x time
    peer: torch.Tensor | None = None

    @property
    def group(self):
        return int(hashlib.sha1(self.uid.encode()).hexdigest()[:12], 16) % 5

    def __len__(self):
        return self.tokens.size(1)

    def usable(self):
        """Standard chunks exclude a final remainder shorter than three tokens."""
        tail = len(self) % LENGTH
        return len(self) - tail if tail < MIN_LENGTH else len(self)


def histories(path, test=False):
    students = []
    fields = ("questions", "concepts", "responses", "timestamps", "is_repeat")
    for row in pd.read_csv(path, dtype={"uid": str}).itertuples():
        values = [list(map(int, str(getattr(row, k)).split(","))) for k in fields]
        tokens = torch.tensor(values, dtype=torch.long)
        if tokens.size(1) < MIN_LENGTH or (tokens < 0).any() or (tokens[[2, 4]] > 1).any():
            raise ValueError(f"Invalid IDs, timestamps or binary data for student {row.uid}")
        if tokens[4, 0] != 0:
            raise ValueError("An original history cannot begin with a repeated KC")
        fold = -1 if test else int(row.fold)
        if not test and fold not in range(5):
            raise ValueError(f"Unknown training fold {fold}")
        students.append(History(row.uid, fold, tokens))
    if not students or len({h.uid for h in students}) != len(students):
        raise ValueError(f"Expected one history per student in {path}")
    return students


def _records(student):
    """Emit all KC siblings before updating either the KC or global history."""
    _, concepts, answers, _, repeats = student.tokens.tolist()
    # Prefix sums give constant-time split-half trends, including odd lengths.
    prefix = defaultdict(lambda: [0])
    correct = attempts = 0
    start = 0
    while start < len(student):
        end = start + 1
        while end < len(student) and repeats[end]:
            end += 1
        answer = answers[start]
        global_state = (correct + 1) / (attempts + 2)
        for pos in range(start, end):
            if answers[pos] != answer:
                raise ValueError("Inconsistent answers within one multi-KC question")
            kc = concepts[pos]
            sums = prefix[kc]
            n = len(sums) - 1
            local = (sums[-1] + 1) / (n + 2)
            half = n // 2
            trend = (sums[-1] - sums[half]) / (n - half) - sums[half] / half if half else 0.0
            key = (kc, int(math.log2(n + 1)), int(math.log2(attempts + 1)),
                   min(3, int(local * 4)), min(3, int(global_state * 4)))
            yield key, (local, global_state, trend, answer, 1)
        correct += answer
        attempts += 1
        for kc in set(concepts[start:end]):
            prefix[kc].append(prefix[kc][-1] + answer)
        start = end


class PeerLibrary:
    """Only training students contribute. Exclude the query UID group during training."""

    def __init__(self, train):
        self.uids = {h.uid for h in train}
        self.total = defaultdict(lambda: np.zeros(5))
        self.groups = [defaultdict(lambda: np.zeros(5)) for _ in range(5)]
        for student in train:
            group = self.groups[student.group]
            for key, stats in _records(student):
                self.total[key] += stats
                group[key] += stats

    def attach(self, students, training=False):
        for student in students:
            if (student.uid in self.uids) != training:
                raise ValueError("Peer library and query split have inconsistent student IDs")
            group = self.groups[student.group] if training else None
            features = np.zeros((len(student), 4), dtype=np.float32)
            for i, (key, _) in enumerate(_records(student)):
                stats = self.total.get(key)
                if stats is None:
                    continue
                if group is not None:
                    stats = stats - group[key]
                count = stats[-1]
                if count > 0:
                    features[i, :3] = stats[:3] / count
                    features[i, 3] = (stats[3] + 1) / (count + 2)
            student.peer = torch.from_numpy(features)


def configure_saqr(model, root, dataset, mapping, students, fold):
    """Static KC signatures use train_valid. Support uses train folds only."""
    size = len(mapping["questions"]) + 1
    counts = torch.zeros(size, dtype=torch.long)
    signatures = [set() for _ in range(size)]
    for h in students:
        q, kc, _, _, repeat = h.tokens[:, :h.usable()]
        if h.fold != fold:
            attempts = q[repeat == 0]
            counts.index_add_(0, attempts, torch.ones_like(attempts))
        for item, concept in zip(q.tolist(), kc.tolist()):
            signatures[item].add(concept)
    ids = torch.zeros(size, mapping["max_concepts"], dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for item, values in enumerate(signatures):
        if len(values) > ids.size(1):
            raise ValueError(f"Too many concepts for item {item}")
        if values:
            ids[item, :len(values)] = torch.tensor(sorted(values))
            mask[item, :len(values)] = True
    tokens, active = semantic_tokens(root, dataset, mapping["questions"])
    model.saqr.configure(counts, ids, mask, tokens, active)


class Sequences(Dataset):
    """Slice original histories lazily so overlapping windows share peer features."""

    def __init__(self, students, window=False):
        self.students = students
        self.window = window
        self.indices = []
        for i, student in enumerate(students):
            if window:
                starts = range(max(1, len(student) - LENGTH + 1))
            else:
                starts = range(0, student.usable(), LENGTH)
            self.indices.extend((i, start) for start in starts)
        if not self.indices:
            raise ValueError("No eligible sequences for this split")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, start = self.indices[index]
        student = self.students[i]
        end = min(start + LENGTH, len(student))
        n = end - start
        tokens = torch.zeros(4, LENGTH, dtype=torch.long)
        peers = torch.zeros(LENGTH, 4)
        tokens[:, :n] = student.tokens[:4, start:end]
        peers[:n] = student.peer[start:end]
        valid = torch.arange(LENGTH) < n
        selected = valid.clone()
        selected[:n - 1 if self.window and start else 1] = False
        return (*tokens, peers, valid, selected)

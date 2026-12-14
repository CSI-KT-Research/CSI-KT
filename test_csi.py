"""Small synthetic checks. Run with python -m unittest -v."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from data import History, PeerLibrary, Sequences, configure_saqr
from main import parse_args, run
from model import CSIKT, time_buckets


def make_raw(root, dataset, long=False):
    root.mkdir(parents=True)
    rows = []
    for uid in range(10):
        for i in range(205 if long and uid in (0, 1, 2) else 7):
            rows.append((uid, i % 13, (uid + i) % 2, f"2021-01-01 00:{i // 60:02}:{i % 60:02}.000"))
    data = pd.DataFrame(rows, columns=["UserId", "QuestionId", "IsCorrect", "DateAnswered"])
    if dataset == "nips_task34":
        meta = root / "metadata"
        meta.mkdir()
        data["AnswerId"] = data.index
        data.drop(columns="DateAnswered").to_csv(root / "train_task_3_4.csv", index=False)
        data[["AnswerId", "DateAnswered"]].to_csv(meta / "answer_metadata_task_3_4.csv", index=False)
        pd.DataFrame({"QuestionId": range(13), "SubjectId": [
            "[1, 2, 3]" if i % 3 == 0 else "[1, 3]" for i in range(13)
        ]}).to_csv(meta / "question_metadata_task_3_4.csv", index=False)
        pd.DataFrame({"SubjectId": [1, 2, 3], "Level": [2, 3, 3], "ParentId": [None, 1, 1],
                      "Name": ["Math", "Numbers", "Addition"]}).to_csv(meta / "subject_metadata.csv", index=False)
    else:
        algebra = dataset == "algebra2005"
        kc = "KC(Default)" if algebra else "KC(SubSkills)"
        name = "algebra_2005_2006_train.txt" if algebra else "bridge_to_algebra_2006_2007_train.txt"
        pd.DataFrame({
            "Anon Student Id": data.UserId.map(lambda i: f"student{i}"),
            "Problem Name": "Example_1", "Problem Hierarchy": "Unit 5, Section 2",
            "Step Name": data.QuestionId.map(lambda q: f"x + {q}"),
            kc: data.QuestionId.map(lambda q: "A~~B" if q % 3 == 0 else "B"),
            "First Transaction Time": data.DateAnswered, "Correct First Attempt": data.IsCorrect,
        }).to_csv(root / name, sep="\t", index=False)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_time(self):
        kc = torch.tensor([[0, 1, 0, 0]])
        times = 1700000000000 + torch.tensor([[0, 1000, 3000, 3000]])
        buckets = time_buckets(kc, times, torch.ones_like(kc, dtype=torch.bool))
        self.assertEqual([b[0].tolist() for b in buckets], [[0, 0, 3, 1], [0, 2, 3, 1], [0, 0, 1, 1]])

    def test_peer_isolation(self):
        tokens = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 1, 0], [100, 100, 200], [0, 1, 0]])
        a = History("0", 1, tokens)
        b = History("1", 0, tokens)
        library = PeerLibrary([a])
        library.attach([a], training=True)
        self.assertFalse(a.peer.any())
        library.attach([b])
        torch.testing.assert_close(b.peer[:, 3], torch.tensor([2/3, 2/3, 1/3]))
        with self.assertRaises(ValueError):
            library.attach([a])

    def test_views(self):
        student = History("0", 0, torch.zeros(5, 202, dtype=torch.long), torch.randn(202, 4))
        regular = Sequences([student])
        windows = Sequences([student], window=True)
        self.assertEqual(len(regular), 1)
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0][-1].sum(), 199)
        self.assertEqual(windows[2][-1].sum(), 1)
        torch.testing.assert_close(windows[2][4], student.peer[2:])

    def test_support_counts(self):
        # The last two tokens are discarded, one KC repeats, and a second
        # student belongs to validation. Only 199 training attempts remain.
        tokens = torch.zeros(5, 202, dtype=torch.long)
        tokens[4, 1] = 1
        tokens[1, 1] = 1
        held_out = tokens.clone()
        held_out[0] = 1
        students = [History("0", 1, tokens), History("1", 0, held_out)]
        model = CSIKT(2, 7, 2)
        mapping = {"questions": dict(enumerate(range(7))), "max_concepts": 2}
        structural = torch.ones(8, 16, dtype=torch.long)
        with patch("data.semantic_tokens", return_value=(structural, structural.bool())):
            configure_saqr(model, None, None, mapping, students, fold=0)
        self.assertEqual(model.saqr.support_count.tolist(), [199] + [0] * 7)
        self.assertEqual(model.saqr.item_kc_ids[0].tolist(), [0, 1])

    def test_saqr_and_causality(self):
        model = CSIKT(2, 7, 1).eval()
        ids = torch.zeros(8, 1, dtype=torch.long)
        tokens = torch.ones(8, 16, dtype=torch.long)
        model.saqr.configure(torch.arange(8), ids, ids == 0, tokens, tokens > 0)
        torch.testing.assert_close(model.saqr.support_confidence, torch.arange(8).log1p() / torch.tensor(8.).log())
        q = torch.arange(6).view(1, -1)
        r = q % 2
        args = (q * 1000, torch.randn(1, 6, 4), q >= 0)
        first, _ = model(q, q % 2, r, *args)
        r[:, 3:] = 1 - r[:, 3:]
        second, _ = model(q, q % 2, r, *args)
        torch.testing.assert_close(first[:, :4], second[:, :4])

    def test_end_to_end(self):
        with TemporaryDirectory() as tmp:
            for dataset in ("algebra2005", "bridge2algebra2006", "nips_task34"):
                with self.subTest(dataset=dataset):
                    make_raw(Path(tmp) / dataset, dataset)
                    args = ["--data", tmp, "--dataset", dataset, "--epochs", "1",
                            "--device", "cpu", "--output", str(Path(tmp) / "out")]
                    run(parse_args(["prepare", *args]))
                    result = run(parse_args(["train", *args]))
                    self.assertEqual(result, run(parse_args(["test", *args])))
                    self.assertEqual(result["epoch"], 1)


if __name__ == "__main__":
    unittest.main()

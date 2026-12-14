"""Prepare original student histories for the three CSI-KT datasets."""

import ast
from datetime import datetime, timezone
import json

import pandas as pd

from metadata import RAW_FILES, clean


def _millis(value):
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _algebra(path, kc):
    data = pd.read_table(path, low_memory=False)
    data = data.dropna(subset=["Anon Student Id", kc, "First Transaction Time", "Correct First Attempt"])
    data = data[data["Correct First Attempt"].isin([0, 1])]
    return pd.DataFrame({
        "uid": data["Anon Student Id"],
        "questions": data["Problem Name"].map(clean) + "----" + data["Step Name"].map(clean),
        "concepts": data[kc].map(lambda x: clean(x).split("~~")),
        "responses": data["Correct First Attempt"].astype(int),
        "timestamps": data["First Transaction Time"].map(_millis),
    })


def _nips(path):
    meta = path.parent / "metadata"
    answers = pd.read_csv(meta / "answer_metadata_task_3_4.csv")
    questions = pd.read_csv(meta / "question_metadata_task_3_4.csv")
    subjects = pd.read_csv(meta / "subject_metadata.csv")
    level3 = set(subjects.loc[subjects["Level"] == 3, "SubjectId"])
    questions["concepts"] = questions["SubjectId"].map(
        lambda x: [str(i) for i in set(ast.literal_eval(x)) & level3]
    )
    data = pd.read_csv(path).merge(answers[["AnswerId", "DateAnswered"]], how="left")
    data = data.merge(questions[["QuestionId", "concepts"]], how="left")
    data = data.dropna(subset=["UserId", "DateAnswered", "concepts", "IsCorrect", "QuestionId"])
    return pd.DataFrame({
        "uid": data["UserId"],
        "questions": data["QuestionId"].astype(str),
        "concepts": data["concepts"].map(lambda x: x or [""]),
        "responses": data["IsCorrect"].astype(int),
        "timestamps": data["DateAnswered"].map(_millis),
    })


def prepare(root, dataset):
    """Replicate the student split and KC expansion without intermediate text files."""
    targets = [root / name for name in ("train_valid.csv", "test.csv", "keyid2idx.json")]
    if any(p.exists() for p in targets):
        raise FileExistsError("Prepared files exist. Use them directly or prepare in a fresh data directory.")
    path = root / RAW_FILES[dataset]
    if dataset == "nips_task34":
        data = _nips(path)
    else:
        kc = "KC(Default)" if dataset == "algebra2005" else "KC(SubSkills)"
        data = _algebra(path, kc)

    questions, concepts = {}, {}
    rows = []
    width = 1
    for _, group in data.groupby("uid", sort=False):
        if len(group) < 3 or not group["responses"].isin([0, 1]).all():
            continue
        row = {k: [] for k in ("questions", "concepts", "responses", "timestamps", "is_repeat")}
        for item in group.sort_values("timestamps", kind="stable").itertuples():
            qid = questions.setdefault(item.questions, len(questions))
            width = max(width, len(item.concepts))
            for j, name in enumerate(item.concepts):
                cid = concepts.setdefault(name, len(concepts))
                for k, v in zip(row, (qid, cid, item.responses, item.timestamps, int(j > 0))):
                    row[k].append(str(v))
        rows.append({"uid": len(rows), **{k: ",".join(values) for k, values in row.items()}})
    if len(rows) < 6:
        raise ValueError("At least six eligible students are required for five folds and testing")

    histories = pd.DataFrame(rows).sample(frac=1, random_state=1024)
    n_test = len(rows) // 5
    train = histories.iloc[:-n_test].sample(frac=1, random_state=1024)
    test = histories.iloc[-n_test:].copy()
    size, extra = divmod(len(train), 5)
    train["fold"] = [i for i in range(5) for _ in range(size + int(i < extra))]
    test["fold"] = -1
    train.to_csv(targets[0], index=False)
    test.to_csv(targets[1], index=False)
    mapping = {"questions": questions, "concepts": concepts, "max_concepts": width}
    targets[2].write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(train)} train/validation students and {len(test)} test students.")

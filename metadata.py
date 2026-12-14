"""Response-free question metadata used by SAQR."""

import ast
import hashlib
import re

import pandas as pd
import torch


RAW_FILES = {
    "algebra2005": "algebra_2005_2006_train.txt",
    "bridge2algebra2006": "bridge_to_algebra_2006_2007_train.txt",
    "nips_task34": "train_task_3_4.csv",
}


def clean(text):
    return str(text).replace("_", "####").replace(",", "@@@@")


def _normalize_step_structure(text):
    """Keep operators and replace numbers and single-letter variables with placeholders."""
    text = str(text).strip().lower()
    # Multi-character operators must be matched before single-character ones.
    toks = re.findall(
        r"<=|>=|!=|==|\d+(?:\.\d+)?|[a-z_]+|[+\-*/^=(){}\[\],.:;]|\S",
        text,
    )
    out = []
    for tok in toks:
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            out.append("<NUM>")
        elif re.fullmatch(r"[a-z]", tok):
            out.append("<VAR>")
        else:
            out.append(tok)
    return " ".join(out)


def _stable_hash_bucket(token, num_buckets):
    if not token:
        return 0
    digest = hashlib.blake2b(str(token).encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="little", signed=False)
    return 1 + (value % int(num_buckets))


def _parse_problem_hierarchy(text):
    text = str(text)
    unit = ""
    section = ""
    m = re.search(r"Unit\s+([^,]+)", text)
    if m:
        unit = m.group(1).strip()
    m = re.search(r"Section\s+([^,]+)", text)
    if m:
        section = m.group(1).strip()
    return unit, section


def _normalize_subject_name(text):
    text = str(text).strip().lower()
    return re.sub(r"\s+", " ", text)


def _parse_subject_id_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        vals = list(value)
    else:
        raw = str(value).strip()
        if not raw or raw.lower() == "nan":
            return []
        try:
            parsed = ast.literal_eval(raw)
            vals = list(parsed) if isinstance(parsed, (list, tuple, set)) else [parsed]
        except (ValueError, SyntaxError):
            raw = raw.strip("[]")
            vals = [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]
    out = []
    for x in vals:
        try:
            out.append(int(float(x)))
        except (ValueError, TypeError, OverflowError):
            continue
    return sorted(set(out))


def _bucket_int(value, edges):
    value = int(value)
    for idx, edge in enumerate(edges):
        if value <= int(edge):
            return idx
    return len(edges)


def _subjects(data_dir, qmap):
    n_items = len(qmap) + 1
    qmeta_path = data_dir / "metadata" / "question_metadata_task_3_4.csv"
    smeta_path = data_dir / "metadata" / "subject_metadata.csv"
    qdf = pd.read_csv(qmeta_path)
    sdf = pd.read_csv(smeta_path)
    required_q = {"QuestionId", "SubjectId"}
    required_s = {"SubjectId", "Level"}
    if not required_q.issubset(qdf.columns):
        raise ValueError(f"NIPS question metadata missing columns: {required_q - set(qdf.columns)}")
    if not required_s.issubset(sdf.columns):
        raise ValueError(f"NIPS subject metadata missing columns: {required_s - set(sdf.columns)}")

    sid_to_name = {}
    sid_to_level = {}
    sid_to_parent = {}
    for _, row in sdf.iterrows():
        try:
            sid = int(float(row["SubjectId"]))
        except (ValueError, TypeError, OverflowError):
            continue
        sid_to_level[sid] = int(row["Level"]) if pd.notna(row["Level"]) else 0
        if "Name" in sdf.columns and pd.notna(row.get("Name")):
            sid_to_name[sid] = _normalize_subject_name(row.get("Name"))
        else:
            sid_to_name[sid] = ""
        parent = row.get("ParentId") if "ParentId" in sdf.columns else None
        try:
            if pd.notna(parent):
                sid_to_parent[sid] = int(float(parent))
        except (ValueError, TypeError, OverflowError):
            pass

    def ancestors(sid):
        chain = []
        seen = set()
        cur = sid
        while cur in sid_to_parent and cur not in seen and len(chain) < 8:
            seen.add(cur)
            cur = sid_to_parent[cur]
            chain.append(cur)
        return chain

    def qid_for(raw):
        candidates = [str(raw)]
        try:
            candidates.extend([str(int(float(raw))), str(float(raw))])
        except (ValueError, TypeError, OverflowError):
            pass
        for key in candidates:
            if key in qmap:
                return int(qmap[key])
        return None

    for _, row in qdf.iterrows():
        qid = qid_for(row["QuestionId"])
        if qid is None or qid < 0 or qid >= n_items:
            continue
        subject_ids = _parse_subject_id_list(row["SubjectId"])
        if not subject_ids:
            continue

        levels = {sid: sid_to_level.get(sid, 0) for sid in subject_ids}
        max_level = max(levels.values()) if levels else 0
        deepest = [sid for sid in subject_ids if levels.get(sid, 0) == max_level]

        semantic_features = []
        for sid in subject_ids:
            lev = sid_to_level.get(sid, 0)
            semantic_features.append(f"SUBJECT_ID={sid}")
            semantic_features.append(f"SUBJECT_L{lev}={sid}")
            name = sid_to_name.get(sid, "")
            if name:
                semantic_features.append(f"SUBJECT_NAME={name}")
        for sid in deepest:
            chain = [sid] + ancestors(sid)
            semantic_features.append("SUBJECT_PATH=" + ">".join(map(str, chain[:5])))
        semantic_features.append("SUBJECT_SET=" + "|".join(map(str, subject_ids[:8])))
        semantic_features.append(
            f"SUBJECT_COUNT_B={_bucket_int(len(subject_ids), [1, 2, 3, 5])}"
        )
        yield qid, semantic_features


def _steps(raw_path, qmap):
    mapped = set()
    for chunk in pd.read_table(
        raw_path,
        encoding="utf-8",
        low_memory=False,
        usecols=["Problem Hierarchy", "Problem Name", "Step Name"],
        chunksize=200000,
    ):
        p_clean = chunk["Problem Name"].astype(str).map(clean)
        s_clean = chunk["Step Name"].astype(str).map(clean)
        qkeys = p_clean + "----" + s_clean
        qids = qkeys.map(qmap)
        valid = qids.notna()
        if not valid.any():
            continue

        for hierarchy, step_raw, prob_key, qid in zip(
            chunk.loc[valid, "Problem Hierarchy"].astype(str).tolist(),
            chunk.loc[valid, "Step Name"].astype(str).tolist(),
            p_clean[valid].tolist(),
            qids[valid].astype(int).tolist(),
        ):
            if qid in mapped:
                continue
            mapped.add(qid)
            unit, section = _parse_problem_hierarchy(hierarchy)
            template = _normalize_step_structure(step_raw)
            pattern_tokens = template.split()
            features = [
                f"UNIT={unit}" if unit else "",
                f"SECTION={section}" if section else "",
                f"PROBLEM={prob_key}" if prob_key else "",
                f"TEMPLATE={template}" if template else "",
                f"SECTION_PROBLEM={section}|{prob_key}" if section and prob_key else "",
            ]
            features.extend(f"STEP_TOKEN={t}" for t in pattern_tokens[:6])
            features.extend(
                f"STEP_BIGRAM={a}|{b}"
                for a, b in zip(pattern_tokens[:6], pattern_tokens[1:7])
            )
            yield qid, features


def semantic_tokens(root, dataset, qmap):
    """Hash up to 16 unique structural tokens per item. Row zero of the hash table is padding."""
    rows = (_subjects(root, qmap) if dataset == "nips_task34"
            else _steps(root / RAW_FILES[dataset], qmap))
    tokens = torch.zeros(len(qmap) + 1, 16, dtype=torch.long)
    seen = set()
    for qid, features in rows:
        if qid in seen:
            continue
        seen.add(qid)
        ids = list(dict.fromkeys(_stable_hash_bucket(f, 4096) for f in features if f))[:16]
        tokens[qid, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    if not seen:
        raise ValueError("No structural metadata matched the question mapping")
    return tokens, tokens.ne(0)

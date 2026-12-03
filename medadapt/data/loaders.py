"""Loaders for real patient-message datasets.

These datasets are NOT bundled. Download them yourself under their own terms and
point the loaders at the files.

* PMR-Bench (Gatto et al., 2026, arXiv:2601.13178) - patient messages with ordinal
  urgency levels (1 = most urgent ... 6 = least) and pairwise "which is more urgent"
  test pairs. No routing-category labels, so it is used to evaluate urgency and
  escalation, not routing.
* Johns Hopkins / other portal-message corpora - usually a CSV with a message
  column plus a category and/or urgency column. ``load_tabular`` takes a column
  mapping and a label map to this project's categories.

Formats accepted: .csv, .tsv, .json, .jsonl, .parquet, or a directory of them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from ..schemas import Category, Example

TEXT_COLS = ["message", "text", "patient_message", "content", "body", "msg", "query", "post"]
URGENCY_COLS = ["urgency_level", "urgency", "level", "urgency_label", "label", "score"]
PAIR_A = ["message_a", "text_a", "msg_a", "message1", "text1", "a"]
PAIR_B = ["message_b", "text_b", "msg_b", "message2", "text2", "b"]
PAIR_LABEL = ["more_urgent", "label", "winner", "preferred", "y"]


def _read(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suf == ".jsonl":
        return pd.read_json(path, lines=True)
    if suf == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("data", "messages", "items", "rows", "test", "train"):
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    break
        return pd.DataFrame(data)
    if suf == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"unsupported file type: {path}")


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in
                      (".csv", ".tsv", ".json", ".jsonl", ".parquet"))
    return [path]


def _pick(df: pd.DataFrame, candidates: list[str], explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        if explicit not in df.columns:
            raise KeyError(f"column '{explicit}' not in {list(df.columns)}")
        return explicit
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


@dataclass
class UrgencyPair:
    a: str
    b: str
    a_more_urgent: bool
    difficulty: str = ""


@dataclass
class PMRBench:
    messages: list[Example]
    pairs: list[UrgencyPair]


def load_pmr_bench(path: str | Path, escalate_levels: Iterable[int] = (1,),
                   text_col: str | None = None, urgency_col: str | None = None,
                   split: str = "pmr",
                   a_values: Iterable[str] = ("a", "first", "message_a", "text_a", "0", "0.0"),
                   b_values: Iterable[str] = ("b", "second", "message_b", "text_b", "1", "1.0"),
                   ) -> PMRBench:
    """Load PMR-Bench messages and/or test pairs from a file or directory.

    Files with two message columns are treated as pair files; files with one message
    column and an urgency column are treated as message files. For pair files, the
    label column says which message is more urgent; by default 'a'/'0' means the first
    one. Check the released files and override ``a_values``/``b_values`` if they differ.
    """
    esc = set(escalate_levels)
    a_values, b_values = {v.lower() for v in a_values}, {v.lower() for v in b_values}
    messages: list[Example] = []
    pairs: list[UrgencyPair] = []
    seen: set[str] = set()
    for f in _files(Path(path)):
        df = _read(f)
        a, b = _pick(df, PAIR_A), _pick(df, PAIR_B)
        if a and b:
            lab = _pick(df, PAIR_LABEL)
            if not lab:
                continue
            diff = _pick(df, ["difficulty", "tier"])
            for _, r in df.iterrows():
                s = str(r[lab]).strip().lower()
                if s in a_values:
                    a_wins = True
                elif s in b_values:
                    a_wins = False
                else:
                    continue
                pairs.append(UrgencyPair(str(r[a]), str(r[b]), a_wins, str(r[diff]) if diff else ""))
            continue
        t = _pick(df, TEXT_COLS, text_col)
        u = _pick(df, URGENCY_COLS, urgency_col)
        if not t:
            continue
        for i, r in df.iterrows():
            text = str(r[t]).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            lvl = None
            if u is not None and pd.notna(r[u]):
                try:
                    lvl = int(float(r[u]))
                except ValueError:
                    lvl = None
            messages.append(Example(id=f"{split}-{len(messages):05d}", text=text, category=None,
                                    escalate=(lvl in esc) if lvl is not None else None,
                                    urgency_level=lvl if lvl and 1 <= lvl <= 6 else None,
                                    source=f"pmr-bench:{f.name}", split=split))
    return PMRBench(messages, pairs)


def load_tabular(path: str | Path, text_col: str | None = None, category_col: str | None = None,
                 urgency_col: str | None = None, label_map: dict[str, str] | None = None,
                 escalate_values: Iterable[str] = (), urgency_map: dict[str, int] | None = None,
                 source: str = "external", split: str = "external", limit: int | None = None) -> list[Example]:
    """Generic loader for portal-message corpora (e.g. the Johns Hopkins medication-message set).

    ``label_map`` maps the dataset's own labels to this project's category values, e.g.
    ``{"refill": "medication_review_queue", "side_effect": "clinical_medication_review"}``.
    Labels missing from the map become ``None`` (the example is then used for urgency only).
    """
    label_map = {str(k).lower(): v for k, v in (label_map or {}).items()}
    esc = {str(v).lower() for v in escalate_values}
    out: list[Example] = []
    for f in _files(Path(path)):
        df = _read(f)
        t = _pick(df, TEXT_COLS, text_col)
        if not t:
            raise KeyError(f"{f.name}: no message column found; pass text_col")
        c = _pick(df, ["category", "class", "intent", "label"], category_col) if category_col or label_map else None
        u = _pick(df, URGENCY_COLS, urgency_col) if urgency_col else None
        for _, r in df.iterrows():
            text = str(r[t]).strip()
            if not text:
                continue
            cat = None
            raw_label = str(r[c]).strip().lower() if c is not None and pd.notna(r[c]) else ""
            if raw_label and raw_label in label_map:
                cat = Category(label_map[raw_label])
            lvl = None
            if u is not None and pd.notna(r[u]):
                raw_u = str(r[u]).strip().lower()
                if urgency_map and raw_u in urgency_map:
                    lvl = urgency_map[raw_u]
                else:
                    try:
                        lvl = int(float(raw_u))
                    except ValueError:
                        lvl = None
            escalate = None
            if cat is not None:
                escalate = cat == Category.ESCALATE
            if esc and (raw_label in esc or (u is not None and str(r[u]).strip().lower() in esc)):
                escalate = True
            out.append(Example(id=f"{split}-{len(out):05d}", text=text, category=cat, escalate=escalate,
                               urgency_level=lvl if lvl and 1 <= lvl <= 6 else None,
                               source=f"{source}:{f.name}", split=split))
            if limit and len(out) >= limit:
                return out
    return out

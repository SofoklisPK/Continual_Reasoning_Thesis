"""Disk-streamed puzzle evaluation diagnostics (bounded RAM).

Per-sample rows are written as JSON Lines (one object per line, flushed per batch).
Aggregate summaries use O(1) scalar accumulators only — no in-memory lists of
all examples.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union


@dataclass
class PuzzleDiagAccumulator:
    """Running stats for one eval pass (fixed memory)."""

    n: int = 0
    label_sum: float = 0.0
    pred_sum: float = 0.0
    score_sum: float = 0.0
    lower_sum: float = 0.0
    upper_sum: float = 0.0
    width_sum: float = 0.0
    # confusion[true_label][pred] for binary puzzle
    confusion: List[List[int]] = field(default_factory=lambda: [[0, 0], [0, 0]])
    grounder_pred_sum: float = 0.0
    grounder_n: int = 0
    # confusion_g[true][pred] when grounder preds exist
    confusion_g: List[List[int]] = field(default_factory=lambda: [[0, 0], [0, 0]])

    def update_batch(
        self,
        labels: Any,
        pred_reasoner: Any,
        score: Any,
        lower: Any,
        upper: Any,
        pred_grounder: Optional[Any] = None,
    ) -> None:
        import numpy as np

        lab = np.asarray(labels).reshape(-1).astype(np.int64)
        pr = np.asarray(pred_reasoner).reshape(-1).astype(np.int64)
        sc = np.asarray(score).reshape(-1).astype(np.float64)
        lo = np.asarray(lower).reshape(-1).astype(np.float64)
        hi = np.asarray(upper).reshape(-1).astype(np.float64)
        w = hi - lo
        bn = lab.shape[0]
        self.n += bn
        self.label_sum += float(lab.sum())
        self.pred_sum += float(pr.sum())
        self.score_sum += float(sc.sum())
        self.lower_sum += float(lo.sum())
        self.upper_sum += float(hi.sum())
        self.width_sum += float(w.sum())
        for i in range(bn):
            t = int(lab[i])
            p = int(pr[i])
            if 0 <= t <= 1 and 0 <= p <= 1:
                self.confusion[t][p] += 1
        if pred_grounder is not None:
            pg = np.asarray(pred_grounder).reshape(-1).astype(np.int64)
            self.grounder_n += bn
            self.grounder_pred_sum += float(pg.sum())
            for i in range(bn):
                t = int(lab[i])
                p = int(pg[i])
                if 0 <= t <= 1 and 0 <= p <= 1:
                    self.confusion_g[t][p] += 1

    def to_dict(self) -> Dict[str, Any]:
        n = max(self.n, 1)
        out: Dict[str, Any] = {
            "n": self.n,
            "label_mean": self.label_sum / n,
            "pred_reasoner_mean": self.pred_sum / n,
            "score_mean": self.score_sum / n,
            "lower_mean": self.lower_sum / n,
            "upper_mean": self.upper_sum / n,
            "width_mean": self.width_sum / n,
            "confusion_reasoner": self.confusion,
        }
        if self.grounder_n > 0:
            gn = max(self.grounder_n, 1)
            out["pred_grounder_mean"] = self.grounder_pred_sum / gn
            out["confusion_grounder"] = self.confusion_g
        return out


def write_puzzle_diag_summary(path: Union[str, Path], payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def append_puzzle_jsonl_batch(
    fp: TextIO,
    rows: List[Dict[str, Any]],
    *,
    flush: bool = True,
) -> None:
    for row in rows:
        fp.write(json.dumps(row, sort_keys=True))
        fp.write("\n")
    if flush:
        fp.flush()

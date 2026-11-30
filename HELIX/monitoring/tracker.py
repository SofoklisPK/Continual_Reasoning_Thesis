"""WandB monitoring and convergence detection for HELIX training.

Logs ALL available labels at ALL stages for evaluation:
- Digit accuracy (per-class and aggregate)
- Row/col/box violation accuracy
- Puzzle classification accuracy
- Per-constraint Reasoner bounds and interval widths
- Shortcut predictions vs. Reasoner targets
- Convergence metrics

Optional on-disk benchmark bundle (``HELIXConfig.benchmark_log_dir``):
``manifest.json``, append-only ``metrics.jsonl`` (train + eval rows), ``summary.json``.
When benchmark logging is on, in-memory history is capped per metric (see
``benchmark_max_history_per_key``) so long runs do not grow RAM without bound;
full time series stay in ``metrics.jsonl``.
"""

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    # Temporarily remove '' / '.' from sys.path so the local wandb/ artifact
    # directory (which Python 3 treats as a namespace package) cannot shadow
    # the installed wandb package.
    import sys as _sys
    _shadowing = [p for p in _sys.path if p in ("", ".")]
    for _p in _shadowing:
        _sys.path.remove(_p)
    try:
        import wandb
        if not hasattr(wandb, "init"):
            raise ImportError("wandb namespace package detected (no init attr)")
        WANDB_AVAILABLE = True
    finally:
        for _p in _shadowing:
            if _p not in _sys.path:
                _sys.path.insert(0, _p)
    del _sys, _shadowing
except ImportError:
    WANDB_AVAILABLE = False

from HELIX.config import HELIXConfig
from HELIX.data.dataset import resolve_visudo_data_dir


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _config_to_jsonable(cfg: HELIXConfig) -> Dict[str, Any]:
    return _jsonify(asdict(cfg))


class Tracker:
    """Tracks metrics, logs to WandB, and detects convergence."""

    def __init__(self, config: HELIXConfig):
        self.config = config
        self.history: Dict[str, List[float]] = defaultdict(list)
        self.global_step = 0
        self._wandb_run = None
        self._current_cycle = 0
        self.benchmark_run_path: Optional[str] = None
        self._jsonl_fp = None
        self._history_cap: Optional[int] = self._resolve_history_cap()

        if config.benchmark_log_dir:
            self._setup_benchmark_log()

        if config.use_wandb and WANDB_AVAILABLE:
            run_name = config.run_name or None
            self._wandb_run = wandb.init(
                project=config.project_name,
                name=run_name,
                config={
                    "puzzle_size": config.puzzle_size,
                    "num_digits": config.num_digits,
                    "learning_rate": config.learning_rate,
                    "reasoner_lr": config.reasoner_lr,
                    "batch_size": config.batch_size,
                    "max_epochs_per_stage": config.max_epochs_per_stage,
                    "convergence_window": config.convergence_window,
                    "convergence_threshold": config.convergence_threshold,
                    "num_cycles": config.num_cycles,
                    "alpha": config.alpha,
                    "beta": config.beta,
                    "pmean_p": config.pmean_p,
                    "bidir_max_iterations": config.bidir_max_iterations,
                    "bidir_convergence_eps": config.bidir_convergence_eps,
                    "bootstrap_fraction": config.data_policy.bootstrap_fraction,
                    "skip_stage5": config.skip_stage5,
                    "stage5_teacher": config.stage5_teacher,
                    "puzzle_aggregate": config.puzzle_aggregate,
                    "cell_or": config.cell_or,
                    "coupling_confidence_gating": config.coupling_confidence_gating,
                    "coupling_gate_sharpness": config.coupling_gate_sharpness,
                    "digit_network_arch": config.digit_network_arch,
                    "puzzle_head_arch": config.puzzle_head_arch,
                    "shortcut_head_arch": config.shortcut_head_arch,
                    "grounder_shared_backbone": config.grounder_shared_backbone,
                },
            )

    def _resolve_history_cap(self) -> Optional[int]:
        """None = no trimming; int = keep at most this many values per history key."""
        if not self.config.benchmark_log_dir:
            if self.config.benchmark_max_history_per_key > 0:
                return self.config.benchmark_max_history_per_key
            return None
        if self.config.benchmark_max_history_per_key < 0:
            return None
        if self.config.benchmark_max_history_per_key > 0:
            return self.config.benchmark_max_history_per_key
        return max(2 * self.config.convergence_window + 5, 64)

    def _trim_history_key(self, key: str) -> None:
        if self._history_cap is None:
            return
        lst = self.history[key]
        if len(lst) > self._history_cap:
            self.history[key] = lst[-self._history_cap :]

    def _setup_benchmark_log(self) -> None:
        base = Path(self.config.benchmark_log_dir)
        base.mkdir(parents=True, exist_ok=True)
        slug = (self.config.run_name or "run").strip() or "run"
        for c in '<>:"/\\|?*':
            slug = slug.replace(c, "_")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = base / f"{stamp}_{slug}"
        run_dir.mkdir(parents=False, exist_ok=False)
        self.benchmark_run_path = str(run_dir.resolve())
        jsonl_path = run_dir / "metrics.jsonl"
        self._jsonl_fp = open(jsonl_path, "a", encoding="utf-8")

        manifest: Dict[str, Any] = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": self.config.run_name or None,
            "config": _config_to_jsonable(self.config),
            "visudo_resolved_search_root": resolve_visudo_data_dir(
                self.config.data_dir, self.config.visudo_relative_root
            ),
            "python": sys.version.split()[0],
            "benchmark_history_cap_per_key": self._history_cap,
            "benchmark_include_history_in_summary": self.config.benchmark_include_history_in_summary,
        }
        _pmc = (self.config.visudo_split_path_must_contain or "").strip()
        if _pmc:
            manifest["visudo_split_path_must_contain"] = _pmc
        try:
            import torch

            manifest["torch"] = torch.__version__
        except ImportError:
            pass
        repo_root = Path(__file__).resolve().parents[2]
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=repo_root,
            )
            if out.returncode == 0:
                manifest["git_commit"] = out.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

        (run_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    def _append_benchmark(self, record: Dict[str, Any]) -> None:
        if self._jsonl_fp is None:
            return
        record["ts_utc"] = datetime.now(timezone.utc).isoformat()
        self._jsonl_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._jsonl_fp.flush()

    def set_cycle(self, cycle: int) -> None:
        self._current_cycle = cycle

    def log(
        self,
        metrics: Dict[str, float],
        stage: int,
        epoch: int,
        prefix: str = "",
    ) -> None:
        tagged = {}
        for k, v in metrics.items():
            key = f"stage{stage}/{prefix}{k}" if prefix else f"stage{stage}/{k}"
            tagged[key] = v
            self.history[key].append(v)
            self._trim_history_key(key)

        tagged["stage"] = stage
        tagged["epoch"] = epoch
        tagged["cycle"] = self._current_cycle
        tagged["global_step"] = self.global_step
        self.global_step += 1

        if self._wandb_run is not None:
            wandb.log(tagged, step=self.global_step)

        self._append_benchmark(
            {
                "kind": "train",
                "global_step": tagged["global_step"],
                "cycle": self._current_cycle,
                "stage": stage,
                "epoch": epoch,
                "prefix": prefix or None,
                "metrics": {k: float(v) for k, v in metrics.items()},
            }
        )

    def log_eval(self, metrics: Dict[str, float], stage: int) -> None:
        tagged = {f"eval/stage{stage}/{k}": v for k, v in metrics.items()}
        tagged["cycle"] = self._current_cycle
        # Persist to history so patience-based and plateau convergence checks
        # can read eval metrics via is_converged("eval/<key>", stage=N).
        for k, v in metrics.items():
            key = f"stage{stage}/eval/{k}"
            self.history[key].append(v)
            self._trim_history_key(key)
        if self._wandb_run is not None:
            wandb.log(tagged, step=self.global_step)

        self._append_benchmark(
            {
                "kind": "eval",
                "global_step": self.global_step,
                "cycle": self._current_cycle,
                "stage": stage,
                "metrics": {k: float(v) for k, v in metrics.items()},
            }
        )

    def log_width_alarm(
        self,
        stage: int,
        epoch: int,
        details: Dict[str, Any],
    ) -> None:
        """Structured width-alarm row for metrics.jsonl / WandB (Stage 2 eval hook)."""
        payload = {
            "kind": "alarm",
            "alarm_type": "width",
            "global_step": self.global_step,
            "cycle": self._current_cycle,
            "stage": stage,
            "epoch": epoch,
            "details": _jsonify(details),
        }
        if self._wandb_run is not None:
            flat = {
                "width_alarm_fired": 1.0,
                "alarm_stage": float(stage),
                "alarm_epoch": float(epoch),
            }
            for k, v in details.items():
                if isinstance(v, (int, float)):
                    flat[f"width_alarm/{k}"] = float(v)
            wandb.log(flat, step=self.global_step)
        self._append_benchmark(payload)

    def log_reasoner_bounds(
        self,
        bounds: Dict[str, "torch.Tensor"],
        stage: int,
    ) -> None:
        """Log per-constraint bounds and interval widths."""
        tagged = {}
        for name, b in bounds.items():
            lo = b[:, 0].mean().item()
            hi = b[:, 1].mean().item()
            width = hi - lo
            tagged[f"bounds/stage{stage}/{name}_lower"] = lo
            tagged[f"bounds/stage{stage}/{name}_upper"] = hi
            tagged[f"bounds/stage{stage}/{name}_width"] = width
        if self._wandb_run is not None:
            wandb.log(tagged, step=self.global_step)

    def is_converged(self, metric_key: str, stage: int) -> bool:
        """Check if metric differential over last windows < threshold."""
        full_key = f"stage{stage}/{metric_key}"
        vals = self.history.get(full_key, [])
        window = self.config.convergence_window
        if len(vals) < 2 * window:
            return False
        recent = np.mean(vals[-window:])
        previous = np.mean(vals[-2 * window : -window])
        diff = abs(recent - previous)
        return diff < self.config.convergence_threshold

    def get_last(self, metric_key: str, stage: int) -> Optional[float]:
        full_key = f"stage{stage}/{metric_key}"
        vals = self.history.get(full_key, [])
        return vals[-1] if vals else None

    def finish(
        self,
        final_eval: Optional[Dict[str, float]] = None,
        extra_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._jsonl_fp is not None and self.benchmark_run_path is not None:
            summary: Dict[str, Any] = {
                "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                "benchmark_run_path": self.benchmark_run_path,
                "final_eval": (
                    {k: float(v) for k, v in final_eval.items()} if final_eval else {}
                ),
                "total_global_steps": self.global_step,
                "benchmark_history_cap_per_key": self._history_cap,
                "full_time_series": "metrics.jsonl",
            }
            if extra_summary:
                summary.update(_jsonify(extra_summary))
            if self.config.benchmark_include_history_in_summary:
                summary["history"] = {
                    k: [float(x) for x in v] for k, v in self.history.items()
                }
            path = Path(self.benchmark_run_path) / "summary.json"
            path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            self._jsonl_fp.close()
            self._jsonl_fp = None

        if self._wandb_run is not None:
            wandb.finish()

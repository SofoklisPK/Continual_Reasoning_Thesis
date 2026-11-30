# -*- coding: utf-8 -*-
"""
G4 (paper gate, papers/paper4_outline.md): measure gradient conflict between
current-stage axioms and rehearsed axioms on bAbI Task 1, unary vs binary
predicate formulations.

Claim under test (the rehearsal reversal): under Task 1's shared binary
at(person, location) network, rehearsal amplifies gradient interference rather
than resolving it (naive beats every rehearsal mode); under modular unary
predicates rehearsal helps (+19.9pp held-out at the tuned config). The
hypothesised mechanism is gradient conflict in the shared parameter space.

Measurement: an instrumented train_stage that, at every epoch, splits the rules
dict returned by the trainer's own calculate_rules into current-stage rules and
rehearsed rules (the same recall draw the optimiser step then uses), computes
g_new = grad(1 - SatAgg(new)) and g_reh = grad(1 - SatAgg(recalled)) over the
stage's trainable parameters (zeros for parameters a side does not touch), and
records their cosine similarity and norms before performing the ORIGINAL
combined update. Exclusivity axioms stay in the combined objective only.
A recalled statement string identical to a current one merges in the rules dict
(original behaviour) and is counted as current.

Config: both formulations at the matched tuned hyperparameters (embedding
random-4, lr 0.1, weight decay 5e-4, 100 epochs/stage, one_per_stage,
early_stopping off for full-length curves; binary layer_sizes (8,1) = (2*emb,1)
per the original sweep convention).

Usage (from bAbI_dataset/Task1):
    python g4_gradient_conflict.py --formulation unary --recall exponential --stories 20
Output: g4_conflict_{formulation}_{recall}.json (records + per-stage aggregates)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bAbI_CR_trainer_unaryPredicates import bAbI_Trainer_unaryPredicates
from bAbI_CR_trainer_binaryPredicates import bAbI_Trainer_binaryPredicates


def _flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, params)])


class _InstrumentedMixin:
    """Replicates the original train_stage loop exactly, adding the gradient
    measurement. Param collection is delegated to _stage_params()."""

    def train_stage(self, new_kb_list, old_kb_list=None):
        import ltn
        params = self._stage_params()
        self.optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
        self._g4_stage += 1

        es_losses = []
        new_set = set(new_kb_list)
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            sat, rulez = self.calculate_rules(new_kb_list, old_kb_list)

            # split the SAME rules dict the step below uses
            reh_vals = [v for k, v in rulez.items() if "(" in k and k not in new_set]
            new_vals = [v for k, v in rulez.items() if k in new_set]
            if reh_vals and new_vals:
                sat_new = self.SatAgg(*new_vals)
                sat_reh = self.SatAgg(*reh_vals)
                g_new = _flat_grad(1.0 - sat_new, params)
                g_reh = _flat_grad(1.0 - sat_reh, params)
                nn_, nr_ = float(g_new.norm()), float(g_reh.norm())
                cos = float((g_new @ g_reh) / (g_new.norm() * g_reh.norm() + 1e-12))
                self._g4_records.append({
                    "story": self._g4_story, "stage": self._g4_stage, "epoch": epoch,
                    "cos": cos, "norm_new": nn_, "norm_reh": nr_,
                    "n_new": len(new_vals), "n_reh": len(reh_vals)})

            loss = 1.0 - sat
            loss.backward()
            self.optimizer.step()

            es_losses.append(loss.detach().cpu().numpy())
            if self.early_stopping:
                if len(es_losses) > 10:
                    if np.abs(loss.detach().cpu().numpy() - np.mean(es_losses[-10:])) < 0.01:
                        break
        return sat, rulez


class InstrumentedUnary(_InstrumentedMixin, bAbI_Trainer_unaryPredicates):
    def _stage_params(self):
        preds = [self.in_bathroom, self.in_hallway, self.in_office,
                 self.in_bedroom, self.in_garden, self.in_kitchen]
        params = [p for net in preds for p in net.parameters()]
        if self.emb_type == "random":
            params += [self.John.value, self.Mary.value, self.Daniel.value, self.Sandra.value]
        return params


class InstrumentedBinary(_InstrumentedMixin, bAbI_Trainer_binaryPredicates):
    def create_predicates(self):
        # The binary trainer's MLP never sets a device, while LTN places
        # constants on CUDA when available (the unary MLP moves itself to CUDA
        # explicitly). Mirror the unary treatment so the two formulations run
        # under the same conditions.
        super().create_predicates()
        if torch.cuda.is_available():
            self.at.model.to("cuda")

    def _stage_params(self):
        params = list(self.at.parameters())
        if self.emb_type == "random":
            params += [p.value for p in self.people.values()]
            params += [p.value for p in self.locations.values()]
        return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--formulation", choices=["unary", "binary"], required=True)
    parser.add_argument("--recall", default="exponential")
    parser.add_argument("--stories", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1715717511)
    args = parser.parse_args()

    common = {
        "embedding_size": 4,
        "embedding_type": "random",
        "seed": args.seed,
        "learning_rate": 0.1,
        "epochs_per_stage": 100,
        "weight_decay": 0.0005,
        "mode": "one_per_stage",
        "recall_mode": args.recall,
        "wandb_logging": False,
        "early_stopping": False,
        "wandb_project_name": "none",
    }
    if args.formulation == "unary":
        cfg = dict(common, layer_sizes=(4, 1),
                   datapath="Data/task_qa1_train_parsed_unaryPredicates.txt")
        trainer = InstrumentedUnary(cfg)
    else:
        cfg = dict(common, layer_sizes=(8, 1),
                   datapath="Data/task_qa1_train_parsed_binaryPredicates.txt")
        trainer = InstrumentedBinary(cfg)

    trainer._g4_records = []
    txt = open(cfg["datapath"]).read().splitlines(keepends=True)
    correct = total = 0
    for s in range(args.stories):
        trainer._g4_story = s
        trainer._g4_stage = -1
        story = "".join(txt[s * 15:(s + 1) * 15])
        corr, tot = trainer.train_story(story)
        correct += corr
        total += tot
        print(f"story {s}: {corr}/{tot} (records={len(trainer._g4_records)})", flush=True)

    recs = trainer._g4_records
    out = {"formulation": args.formulation, "recall": args.recall, "config": {
               k: v for k, v in cfg.items() if k not in ("wandb_logging", "wandb_project_name")},
           "stories": args.stories, "accuracy": correct / total, "records": recs}

    # per-stage aggregates
    from collections import defaultdict
    by_stage = defaultdict(list)
    for r in recs:
        by_stage[r["stage"]].append(r)
    agg = {}
    for stg, rs in sorted(by_stage.items()):
        cs = [r["cos"] for r in rs]
        agg[stg] = {"n": len(cs), "mean_cos": float(np.mean(cs)),
                    "frac_conflict": float(np.mean([c < 0 for c in cs])),
                    "mean_norm_ratio": float(np.mean([r["norm_reh"] / (r["norm_new"] + 1e-12) for r in rs]))}
    out["per_stage"] = agg
    all_cos = [r["cos"] for r in recs]
    out["overall"] = {"mean_cos": float(np.mean(all_cos)),
                      "frac_conflict": float(np.mean([c < 0 for c in all_cos])),
                      "n": len(all_cos)}
    print(json.dumps({"accuracy": out["accuracy"], "overall": out["overall"]}, indent=1))

    path = Path(__file__).resolve().parent / f"g4_conflict_{args.formulation}_{args.recall}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {path}", flush=True)


if __name__ == "__main__":
    main()

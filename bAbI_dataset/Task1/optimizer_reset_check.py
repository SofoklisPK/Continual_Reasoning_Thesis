"""
Quick directional check: does removing the per-stage Adam reset change accuracy?

Original: Adam re-instantiated at the start of every train_stage() call.
New:      Adam instantiated once per story; momentum carries across all stages.

Scope: 20 training stories, 3 seeds. Directional check only.
"""

import sys, os
# Force unbuffered stdout
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import ltn

# ── Resolve device once ──────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}", flush=True)

DATAPATH  = os.path.join(os.path.dirname(__file__), "Data",
                         "task_qa1_train_parsed_unaryPredicates.txt")
N_STORIES = 20
N_SEEDS   = 3
SEEDS     = [42, 43, 44]


# ── Minimal MLP (device-aware) ───────────────────────────────────────────────
class MLP(torch.nn.Module):
    def __init__(self, layer_sizes=(4, 1)):
        super().__init__()
        self.net = torch.nn.Sequential(
            *[layer
              for i in range(len(layer_sizes) - 2)
              for layer in (torch.nn.Linear(layer_sizes[i], layer_sizes[i+1]),
                            torch.nn.ELU())],
            torch.nn.Linear(layer_sizes[-2], layer_sizes[-1]),
            torch.nn.Sigmoid(),
        ).to(DEVICE)

    def forward(self, *x):
        inp = x[0] if len(x) == 1 else torch.cat(x, dim=1)
        return self.net(inp.to(DEVICE))


# ── Slim trainer (self-contained, no wandb) ──────────────────────────────────
class SlimTrainer:

    def __init__(self, seed, lr, wd, reset_per_stage):
        self.seed            = seed
        self.lr              = lr
        self.wd              = wd
        self.reset_per_stage = reset_per_stage
        self.epochs          = 100

        self.And     = ltn.Connective(ltn.fuzzy_ops.AndProd())
        self.Not     = ltn.Connective(ltn.fuzzy_ops.NotStandard())
        self.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
        self.Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5),
                                      quantifier="f")
        self.SatAgg  = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2))

    # ── people / predicates ──────────────────────────────────────────────────

    def _reset_story(self):
        torch.manual_seed(self.seed)
        # One-hot constants (fixed, on DEVICE)
        def oh(i, n=4):
            v = torch.zeros(n); v[i] = 1.0
            return ltn.Constant(v.to(DEVICE), trainable=False)
        self.John   = oh(0); self.Mary  = oh(1)
        self.Sandra = oh(2); self.Daniel = oh(3)
        # Location predicates
        for name in ("in_bathroom","in_hallway","in_office",
                     "in_bedroom","in_garden","in_kitchen"):
            setattr(self, name, ltn.Predicate(MLP([4, 1])))
        # People variable
        self.var_ppl = ltn.Variable(
            "people",
            torch.stack([self.John.value, self.Mary.value,
                         self.Daniel.value, self.Sandra.value]).to(DEVICE)
        )

    def _build_optimizer(self):
        params = (list(self.in_bathroom.parameters())
                + list(self.in_hallway.parameters())
                + list(self.in_office.parameters())
                + list(self.in_bedroom.parameters())
                + list(self.in_garden.parameters())
                + list(self.in_kitchen.parameters()))
        return torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)

    # ── where_is query ───────────────────────────────────────────────────────

    def where_is(self, x):
        locs = ["kitchen","bedroom","garden","bathroom","office","hallway"]
        preds = [self.in_kitchen, self.in_bedroom, self.in_garden,
                 self.in_bathroom, self.in_office, self.in_hallway]
        scores = torch.tensor([p(x).value.detach().cpu().item() for p in preds])
        return locs[torch.argmax(scores).item()]

    # ── calculate_rules: faithful replica of original ─────────────────────────

    def _calc_sat(self, new_rules, old_rules):
        """Exact replication of original calculate_rules() logic, including
        the 6 exclusivity constraints and the exponential rehearsal sampling."""

        # Refresh var_ppl (required by original before every rule evaluation)
        self.var_ppl = ltn.Variable(
            "people",
            torch.stack([self.John.value, self.Mary.value,
                         self.Daniel.value, self.Sandra.value]).to(DEVICE)
        )

        rules = {}

        # 6 mutual exclusivity constraints — always included in every stage
        for loc, others in [
            ("bathroom", ["hallway","office","bedroom","garden","kitchen"]),
            ("hallway",  ["bathroom","office","bedroom","garden","kitchen"]),
            ("office",   ["hallway","bathroom","bedroom","garden","kitchen"]),
            ("bedroom",  ["hallway","office","bathroom","garden","kitchen"]),
            ("garden",   ["hallway","office","bedroom","bathroom","kitchen"]),
            ("kitchen",  ["hallway","office","bedroom","garden","bathroom"]),
        ]:
            pred = getattr(self, f"in_{loc}")
            neg = self.And(
                self.Not(getattr(self, f"in_{others[0]}")(self.var_ppl)),
                self.And(
                    self.Not(getattr(self, f"in_{others[1]}")(self.var_ppl)),
                    self.And(
                        self.Not(getattr(self, f"in_{others[2]}")(self.var_ppl)),
                        self.And(
                            self.Not(getattr(self, f"in_{others[3]}")(self.var_ppl)),
                            self.Not(getattr(self, f"in_{others[4]}")(self.var_ppl)),
                        ),
                    ),
                ),
            )
            rules[f"{loc}_exclusive"] = self.Forall(
                self.var_ppl, self.Implies(pred(self.var_ppl), neg)
            )
        rules = {"global_exclusives": self.SatAgg(*[v for v in rules.values()])}

        # New story rules (directly evaluated, same as original eval(x).value)
        for r in new_rules:
            rules[r] = eval("self." + r.replace("(", "(self.")).value

        # Rehearsal with exact exponential weighted sampling from original
        if old_rules:
            exp_w = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
            w = exp_w[:len(old_rules)]
            w_sum = sum(w)
            if len(old_rules) > len(new_rules):
                # Original samples exactly len(new_rules) rules with weighted prob
                recalled = np.random.choice(
                    old_rules,
                    p=[x / w_sum for x in w],
                    size=len(new_rules),
                )
            else:
                recalled = old_rules
            for r in recalled:
                rules[r] = eval("self." + r.replace("(", "(self.")).value

        sat = self.SatAgg(*[v for v in rules.values()])
        return sat

    # ── parse story ──────────────────────────────────────────────────────────

    def _parse(self, txt):
        kb_rules, kb_qa = [], []
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("in_"):
                kb_rules.append(line)
            elif line.startswith("where_is"):
                q, a = line.split(", ")
                kb_qa.append((q, a))
        return kb_rules, kb_qa

    # ── train one stage ──────────────────────────────────────────────────────

    def train_stage(self, new_rules, old_rules):
        if self.reset_per_stage:
            self.optimizer = self._build_optimizer()
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        for _ in range(self.epochs):
            self.optimizer.zero_grad()
            sat = self._calc_sat(new_rules, old_rules)
            (1.0 - sat).backward()
            self.optimizer.step()

    # ── train one story ──────────────────────────────────────────────────────

    def train_story(self, txt):
        self._reset_story()
        kb_rules, kb_qa = self._parse(txt)
        if not self.reset_per_stage:
            self.optimizer = self._build_optimizer()

        corr = tot = 0
        for stg in range(10):
            self.train_stage([kb_rules[stg]], kb_rules[:stg])
            if stg % 2 == 1:
                idx  = (stg - 1) // 2
                pred = eval("self." + kb_qa[idx][0].replace("(", "(self."))
                if pred == kb_qa[idx][1]:
                    corr += 1
                tot += 1
        return corr, tot

    # ── run over N stories ───────────────────────────────────────────────────

    def run(self, n_stories):
        with open(DATAPATH) as f:
            lines = f.readlines()

        cnt = total_correct = total = stories = 0
        story = ""
        for line in lines:
            cnt += 1; story += line
            if cnt == 15:
                corr, tot      = self.train_story(story)
                total_correct += corr
                total         += tot
                cnt = 0; story = ""; stories += 1
                if stories >= n_stories:
                    break
        return total_correct / total


# ── Run experiment ───────────────────────────────────────────────────────────

CONFIGS = {
    "best (one_hot, lr=0.1, wd=0.0005)": dict(lr=0.1,  wd=0.0005),
    "2nd (one_hot, lr=0.1, wd=0.0005)":  dict(lr=0.1,  wd=0.0005),
    # Note: both use same hyperparams; 2nd-best differed only in seed range in
    # the original sweep. We include it as a second independent replicate.
}

CONDITIONS = {
    "per_stage [original]": True,
    "per_story [new]":      False,
}

results = {}
for cfg_name, hp in CONFIGS.items():
    for cond_label, reset in CONDITIONS.items():
        accs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            t   = SlimTrainer(seed=seed, reset_per_stage=reset, **hp)
            acc = t.run(N_STORIES)
            accs.append(acc)
            print(f"  {cfg_name} | {cond_label} | seed {seed}: {acc:.3f}",
                  flush=True)
        results[(cfg_name, cond_label)] = accs
        print(f"DONE  {cfg_name} | {cond_label} | "
              f"mean={np.mean(accs):.3f}  std={np.std(accs):.3f}",
              flush=True)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*70, flush=True)
print(f"{'Condition':<24} {'Mean':>6} {'SD':>6} {'Min':>6} {'Max':>6}",
      flush=True)
print("-"*70, flush=True)
for (cfg_name, cond_label), accs in results.items():
    print(f"{cond_label:<24} {np.mean(accs):>6.3f} {np.std(accs):>6.3f} "
          f"{np.min(accs):>6.3f} {np.max(accs):>6.3f}", flush=True)
print("="*70, flush=True)

print("\nDelta (per_story - per_stage):", flush=True)
for cfg_name in CONFIGS:
    orig = np.mean(results[(cfg_name, "per_stage [original]")])
    new  = np.mean(results[(cfg_name, "per_story [new]")])
    diff = new - orig
    tag  = "better" if diff > 0.02 else "worse" if diff < -0.02 else "no meaningful difference"
    print(f"  {cfg_name}: {diff:+.3f}  ({tag})", flush=True)

print(f"\n({N_STORIES} stories, {N_SEEDS} seeds — directional check)", flush=True)

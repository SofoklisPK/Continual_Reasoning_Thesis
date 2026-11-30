import ltn
import torch
import random
import time


from torch.optim import Adam
import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
import wandb

from tqdm import tqdm


class bAbI_Trainer_binaryPredicates:
    def __init__(self, config: dict):
        # Set config parameters
        self.emb_size = config["embedding_size"]
        self.emb_type = config["embedding_type"]
        self.seed = config["seed"]
        self.layers = config["layer_sizes"]
        self.lr = config["learning_rate"]
        self.weight_decay = config["weight_decay"]
        self.epochs = config["epochs_per_stage"]
        self.datapath = config["datapath"]
        self.mode = config["mode"]
        self.wandb_logging = config["wandb_logging"]
        self.recall_mode = config["recall_mode"]
        self.early_stopping = config["early_stopping"]

        if self.wandb_logging:
            project_name = "bAbI_binaryPredicates"
            wandb.init(project=project_name, config=config)

        # Set LTN connectives and quantifiers
        self.And = ltn.Connective(ltn.fuzzy_ops.AndProd())
        self.Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
        self.Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
        self.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
        self.Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier="e")
        self.Forall = ltn.Quantifier(
            ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier="f"
        )
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2))

        self.initialize_constants_and_predicates()

    def initialize_constants_and_predicates(self):
        self.create_constants()
        self.create_predicates()

    def create_constants(self):
        if self.emb_type == "random":
            np.random.seed(self.emb_size)

            self.John = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Mary = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Sandra = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Daniel = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)

            self.people = {
                "John": self.John,
                "Mary": self.Mary,
                "Sandra": self.Sandra,
                "Daniel": self.Daniel,
            }

            self.kitchen = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.bedroom = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.garden = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.bathroom = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.office = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.hallway = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)

            self.locations = {
                "kitchen": self.kitchen,
                "bedroom": self.bedroom,
                "garden": self.garden,
                "bathroom": self.bathroom,
                "office": self.office,
                "hallway": self.hallway,
            }
        elif self.emb_type == "one_hot":
            self.John = ltn.Constant(torch.Tensor([1, 0, 0, 0]), trainable=False)
            self.Mary = ltn.Constant(torch.Tensor([0, 1, 0, 0]), trainable=False)
            self.Sandra = ltn.Constant(torch.Tensor([0, 0, 1, 0]), trainable=False)
            self.Daniel = ltn.Constant(torch.Tensor([0, 0, 0, 1]), trainable=False)

            self.people = {
                "John": self.John,
                "Mary": self.Mary,
                "Sandra": self.Sandra,
                "Daniel": self.Daniel,
            }

            self.kitchen = ltn.Constant(
                torch.Tensor([1, 0, 0, 0, 0, 0]), trainable=False
            )
            self.bedroom = ltn.Constant(
                torch.Tensor([0, 1, 0, 0, 0, 0]), trainable=False
            )
            self.garden = ltn.Constant(
                torch.Tensor([0, 0, 1, 0, 0, 0]), trainable=False
            )
            self.bathroom = ltn.Constant(
                torch.Tensor([0, 0, 0, 1, 0, 0]), trainable=False
            )
            self.office = ltn.Constant(
                torch.Tensor([0, 0, 0, 0, 1, 0]), trainable=False
            )
            self.hallway = ltn.Constant(
                torch.Tensor([0, 0, 0, 0, 0, 1]), trainable=False
            )

            self.locations = {
                "kitchen": self.kitchen,
                "bedroom": self.bedroom,
                "garden": self.garden,
                "bathroom": self.bathroom,
                "office": self.office,
                "hallway": self.hallway,
            }

        return None

    def create_predicates(self):
        torch.random.manual_seed(self.seed)
        self.at = ltn.Predicate(MLP(layer_sizes=self.layers))

        return None

    def where_is(self, x):
        loc_sats = [
            self.at(x, loc_val).value for loc_key, loc_val in self.locations.items()
        ]
        return list(self.locations.keys())[torch.argmax(torch.stack(loc_sats))]

    def create_story_lists(self, txt_rules):
        self.KB_rules = []
        self.KB_qa = []
        for i, line in enumerate(txt_rules.splitlines()):
            # parses readable FOL rule into programmatic FOL rule
            # e.g in_hallway(Mary) -> self.in_hallway(self.Mary)

            if line.startswith("at"):
                line = "self." + line.replace("(", "(self.").replace(",", ",self.")
                self.KB_rules.append(line)
            elif line.startswith("where_is"):
                line = "self." + line.replace("(", "(self.")
                query, answer = line.split(", ")
                self.KB_qa.append((query, answer))

        return self.KB_rules, self.KB_qa

    def populate_variables(self):
        ## Variables
        self.var_ppl = ltn.Variable(
            "people",
            torch.stack(
                [self.John.value, self.Mary.value, self.Daniel.value, self.Sandra.value]
            ),
        )
        self.var_loc = ltn.Variable(
            "locations",
            torch.stack(
                [
                    self.bedroom.value,
                    self.bathroom.value,
                    self.office.value,
                    self.hallway.value,
                    self.kitchen.value,
                    self.garden.value,
                ]
            ),
        )

        self.var_not_bedroom = ltn.Variable(
            "not_bedroom",
            torch.stack(
                [
                    self.bathroom.value,
                    self.office.value,
                    self.hallway.value,
                    self.kitchen.value,
                    self.garden.value,
                ]
            ),
        )
        self.var_not_bathroom = ltn.Variable(
            "not_bathroom",
            torch.stack(
                [
                    self.bedroom.value,
                    self.office.value,
                    self.hallway.value,
                    self.kitchen.value,
                    self.garden.value,
                ]
            ),
        )
        self.var_not_office = ltn.Variable(
            "not_office",
            torch.stack(
                [
                    self.bedroom.value,
                    self.bathroom.value,
                    self.hallway.value,
                    self.kitchen.value,
                    self.garden.value,
                ]
            ),
        )
        self.var_not_hallway = ltn.Variable(
            "not_hallway",
            torch.stack(
                [
                    self.bedroom.value,
                    self.bathroom.value,
                    self.office.value,
                    self.kitchen.value,
                    self.garden.value,
                ]
            ),
        )
        self.var_not_kitchen = ltn.Variable(
            "not_kitchen",
            torch.stack(
                [
                    self.bedroom.value,
                    self.bathroom.value,
                    self.office.value,
                    self.hallway.value,
                    self.garden.value,
                ]
            ),
        )
        self.var_not_garden = ltn.Variable(
            "not_garden",
            torch.stack(
                [
                    self.bedroom.value,
                    self.bathroom.value,
                    self.office.value,
                    self.hallway.value,
                    self.kitchen.value,
                ]
            ),
        )

        return (
            self.var_ppl,
            self.var_loc,
            self.var_not_bedroom,
            self.var_not_bathroom,
            self.var_not_office,
            self.var_not_hallway,
            self.var_not_kitchen,
            self.var_not_garden,
        )

    def calculate_rules(self, new_txt_rules_list, old_txt_rules_list=None):
        self.populate_variables()
        rules = {}

        # A person that is located in the bathroom cannot be located in any other location
        rules["bathroom_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_bathroom],
            self.Implies(
                self.at(self.var_ppl, self.bathroom),
                self.Not(self.at(self.var_ppl, self.var_not_bathroom)),
            ),
        )

        # A person that is located in the bedroom cannot be located in any other location
        rules["bedroom_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_bedroom],
            self.Implies(
                self.at(self.var_ppl, self.bedroom),
                self.Not(self.at(self.var_ppl, self.var_not_bedroom)),
            ),
        )

        # A person that is located in the office cannot be located in any other location
        rules["office_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_office],
            self.Implies(
                self.at(self.var_ppl, self.office),
                self.Not(self.at(self.var_ppl, self.var_not_office)),
            ),
        )

        # A person that is located in the hallway cannot be located in any other location
        rules["hallway_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_hallway],
            self.Implies(
                self.at(self.var_ppl, self.hallway),
                self.Not(self.at(self.var_ppl, self.var_not_hallway)),
            ),
        )

        # A person that is located in the kitchen cannot be located in any other location
        rules["kitchen_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_kitchen],
            self.Implies(
                self.at(self.var_ppl, self.kitchen),
                self.Not(self.at(self.var_ppl, self.var_not_kitchen)),
            ),
        )

        # A person that is located in the garden cannot be located in any other location
        rules["garden_exclusive"] = self.Forall(
            [self.var_ppl, self.var_not_garden],
            self.Implies(
                self.at(self.var_ppl, self.garden),
                self.Not(self.at(self.var_ppl, self.var_not_garden)),
            ),
        )

        # Aggregation of the exclusivity rules
        rules = {"global_exclusives": self.SatAgg(*[x for x in rules.values()])}

        # The rules generated by the storyline
        for x in new_txt_rules_list:
            rules[x] = eval(x).value

        # The rules generated by the previous storylines
        if old_txt_rules_list is not None:
            if self.recall_mode == "uniform":
                recall_weights = [1] * len(old_txt_rules_list)
            elif self.recall_mode == "linear":
                recall_weights = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            elif self.recall_mode == "exponential":
                recall_weights = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
            recall_weights = recall_weights[: len(old_txt_rules_list)]
            w_sum = sum(recall_weights)
            if len(old_txt_rules_list) > len(new_txt_rules_list):
                recalled_rules = np.random.choice(
                    old_txt_rules_list,
                    p=[x / w_sum for x in recall_weights],
                    size=len(new_txt_rules_list),
                )
            else:
                recalled_rules = old_txt_rules_list

            for x in recalled_rules:
                rules[x] = eval(x).value

        # The aggregation of all the rules
        sat_level = self.SatAgg(*[x for x in rules.values()])
        return sat_level, rules

    def train_stage(self, new_kb_list, old_kb_list=None):
        if self.emb_type == "random":
            params = (
                list(self.at.parameters())
                + [p.value for p in self.people.values()]
                + [p.value for p in self.locations.values()]
            )
        elif self.emb_type == "one_hot":
            params = list(self.at.parameters())

        self.optimizer = torch.optim.Adam(
            params, lr=self.lr, weight_decay=self.weight_decay
        )
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        es_losses = []
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            sat, rulez = self.calculate_rules(new_kb_list, old_kb_list)
            loss = 1.0 - sat
            loss.backward()
            self.optimizer.step()

            es_losses.append(loss.detach().cpu().numpy())
            if self.early_stopping:
                if len(es_losses) > 10:
                    if (
                        np.abs(loss.detach().cpu().numpy() - np.mean(es_losses[-10:]))
                        < 0.01
                    ):
                        break
            # if sat > 0.9:
            #     SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
            # if epoch % 4 == 0:
            #     print("Stage X, Epoch %d: SAT %.3f" % (epoch, sat))

        return sat, rulez

    def train_story(self, inp_txt, verbose=False):
        self.initialize_constants_and_predicates()

        self.create_story_lists(txt_rules=inp_txt)

        corr, tot = 0, 0

        if self.mode == "baseline":
            stage_sat, stage_rulez = self.train_stage(self.KB_rules)

            for i in range(5):
                pred = eval(self.KB_qa[i][0])
                answ = self.KB_qa[i][1]
                if verbose:
                    print(
                        "Question: %s Prediction: %s, Answer: %s"
                        % (self.KB_qa[i][0], pred, answ)
                    )
                if pred == answ:
                    corr += 1
                tot += 1

        elif self.mode == "naive":
            for stg in range(5):
                stage_rules = [self.KB_rules[i] for i in [2 * stg, 2 * stg + 1]]
                prev_stage_rules = None  # self.KB_rules[0 : 2 * stg]
                if verbose:
                    print("Stage %d" % (stg + 1))
                    print("Stage rules: %s" % stage_rules)
                    print("Previous stage rules: %s" % prev_stage_rules)
                stage_sat, stage_rulez = self.train_stage(stage_rules, prev_stage_rules)

                pred = eval(self.KB_qa[stg][0])
                answ = self.KB_qa[stg][1]
                if verbose:
                    for key, el in stage_rulez.items():
                        print(key, el)
                    print(
                        "Question: %s Prediction: %s, Answer: %s"
                        % (self.KB_qa[stg][0], pred, answ)
                    )
                if pred == answ:
                    corr += 1
                tot += 1
                if verbose:
                    print("Correct queries: %d/%d" % (corr, tot))

        elif self.mode == "two_per_stage":
            for stg in range(5):
                stage_rules = [self.KB_rules[i] for i in [2 * stg, 2 * stg + 1]]
                prev_stage_rules = self.KB_rules[0 : 2 * stg]
                if verbose:
                    print("Stage %d" % (stg + 1))
                    print("Stage rules: %s" % stage_rules)
                    print("Previous stage rules: %s" % prev_stage_rules)
                stage_sat, stage_rulez = self.train_stage(stage_rules, prev_stage_rules)

                if verbose:
                    for key, el in stage_rulez.items():
                        print(key, el)

                pred = eval(self.KB_qa[stg][0])
                answ = self.KB_qa[stg][1]
                if verbose:
                    print(
                        "Question: %s Prediction: %s, Answer: %s"
                        % (self.KB_qa[stg][0], pred, answ)
                    )
                if pred == answ:
                    corr += 1
                tot += 1
                if verbose:
                    print("Correct queries: %d/%d" % (corr, tot))

        elif self.mode == "one_per_stage":
            for stg in range(10):
                stage_rules = [self.KB_rules[stg]]
                prev_stage_rules = self.KB_rules[0:stg]
                if verbose:
                    print("Stage %d" % (stg + 1))
                    print("Stage rules: %s" % stage_rules)
                    print("Previous stage rules: %s" % prev_stage_rules)
                stage_sat, stage_rulez = self.train_stage(stage_rules, prev_stage_rules)

                if verbose:
                    for key, el in stage_rulez.items():
                        print(key, el)

                if stg % 2 == 1:
                    idx = int((stg - 1) / 2)
                    pred = eval(self.KB_qa[idx][0])
                    answ = self.KB_qa[idx][1]
                    if verbose:
                        print(
                            "Question: %s Prediction: %s, Answer: %s"
                            % (self.KB_qa[idx][0], pred, answ)
                        )
                    if pred == answ:
                        corr += 1
                    tot += 1
                    if verbose:
                        print("Correct queries: %d/%d" % (corr, tot))

        if verbose:
            print("Accuracy: %.3f" % (corr / tot))

        return corr, tot

    def train_and_test(self):
        with open(self.datapath) as f:
            cnt, total_correct, total = 0, 0, 0
            story = ""

            txt_stories = f.readlines()
            pbar = tqdm(total=len(txt_stories) / 15)
            for line in txt_stories:
                cnt += 1
                story += line
                if cnt == 15:
                    corr, tot = self.train_story(story)
                    pbar.update(1)
                    total_correct += corr
                    total += tot
                    pbar.set_description(
                        "Accuracy: %.3f (%d/%d)"
                        % (total_correct / total, total_correct, total)
                    )
                    cnt = 0
                    story = ""

                    if self.wandb_logging:
                        wandb.log(
                            {
                                "story": story,
                                "story_number": int(total / 5),
                                "story_correct": corr,
                                "correct_answers": total_correct,
                                "total_queries": total,
                                "accuracy": total_correct / total,
                            }
                        )

            pbar.close()

        wandb.finish()

        return total_correct / total


class MLP(torch.nn.Module):
    """
    Simple MLP model used for defining the predicates of our problem.
    """

    def __init__(self, layer_sizes=(10, 16, 16, 1)):
        super(MLP, self).__init__()
        self.elu = torch.nn.ELU()
        self.sigmoid = torch.nn.Sigmoid()
        self.linear_layers = torch.nn.ModuleList(
            [
                torch.nn.Linear(layer_sizes[i - 1], layer_sizes[i])
                for i in range(1, len(layer_sizes))
            ]
        )

    def forward(self, *x):
        """
        Given an individual x, the forward phase of this MLP returns the probability that the individual x is a smoker,
        or has cancer, or is friend of y (if given and predicate is F).

        :param x: individuals for which we have to compute the probability
        :return: the probability that individual x is a smoker, or has cancer, or is friend of y (if given)
        """
        x = list(x)
        if len(x) == 1:
            x = x[0]
        else:
            x = torch.cat(x, dim=1)
        for layer in self.linear_layers[:-1]:
            x = self.elu(layer(x))
        out = self.sigmoid(self.linear_layers[-1](x))
        return out

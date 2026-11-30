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


class bAbI_Trainer_unaryPredicates:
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
        self.wandb_project_name = config["wandb_project_name"]

        if self.wandb_logging:
            project_name = self.wandb_project_name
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

        self.initialize_people_and_locations()

    def initialize_people_and_locations(self):
        self.create_people_constants()
        self.create_location_predicates()

    def create_people_constants(self):
        if self.emb_type == "random":
            np.random.seed(self.emb_size)
            self.John = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Mary = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Sandra = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
            self.Daniel = ltn.Constant(torch.rand((self.emb_size,)), trainable=True)
        elif self.emb_type == "one_hot":
            self.John = ltn.Constant(torch.Tensor([1, 0, 0, 0]), trainable=False)
            self.Mary = ltn.Constant(torch.Tensor([0, 1, 0, 0]), trainable=False)
            self.Sandra = ltn.Constant(torch.Tensor([0, 0, 1, 0]), trainable=False)
            self.Daniel = ltn.Constant(torch.Tensor([0, 0, 0, 1]), trainable=False)

    def create_location_predicates(self):
        torch.random.manual_seed(self.seed)
        self.in_kitchen = ltn.Predicate(MLP(layer_sizes=self.layers))
        self.in_bedroom = ltn.Predicate(MLP(layer_sizes=self.layers))
        self.in_garden = ltn.Predicate(MLP(layer_sizes=self.layers))
        self.in_bathroom = ltn.Predicate(MLP(layer_sizes=self.layers))
        self.in_office = ltn.Predicate(MLP(layer_sizes=self.layers))
        self.in_hallway = ltn.Predicate(MLP(layer_sizes=self.layers))

    def where_is(self, x):
        locations = {
            0: "kitchen",
            1: "bedroom",
            2: "garden",
            3: "bathroom",
            4: "office",
            5: "hallway",
        }
        return locations[
            torch.argmax(
                torch.Tensor(
                    [
                        self.in_kitchen(x).value,
                        self.in_bedroom(x).value,
                        self.in_garden(x).value,
                        self.in_bathroom(x).value,
                        self.in_office(x).value,
                        self.in_hallway(x).value,
                    ]
                )
            ).item()
        ]

    def create_story_lists(self, txt_rules):
        self.KB_rules = []
        self.KB_qa = []
        for i, line in enumerate(txt_rules.splitlines()):
            # parses readable FOL rule into programmatic FOL rule
            # e.g in_hallway(Mary) -> self.in_hallway(self.Mary)
            line = "self." + line.replace("(", "(self.")
            if line.startswith("self.in_"):
                self.KB_rules.append(line)
            elif line.startswith("self.where_is"):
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

        return self.var_ppl

    # def test_story(self):
    #     # SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
    #     num_correct = 0

    #     for query, rule in self.KB_qa:
    #         # print("Prediction = %s \t: Label = %s" % (eval(desc), rule))
    #         if eval(query) == rule:
    #             num_correct += 1

    #     return num_correct, len(self.KB_qa)

    def calculate_rules(self, new_txt_rules_list, old_txt_rules_list=None):
        self.populate_variables()
        rules = {}

        # A person that is located in the bathroom cannot be located in any other location
        rules["bathroom_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_bathroom(self.var_ppl),
                self.And(
                    self.Not(self.in_hallway(self.var_ppl)),
                    self.And(
                        self.Not(self.in_office(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bedroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_garden(self.var_ppl)),
                                self.Not(self.in_kitchen(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # A person that is located in the hallway cannot be located in any other location
        rules["hallway_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_hallway(self.var_ppl),
                self.And(
                    self.Not(self.in_bathroom(self.var_ppl)),
                    self.And(
                        self.Not(self.in_office(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bedroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_garden(self.var_ppl)),
                                self.Not(self.in_kitchen(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # A person that is located in the office cannot be located in any other location
        rules["office_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_office(self.var_ppl),
                self.And(
                    self.Not(self.in_hallway(self.var_ppl)),
                    self.And(
                        self.Not(self.in_bathroom(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bedroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_garden(self.var_ppl)),
                                self.Not(self.in_kitchen(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # A person that is located in the bedroom cannot be located in any other location
        rules["bedroom_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_bedroom(self.var_ppl),
                self.And(
                    self.Not(self.in_hallway(self.var_ppl)),
                    self.And(
                        self.Not(self.in_office(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bathroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_garden(self.var_ppl)),
                                self.Not(self.in_kitchen(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # A person that is located in the garden cannot be located in any other location
        rules["garden_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_garden(self.var_ppl),
                self.And(
                    self.Not(self.in_hallway(self.var_ppl)),
                    self.And(
                        self.Not(self.in_office(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bedroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_bathroom(self.var_ppl)),
                                self.Not(self.in_kitchen(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # A person that is located in the kitchen cannot be located in any other location
        rules["kitchen_exclusive"] = self.Forall(
            self.var_ppl,
            self.Implies(
                self.in_kitchen(self.var_ppl),
                self.And(
                    self.Not(self.in_hallway(self.var_ppl)),
                    self.And(
                        self.Not(self.in_office(self.var_ppl)),
                        self.And(
                            self.Not(self.in_bedroom(self.var_ppl)),
                            self.And(
                                self.Not(self.in_garden(self.var_ppl)),
                                self.Not(self.in_bathroom(self.var_ppl)),
                            ),
                        ),
                    ),
                ),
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
        # self.create_story_dicts(txt_rules=inp_txt)

        if self.emb_type == "random":
            params = (
                list(self.in_bathroom.parameters())
                + list(self.in_hallway.parameters())
                + list(self.in_office.parameters())
                + list(self.in_bedroom.parameters())
                + list(self.in_garden.parameters())
                + list(self.in_kitchen.parameters())
                + [
                    self.John.value,
                    self.Mary.value,
                    self.Daniel.value,
                    self.Sandra.value,
                ]
            )
        elif self.emb_type == "one_hot":
            params = (
                list(self.in_bathroom.parameters())
                + list(self.in_hallway.parameters())
                + list(self.in_office.parameters())
                + list(self.in_bedroom.parameters())
                + list(self.in_garden.parameters())
                + list(self.in_kitchen.parameters())
            )

        self.optimizer = torch.optim.Adam(
            params, lr=self.lr, weight_decay=self.weight_decay
        )
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        es_losses = []
        for epoch in range(self.epochs):
            self.tot_epochs += 1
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

            if self.wandb_logging:
                Ppl_places_dict = self.test_all_ppl_all_places()
                wandb.log(
                    {
                        "loss": loss.detach().cpu().numpy(),
                        "epoch": epoch,
                        "sat": sat.detach().cpu().numpy(),
                        "total_epochs": self.tot_epochs,
                        "JohninKitchen": Ppl_places_dict["John"]["kitchen"],
                        "JohninBedroom": Ppl_places_dict["John"]["bedroom"],
                        "JohninGarden": Ppl_places_dict["John"]["garden"],
                        "JohninBathroom": Ppl_places_dict["John"]["bathroom"],
                        "JohninOffice": Ppl_places_dict["John"]["office"],
                        "JohninHallway": Ppl_places_dict["John"]["hallway"],
                        "MaryinKitchen": Ppl_places_dict["Mary"]["kitchen"],
                        "MaryinBedroom": Ppl_places_dict["Mary"]["bedroom"],
                        "MaryinGarden": Ppl_places_dict["Mary"]["garden"],
                        "MaryinBathroom": Ppl_places_dict["Mary"]["bathroom"],
                        "MaryinOffice": Ppl_places_dict["Mary"]["office"],
                        "MaryinHallway": Ppl_places_dict["Mary"]["hallway"],
                        "DanielinKitchen": Ppl_places_dict["Daniel"]["kitchen"],
                        "DanielinBedroom": Ppl_places_dict["Daniel"]["bedroom"],
                        "DanielinGarden": Ppl_places_dict["Daniel"]["garden"],
                        "DanielinBathroom": Ppl_places_dict["Daniel"]["bathroom"],
                        "DanielinOffice": Ppl_places_dict["Daniel"]["office"],
                        "DanielinHallway": Ppl_places_dict["Daniel"]["hallway"],
                        "SandrainKitchen": Ppl_places_dict["Sandra"]["kitchen"],
                        "SandrainBedroom": Ppl_places_dict["Sandra"]["bedroom"],
                        "SandrainGarden": Ppl_places_dict["Sandra"]["garden"],
                        "SandrainBathroom": Ppl_places_dict["Sandra"]["bathroom"],
                        "SandrainOffice": Ppl_places_dict["Sandra"]["office"],
                        "SandrainHallway": Ppl_places_dict["Sandra"]["hallway"],
                    }
                )

            # if sat > 0.9:
            #     SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
            # if epoch % 4 == 0:
            #     print("Stage X, Epoch %d: SAT %.3f" % (epoch, sat))

        return sat, rulez

    def train_story(self, inp_txt, verbose=False):
        self.initialize_people_and_locations()

        self.create_story_lists(txt_rules=inp_txt)

        corr, tot = 0, 0
        self.tot_epochs = 0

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

            # if self.wandb_logging:
            #     acc = corr / tot if tot > 0 else 0
            #     wandb.log(
            #         {
            #             "story": inp_txt,
            #             "story_number": tot / 5,
            #             "stage": 1,
            #             "correct_answers": corr,
            #             "total_queries": tot,
            #             "accuracy": acc,
            #             "stage_sat": stage_sat,
            #             "stage_rulez": stage_rulez,
            #         }
            #     )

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

                # if self.wandb_logging:
                #     acc = corr / tot if tot > 0 else 0
                #     wandb.log(
                #         {
                #             "story": inp_txt,
                #             "story_number": int(tot / 5),
                #             "stage": stg + 1,
                #             "correct_answers": corr,
                #             "total_queries": tot,
                #             "accuracy": acc,
                #             "stage_sat": stage_sat,
                #             "stage_rulez": stage_rulez,
                #         }
                #     )

        elif self.mode == "two_per_stage":
            for stg in range(5):
                stage_rules = [self.KB_rules[i] for i in [2 * stg, 2 * stg + 1]]
                prev_stage_rules = self.KB_rules[0 : 2 * stg]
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

                # if self.wandb_logging:
                #     acc = corr / tot if tot > 0 else 0
                #     wandb.log(
                #         {
                #             "story": inp_txt,
                #             "story_number": int(tot / 5),
                #             "stage": stg + 1,
                #             "correct_answers": corr,
                #             "total_queries": tot,
                #             "accuracy": acc,
                #             "stage_sat": stage_sat,
                #             "stage_rulez": stage_rulez,
                #         }
                #     )

        elif self.mode == "one_per_stage":
            for stg in range(10):
                self.tot_epochs = 100*stg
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

                # if self.wandb_logging:
                #     acc = corr / tot if tot > 0 else 0
                #     wandb.log(
                #         {
                #             "story": inp_txt,
                #             "story_number": int(tot / 5),
                #             "stage": stg + 1,
                #             "correct_answers": corr,
                #             "total_queries": tot,
                #             "accuracy": acc,
                #             "stage_sat": stage_sat,
                #             "stage_rulez": stage_rulez,
                #         }
                #     )

        if verbose:
            print("Accuracy: %.3f" % (corr / tot))

        return corr, tot
    
    def test_all_ppl_all_places(self):
        """this funstion calculates the value of every person in every place"""

        ppl = [self.John, self.Mary, self.Sandra, self.Daniel]
        places = [self.in_kitchen, self.in_bedroom, self.in_garden, self.in_bathroom, self.in_office, self.in_hallway]

        JohninKitchen = self.in_kitchen(self.John).value.cpu().detach().numpy().item()
        JohninBedroom = self.in_bedroom(self.John).value.cpu().detach().numpy().item()
        JohninGarden = self.in_garden(self.John).value.cpu().detach().numpy().item()
        JohninBathroom = self.in_bathroom(self.John).value.cpu().detach().numpy().item()
        JohninOffice = self.in_office(self.John).value.cpu().detach().numpy().item()
        JohninHallway = self.in_hallway(self.John).value.cpu().detach().numpy().item()

        MaryinKitchen = self.in_kitchen(self.Mary).value.cpu().detach().numpy().item()
        MaryinBedroom = self.in_bedroom(self.Mary).value.cpu().detach().numpy().item()
        MaryinGarden = self.in_garden(self.Mary).value.cpu().detach().numpy().item()
        MaryinBathroom = self.in_bathroom(self.Mary).value.cpu().detach().numpy().item()
        MaryinOffice = self.in_office(self.Mary).value.cpu().detach().numpy().item()
        MaryinHallway = self.in_hallway(self.Mary).value.cpu().detach().numpy().item()
        
        DanielinKitchen = self.in_kitchen(self.Daniel).value.cpu().detach().numpy().item()
        DanielinBedroom = self.in_bedroom(self.Daniel).value.cpu().detach().numpy().item()
        DanielinGarden = self.in_garden(self.Daniel).value.cpu().detach().numpy().item()
        DanielinBathroom = self.in_bathroom(self.Daniel).value.cpu().detach().numpy().item()
        DanielinOffice = self.in_office(self.Daniel).value.cpu().detach().numpy().item()
        DanielinHallway = self.in_hallway(self.Daniel).value.cpu().detach().numpy().item()

        SandrainKitchen = self.in_kitchen(self.Sandra).value.cpu().detach().numpy().item()
        SandrainBedroom = self.in_bedroom(self.Sandra).value.cpu().detach().numpy().item()
        SandrainGarden = self.in_garden(self.Sandra).value.cpu().detach().numpy().item()
        SandrainBathroom = self.in_bathroom(self.Sandra).value.cpu().detach().numpy().item()
        SandrainOffice = self.in_office(self.Sandra).value.cpu().detach().numpy().item()
        SandrainHallway = self.in_hallway(self.Sandra).value.cpu().detach().numpy().item()

        return {
            "John": {
                "kitchen": JohninKitchen,
                "bedroom": JohninBedroom,
                "garden": JohninGarden,
                "bathroom": JohninBathroom,
                "office": JohninOffice,
                "hallway": JohninHallway,
            },
            "Mary": {
                "kitchen": MaryinKitchen,
                "bedroom": MaryinBedroom,
                "garden": MaryinGarden,
                "bathroom": MaryinBathroom,
                "office": MaryinOffice,
                "hallway": MaryinHallway,
            },
            "Daniel": {
                "kitchen": DanielinKitchen,
                "bedroom": DanielinBedroom,
                "garden": DanielinGarden,
                "bathroom": DanielinBathroom,
                "office": DanielinOffice,
                "hallway": DanielinHallway,
            },
            "Sandra": {
                "kitchen": SandrainKitchen,
                "bedroom": SandrainBedroom,
                "garden": SandrainGarden,
                "bathroom": SandrainBathroom,
                "office": SandrainOffice,
                "hallway": SandrainHallway,
            },
        }

                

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


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(torch.nn.Module):
    """
    Simple MLP model used for defining the predicates of our problem.
    """

    def __init__(self, layer_sizes=(10, 16, 16, 1)):
        super(MLP, self).__init__()
        self.elu = torch.nn.ELU().to(DEVICE)
        self.sigmoid = torch.nn.Sigmoid().to(DEVICE)
        self.linear_layers = torch.nn.ModuleList(
            [
                torch.nn.Linear(layer_sizes[i - 1], layer_sizes[i])
                for i in range(1, len(layer_sizes))
            ]
        ).to(DEVICE)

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
        x.to(DEVICE)
        # self.linear_layers.to("cpu")
        for layer in self.linear_layers[:-1]:
            x = self.elu(layer(x))
        out = self.sigmoid(self.linear_layers[-1](x))
        return out

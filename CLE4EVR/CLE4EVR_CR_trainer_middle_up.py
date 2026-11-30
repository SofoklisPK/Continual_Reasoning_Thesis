import ltn
import torch
import random
import time

import clevr_dataset

from torch.optim import Adam
import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
import wandb

from tqdm import tqdm


class CLE4EVR_CR_trainer_middle_up:
    def __init__(self, config: dict):
        # Set config parameters
        # self.emb_size = config["embedding_size"]
        self.img_size = config["image_size"]
        self.seed = config["seed"]
        # self.layers = config["layer_sizes"]
        self.lr = config["learning_rate"]
        self.epochs = config["epochs_per_stage"]
        self.batch_size = config["batch_size"]
        self.datapath = config["datapath"]
        self.mode = config["mode"]
        self.wandb_logging = config["wandb_logging"]
        self.wandb_project = config["wandb_project"]
        self.recall_mode = config["recall_mode"]
        self.early_stopping = config["early_stopping"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.device = "cpu"
        ltn.device = self.device

        self.colors = [
            "red",
            "gray",
            "green",
            "blue",
            "brown",
            "purple",
            "yellow",
            "cyan",
            "orange",
            "pink",
        ]
        self.shapes = [
            "sphere",
            "cube",
            "cylinder",
            "tetrahedron",
            "cone",
            "triangular_prism",
            "pyramid",
            "toroid",
            "diamond",
            "star_prism",
        ]

        if self.wandb_logging:
            project_name = self.wandb_project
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
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        self.initialize_color_and_shapes()
        print("Loading datasets... ")
        self.load_datasets()

    def load_datasets(self):
        """
        The function `load_datasets` loads the CLEVR dataset for training, testing, and validation and
        creates data loaders for each split.
        """
        # print("loading splits")
        self.dataset_train = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="train", full=True
        )
        self.dataset_test = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="test", full=True
        )
        self.dataset_val = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="validation", full=True
        )

        self.dataloader_train = torch.utils.data.DataLoader(
            self.dataset_train,
            batch_size=self.batch_size,
            shuffle=True,
        )
        self.dataloader_test = torch.utils.data.DataLoader(
            self.dataset_test,
            batch_size=self.batch_size,
            shuffle=True,
        )
        self.dataloader_val = torch.utils.data.DataLoader(
            self.dataset_val,
            batch_size=self.batch_size,
            shuffle=True,
        )

    def initialize_color_and_shapes(self):
        self.create_abstract_predicates()

    def create_abstract_predicates(self):
        torch.random.manual_seed(self.seed)

        self.same_color = ltn.Predicate(
            Simple_CNN(
                hidden_channels=64,
                output_dim=1,
                dropout=0.5,
                img_channels=3,
                img_concept_size=56,
            ).to(self.device)
        )

        self.same_shape = ltn.Predicate(
            Simple_CNN(
                hidden_channels=64,
                output_dim=1,
                dropout=0.5,
                img_channels=3,
                img_concept_size=56,
            ).to(self.device)
        )

        self.same_object = ltn.Predicate(
            Simple_CNN(
                hidden_channels=64,
                output_dim=1,
                dropout=0.5,
                img_channels=3,
                img_concept_size=56,
            ).to(self.device)
        )

    def get_parameters(self):
        return (
            list(self.same_color.parameters())
            + list(self.same_shape.parameters())
            + list(self.same_object.parameters())
        )

    def populate_variables(self, batch_data):
        self.var_obj_pair = ltn.Variable("pair", batch_data[0])

        self.var_same_color = ltn.Variable(
            "same_color",
            torch.cat(
                [batch_data[0][batch_data[1] == 2], batch_data[0][batch_data[1] == 3]],
                dim=0,
            ),
        )
        self.var_not_same_color = ltn.Variable(
            "not_same_color",
            torch.cat(
                [batch_data[0][batch_data[1] == 0], batch_data[0][batch_data[1] == 1]],
                dim=0,
            ),
        )

        self.var_same_shape = ltn.Variable(
            "same_shape",
            torch.cat(
                [batch_data[0][batch_data[1] == 1], batch_data[0][batch_data[1] == 3]],
                dim=0,
            ),
        )
        self.var_not_same_shape = ltn.Variable(
            "not_same_shape",
            torch.cat(
                [batch_data[0][batch_data[1] == 0], batch_data[0][batch_data[1] == 2]],
                dim=0,
            ),
        )

        return None

    def calculate_rules(
        self, batch_data, new_rules_list=[1, 2, 3, 4, 5, 6], old_rules_list=None
    ):
        self.populate_variables(batch_data)
        rules = []

        rule_mapping = {
            1: (self.var_same_color, lambda x: self.same_color(x)),
            2: (self.var_not_same_color, lambda x: self.Not(self.same_color(x))),
            3: (self.var_same_shape, lambda x: self.same_shape(x)),
            4: (self.var_not_same_shape, lambda x: self.Not(self.same_shape(x))),
            5: (
                self.var_obj_pair,
                lambda x: self.Implies(
                    self.And(self.same_shape(x), self.same_color(x)),
                    self.same_object(x),
                ),
            ),
            6: (
                self.var_obj_pair,
                lambda x: self.Implies(
                    self.Or(self.Not(self.same_shape(x)), self.Not(self.same_color(x))),
                    self.Not(self.same_object(x)),
                ),
            ),
        }

        def add_rules(rule_numbers):
            for rule_number in rule_numbers:
                var, condition = rule_mapping[rule_number]
                rules.append(self.Forall(var, condition(var)))

        # The rules generated by the previous stages
        if old_rules_list is not None:
            if self.recall_mode == "uniform":
                recall_weights = [1] * len(old_rules_list)
            elif self.recall_mode == "linear":
                recall_weights = [i for i in range(len(old_rules_list))]
            elif self.recall_mode == "exponential":
                recall_weights = [2**i for i in range(len(old_rules_list))]
            recall_weights = recall_weights[: len(old_rules_list)]
            weight_sum = sum(recall_weights)
            if len(old_rules_list) > len(new_rules_list):
                recalled_rules = np.random.choice(
                    old_rules_list,
                    p=[x / weight_sum for x in recall_weights],
                    size=len(new_rules_list),
                )
            else:
                recalled_rules = old_rules_list

            add_rules(recalled_rules)

        add_rules(new_rules_list)

        # The aggregation of all the rules
        sat_level = self.SatAgg(*rules)
        return sat_level, rules

    def train_stage(self, new_kb_list=[1, 2, 3, 4, 5, 6], old_rules_list=None):
        self.optimizer = torch.optim.Adam(self.get_parameters(), lr=self.lr)
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        es_losses = []
        val_acc = 0
        pbar = tqdm(range(self.epochs))
        for i in range(self.epochs):
            for batch_data in self.dataloader_train:
                self.optimizer.zero_grad()
                sat_level, rules = self.calculate_rules(
                    batch_data,
                    new_rules_list=new_kb_list,
                    old_rules_list=old_rules_list,
                )
                loss = 1 - sat_level
                loss.backward()
                self.optimizer.step()
                pbar.set_description(
                    "Epoch %d --Sat level: %f --Val acc: %f" % (i, sat_level, val_acc)
                )
            if self.wandb_logging:
                train_metrics = self.log_metrics("train")
                val_metrics = self.log_metrics("val")
                val_acc = val_metrics["object_acc_val"]

                # with torch.no_grad():
                #     val_sats = []
                #     tmp_rules = []
                #     for batch_data in self.dataloader_val:
                #         sat_level, rules = self.calculate_rules(
                #             batch_data,
                #             new_rules_list=new_kb_list,
                #             old_rules_list=old_rules_list,
                #         )
                #         val_sats.append(sat_level.detach().cpu().numpy())
                #         tmp_rules.append(rules)
                #     val_sat = np.mean(val_sats)
                #     tmp_sat = self.SatAgg(*tmp_rules).detach().cpu().numpy()

                train_metrics.update(val_metrics)
                train_metrics.update(
                    {
                        "epoch": i,
                        "sat_level": sat_level,
                        # "val_sat": val_sat,
                        "loss": loss,
                        # "overall_sat": tmp_sat,
                        # "same_color_pos": tmp_rules[0].value.detach().cpu().numpy(),
                        # "same_color_neg": tmp_rules[1].value.detach().cpu().numpy(),
                        # "same_shape_pos": tmp_rules[2].value.detach().cpu().numpy(),
                        # "same_shape_neg": tmp_rules[3].value.detach().cpu().numpy(),
                        # "same_object_pos": tmp_rules[4].value.detach().cpu().numpy(),
                        # "same_object_neg": tmp_rules[5].value.detach().cpu().numpy(),
                    }
                )
                wandb.log(train_metrics)

            # if i % 2 == 0:
            #     with torch.no_grad():
            #         val_sats = []
            #         for batch_data in self.dataloader_val:
            #             sat_level, rules = self.calculate_rules(
            #                 batch_data,
            #                 new_rules_list=new_kb_list,
            #                 old_rules_list=old_rules_list,
            #             )
            #             val_sats.append(sat_level.detach().cpu().numpy())
            #         val_sat = np.mean(val_sats)
            #         pbar.set_description(
            #             "Epoch %d --Sat level: %f --Val sat: %f"
            #             % (i, sat_level, val_sat)
            #         )

            pbar.update(1)

        pbar.close()

        # es_losses.append(loss.detach().cpu().numpy())
        # if self.early_stopping:
        #     if len(es_losses) > 10:
        #         if (
        #             np.abs(loss.detach().cpu().numpy() - np.mean(es_losses[-10:]))
        #             < 0.01
        #         ):
        #             break

        # if sat > 0.9:
        #     SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
        # if epoch % 4 == 0:
        #     print("Stage X, Epoch %d: SAT %.3f" % (epoch, sat))

        return sat_level, rules

    def test_same_object(self):
        pos_sats = []
        neg_sats = []
        self.same_color.eval()
        self.same_shape.eval()
        self.same_object.eval()
        self.dataloader_test = torch.utils.data.DataLoader(
            self.dataset_test,
            batch_size=1,
            shuffle=True,
        )
        with torch.no_grad():
            for test_batch in self.dataloader_test:
                var_same_obj = ltn.Variable(
                    "same_object", test_batch[0][test_batch[1] == 3]
                )
                var_not_same_obj = ltn.Variable(
                    "not_same_object", test_batch[0][test_batch[1] != 3]
                )
                pos_sats.append(
                    self.Forall(var_same_obj, self.same_object(var_same_obj))
                    .value.detach()
                    .cpu()
                    .numpy()
                )
                neg_sats.append(
                    self.Forall(
                        var_not_same_obj, self.Not(self.same_object(var_not_same_obj))
                    )
                    .value.detach()
                    .cpu()
                    .numpy()
                )

        mean_pos = np.nanmean(pos_sats)
        mean_neg = np.nanmean(neg_sats)
        mean_all = np.nanmean(pos_sats + neg_sats)

        self.same_color.train()
        self.same_shape.train()
        self.same_object.train()

        return mean_pos, mean_neg, mean_all

    def train_all(self):
        # self.optimizer = torch.optim.Adam(self.get_parameters(), lr=self.lr)
        # self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        if self.mode == "baseline":
            self.train_stage(new_kb_list=[1, 2, 3, 4, 5, 6])
        elif self.mode == "naive":
            self.train_stage(new_kb_list=[1, 2])
            self.train_stage(new_kb_list=[3, 4])
            self.train_stage(new_kb_list=[5, 6])
        elif self.mode == "two_per_stage":
            self.train_stage(new_kb_list=[1, 2])
            self.train_stage(new_kb_list=[3, 4], old_rules_list=[1, 2])
            self.train_stage(new_kb_list=[5, 6], old_rules_list=[1, 2, 3, 4])
        elif self.mode == "one_per_stage":
            self.train_stage(new_kb_list=[1])
            self.train_stage(new_kb_list=[2], old_rules_list=[1])
            self.train_stage(new_kb_list=[3], old_rules_list=[1, 2])
            self.train_stage(new_kb_list=[4], old_rules_list=[1, 2, 3])
            self.train_stage(new_kb_list=[5], old_rules_list=[1, 2, 3, 4])
            self.train_stage(new_kb_list=[6], old_rules_list=[1, 2, 3, 4, 5])

        pos, neg, all = self.test_same_object()
        print("Mean pos: %.3f, Mean neg: %.3f, Mean all: %.3f" % (pos, neg, all))

        test_metrics = self.log_metrics("test")

        print(
            "Shape: Acc %.3f, Prec %.3f, Rec %.3f, F1 %.3f"
            % (
                test_metrics["shape_acc_test"],
                test_metrics["shape_prec_test"],
                test_metrics["shape_rec_test"],
                test_metrics["shape_f1_test"],
            )
        )
        print(
            "Color: Acc %.3f, Prec %.3f, Rec %.3f, F1 %.3f"
            % (
                test_metrics["color_acc_test"],
                test_metrics["color_prec_test"],
                test_metrics["color_rec_test"],
                test_metrics["color_f1_test"],
            )
        )
        print(
            "Object: Acc %.3f, Prec %.3f, Rec %.3f, F1 %.3f"
            % (
                test_metrics["object_acc_test"],
                test_metrics["object_prec_test"],
                test_metrics["object_rec_test"],
                test_metrics["object_f1_test"],
            )
        )

        if self.wandb_logging:
            wandb.log(
                {
                    "test_mean_pos": pos,
                    "test_mean_neg": neg,
                    "test_mean_all": all,
                }
            )

        wandb.finish()
        return None

    # def train_and_test(self):
    #     with open(self.datapath) as f:
    #         cnt, total_correct, total = 0, 0, 0
    #         story = ""

    #         txt_stories = f.readlines()
    #         pbar = tqdm(total=len(txt_stories) / 15)
    #         for line in txt_stories:
    #             cnt += 1
    #             story += line
    #             if cnt == 15:
    #                 corr, tot = self.train_story(story)
    #                 pbar.update(1)
    #                 total_correct += corr
    #                 total += tot
    #                 pbar.set_description(
    #                     "Accuracy: %.3f (%d/%d)"
    #                     % (total_correct / total, total_correct, total)
    #                 )
    #                 cnt = 0
    #                 story = ""

    #                 if self.wandb_logging:
    #                     wandb.log(
    #                         {
    #                             "story": story,
    #                             "story_number": int(total / 5),
    #                             "story_correct": corr,
    #                             "correct_ ,answers": total_correct,
    #                             "total_queries": total,
    #                             "accuracy": total_correct / total,
    #                         }
    #                     )

    #         pbar.close()

    #     wandb.finish()

    #     return total_correct / total

    def log_metrics(self, dataset_type="test"):
        metrics = {}
        model_types = ["shape", "color", "object"]

        for model_type in model_types:
            tp, fp, tn, fn, acc, prec, rec, f1 = self.get_metrics(
                model_type, dataset_type
            )
            metrics.update(
                {
                    f"{model_type}_tp_{dataset_type}": tp,
                    f"{model_type}_fp_{dataset_type}": fp,
                    f"{model_type}_tn_{dataset_type}": tn,
                    f"{model_type}_fn_{dataset_type}": fn,
                    f"{model_type}_acc_{dataset_type}": acc,
                    f"{model_type}_prec_{dataset_type}": prec,
                    f"{model_type}_rec_{dataset_type}": rec,
                    f"{model_type}_f1_{dataset_type}": f1,
                }
            )

        if self.wandb_logging:
            wandb.log(metrics)

        return metrics

    def get_metrics(self, model_type, dataset_type):
        true_pos, false_pos, true_neg, false_neg = 0, 0, 0, 0

        # Ground-truth positive label set per relation. Labels: 0=neither,
        # 1=same-shape only, 2=same-colour only, 3=both (same object). The 'both'
        # class (3) is a positive for BOTH same-shape and same-colour, so these
        # predicates must be scored by set membership, not exact equality: the
        # models are trained on {1,3}/{2,3} (see populate_variables), and scoring
        # at ==1/==2 mislabels every label-3 pair as a false positive.
        if model_type == "color":
            model = self.same_color
            pos_labels = (2, 3)
        elif model_type == "shape":
            model = self.same_shape
            pos_labels = (1, 3)
        elif model_type == "object":
            model = self.same_object
            pos_labels = (3,)
        else:
            raise ValueError("Invalid model type")

        if dataset_type == "test":
            dataset = self.dataset_test
        elif dataset_type == "train":
            dataset = self.dataset_train
        elif dataset_type == "val":
            dataset = self.dataset_val
        else:
            raise ValueError("Invalid dataset type")

        # model.eval()

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
        )

        with torch.no_grad():
            for test_batch in dataloader:
                var = ltn.Variable("input", test_batch[0])
                pos_mask = torch.zeros_like(test_batch[1], dtype=torch.bool)
                for v in pos_labels:
                    pos_mask = pos_mask | (test_batch[1] == v)
                pos_sat = model(var).value.detach().cpu().numpy()

                if pos_mask.item():
                    if pos_sat > 0.5:
                        true_pos += 1
                    else:
                        false_neg += 1
                else:
                    if pos_sat > 0.5:
                        false_pos += 1
                    else:
                        true_neg += 1

        accuracy = (true_pos + true_neg) / (true_pos + true_neg + false_pos + false_neg)
        precision = (
            true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        )
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        # model.train()

        return true_pos, false_pos, true_neg, false_neg, accuracy, precision, recall, f1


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


class Flatten(torch.nn.Module):
    def forward(self, input):
        return torch.flatten(input, start_dim=1)


class Concept_CNN(torch.nn.Module):
    NAME = "Concept_CNN"

    def __init__(
        self,
        img_channels=1,
        hidden_channels=32,
        concepts=["concept1", "concept2"],
        dropout=0.5,
        img_concept_size=28,
    ):
        super(Concept_CNN, self).__init__()

        self.img_concept_size = img_concept_size
        self.channels = 3
        self.img_channels = img_channels
        self.hidden_channels = hidden_channels
        self.concepts = concepts
        self.output_dim = len(concepts)
        self.unflatten_dim = (3, 7)

        self.backbone1 = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels=self.img_channels,
                out_channels=self.hidden_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Conv2d(
                in_channels=self.hidden_channels,
                out_channels=self.hidden_channels * 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),  # 2*hidden_channels x 7 x 14
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Conv2d(
                in_channels=self.hidden_channels * 2,
                out_channels=self.hidden_channels * 4,
                kernel_size=4,
                stride=2,
                padding=1,
            ),  # 4*hidden_channels x 2 x 7
            torch.nn.ReLU(),
            Flatten(),
            torch.nn.Linear(
                in_features=int(
                    4
                    * self.hidden_channels
                    * self.unflatten_dim[0]
                    * self.unflatten_dim[1]
                    * (3 / 7)
                ),
                out_features=self.output_dim,
            ),
            torch.nn.Softmax(dim=-1),
        )
        # self.backbone2= copy.deepcopy(self.backbone1)

    def forward(self, x, concept):
        if isinstance(x, list):
            x = torch.stack(x, dim=0)
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        out = self.backbone1(x)
        # print("output", out, out.shape)
        concept_arg = self.concepts.index(concept)
        # print("concept_arg", concept_arg)
        return out[:, concept_arg]

    def get_params(self) -> torch.Tensor:
        """
        Returns all the parameters concatenated in a single tensor.
        :return: parameters tensor (??)
        """
        params = []
        for pp in list(self.parameters()):
            params.append(pp.view(-1))
        return torch.cat(params)

    def get_grads(self) -> torch.Tensor:
        """
        Returns all the gradients concatenated in a single tensor.
        :return: gradients tensor (??)
        """
        return torch.cat(self.get_grads_list())

    def get_grads_list(self):
        """
        Returns a list containing the gradients (a tensor for each layer).
        :return: gradients list
        """
        grads = []
        for pp in list(self.parameters()):
            grads.append(pp.grad.view(-1))
        return grads

    def set_params(self, new_params: torch.Tensor) -> None:
        """
        Sets the parameters to a given value.
        :param new_params: concatenated values to be set (??)
        """
        assert new_params.size() == self.get_params().size()
        progress = 0
        for pp in list(self.parameters()):
            cand_params = new_params[
                progress : progress + torch.tensor(pp.size()).prod()
            ].view(pp.size())
            progress += torch.tensor(pp.size()).prod()
            pp.data = cand_params


class Simple_CNN(torch.nn.Module):
    NAME = "Concept_CNN"

    def __init__(
        self,
        img_channels=1,
        hidden_channels=32,
        output_dim=1,
        dropout=0.5,
        img_concept_size=56,
    ):
        super(Simple_CNN, self).__init__()

        self.img_concept_size = img_concept_size
        self.channels = 3
        self.img_channels = img_channels
        self.hidden_channels = hidden_channels
        self.output_dim = output_dim
        self.unflatten_dim = (3, 7)

        self.backbone1 = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels=self.img_channels,
                out_channels=self.hidden_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Conv2d(
                in_channels=self.hidden_channels,
                out_channels=self.hidden_channels * 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),  # 2*hidden_channels x 7 x 14
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Conv2d(
                in_channels=self.hidden_channels * 2,
                out_channels=self.hidden_channels * 4,
                kernel_size=4,
                stride=2,
                padding=1,
            ),  # 4*hidden_channels x 2 x 7
            torch.nn.ReLU(),
            Flatten(),
            torch.nn.Linear(
                in_features=int(
                    4
                    * self.hidden_channels
                    * self.unflatten_dim[0]
                    * self.unflatten_dim[1]
                    # * (3 / 7)
                ),
                out_features=self.output_dim,
            ),
            torch.nn.Sigmoid(),
        )
        # self.backbone2= copy.deepcopy(self.backbone1)

    def forward(self, *x):
        x = list(x)
        if len(x) == 1:
            x = x[0]
        else:
            x = torch.cat(x, dim=-1)
        # print("x", x.shape)
        out = self.backbone1(x)
        # print("concept_arg", concept_arg)
        return out

    def get_params(self) -> torch.Tensor:
        """
        Returns all the parameters concatenated in a single tensor.
        :return: parameters tensor (??)
        """
        params = []
        for pp in list(self.parameters()):
            params.append(pp.view(-1))
        return torch.cat(params)

    def get_grads(self) -> torch.Tensor:
        """
        Returns all the gradients concatenated in a single tensor.
        :return: gradients tensor (??)
        """
        return torch.cat(self.get_grads_list())

    def get_grads_list(self):
        """
        Returns a list containing the gradients (a tensor for each layer).
        :return: gradients list
        """
        grads = []
        for pp in list(self.parameters()):
            grads.append(pp.grad.view(-1))
        return grads

    def set_params(self, new_params: torch.Tensor) -> None:
        """
        Sets the parameters to a given value.
        :param new_params: concatenated values to be set (??)
        """
        assert new_params.size() == self.get_params().size()
        progress = 0
        for pp in list(self.parameters()):
            cand_params = new_params[
                progress : progress + torch.tensor(pp.size()).prod()
            ].view(pp.size())
            progress += torch.tensor(pp.size()).prod()
            pp.data = cand_params

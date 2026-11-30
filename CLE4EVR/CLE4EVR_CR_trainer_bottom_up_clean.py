"""
CLE4EVR Continual Reasoning Trainer - Bottom-Up Strategy

This implementation follows a true bottom-up approach where:
1. Individual color concepts are learned first
2. Individual shape concepts are learned second
3. Relational same_color/same_shape predicates are grounded in individual concepts
4. The same_object predicate is composed from relational predicates

The curriculum progresses from low-level perceptual concepts to high-level relational reasoning.
"""

import ltn
import torch
import torch.nn as nn
import numpy as np
import wandb
from tqdm import tqdm
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

import clevr_dataset


class RecallMode(Enum):
    """Enumeration of available recall weighting strategies."""
    UNIFORM = "uniform"
    LINEAR = "linear"
    EXPONENTIAL = "exponential"


class TrainingMode(Enum):
    """Enumeration of available training curricula."""
    BASELINE = "baseline"
    NAIVE = "naive"
    CONCEPT_GROUPS = "concept_groups"
    INCREMENTAL = "incremental"


@dataclass
class BottomUpConfig:
    """Configuration for the Bottom-Up CR trainer."""
    image_size: int = 28
    seed: int = 42
    learning_rate: float = 3e-4
    epochs_per_stage: int = 50
    batch_size: int = 128
    datapath: str = "clevr_rcnn_pretrained"
    mode: str = "concept_groups"
    wandb_logging: bool = True
    wandb_project: str = "CLE4EVR_BottomUp"
    recall_mode: str = "uniform"
    early_stopping: bool = False
    hidden_channels: int = 64
    dropout: float = 0.5


class Flatten(nn.Module):
    """Flatten layer for use in Sequential models."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(x, start_dim=1)


class ConceptCNN(nn.Module):
    """
    Shared CNN backbone for concept recognition.
    Outputs probability distribution over concepts (colors or shapes).
    """
    def __init__(
        self,
        concepts: List[str],
        img_channels: int = 3,
        hidden_channels: int = 64,
        dropout: float = 0.5
    ):
        super().__init__()
        self.concepts = concepts
        self.num_concepts = len(concepts)
        
        self.backbone = nn.Sequential(
            nn.Conv2d(img_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(hidden_channels * 2, hidden_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            Flatten(),
            nn.Linear(hidden_channels * 4 * 3 * 3, self.num_concepts),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning logits for each concept.
        
        Args:
            x: Input tensor of shape [B, C, H, W] (single object images)
            
        Returns:
            Logits tensor of shape [B, num_concepts]
        """
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        return self.backbone(x)
    
    def get_concept_probability(self, x: torch.Tensor, concept: str) -> torch.Tensor:
        """Get probability for a specific concept using softmax."""
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        concept_idx = self.concepts.index(concept)
        return probs[:, concept_idx]


class RelationalCNN(nn.Module):
    """
    CNN for relational predicates operating on object pairs.
    Takes concatenated pair images as input.
    """
    def __init__(
        self,
        img_channels: int = 3,
        hidden_channels: int = 64,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.backbone = nn.Sequential(
            nn.Conv2d(img_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(hidden_channels * 2, hidden_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            Flatten(),
            nn.Linear(hidden_channels * 4 * 3 * 7, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for object pair images.
        
        Args:
            x: Concatenated pair image [B, C, H, W*2] or individual tensors
            
        Returns:
            Probability tensor of shape [B, 1]
        """
        if isinstance(x, (list, tuple)):
            x = torch.cat(x, dim=-1)
        return self.backbone(x)


class CLE4EVR_CR_trainer_bottom_up_clean:
    """
    Bottom-Up Continual Reasoning trainer for CLE4EVR.
    
    Implements a curriculum that progresses from individual concept recognition
    to relational reasoning, with knowledge recall to prevent forgetting.
    """
    
    # Class constants for concepts
    COLORS = ["red", "gray", "green", "blue", "brown", 
              "purple", "yellow", "cyan", "orange", "pink"]
    SHAPES = ["sphere", "cube", "cylinder", "tetrahedron", "cone",
              "triangular_prism", "pyramid", "toroid", "diamond", "star_prism"]

    # Rules 1-20 are per-object concept rules; rules 21-26 are the relational
    # (same_color/same_shape) and composition (same_object) rules. Later stages
    # depend on the relational rules staying grounded, so the "relational" replay
    # mode always rehearses rules >= REL_RULE_START.
    REL_RULE_START = 21

    def __init__(self, config: Dict):
        """Initialize trainer with configuration dictionary."""
        self._parse_config(config)
        self._setup_device()
        self._setup_ltn_operators()
        self._initialize_predicates()
        self._load_datasets()
        
        if self.wandb_logging:
            wandb.init(project=self.wandb_project, config=config)
    
    def _parse_config(self, config: Dict) -> None:
        """Parse configuration dictionary into instance attributes."""
        self.seed = config.get("seed", 42)
        self.lr = config.get("learning_rate", 3e-4)
        self.epochs = config.get("epochs_per_stage", 50)
        self.batch_size = config.get("batch_size", 128)
        self.datapath = config.get("datapath", "clevr_rcnn_pretrained")
        self.mode = config.get("mode", "concept_groups")
        self.wandb_logging = config.get("wandb_logging", True)
        self.wandb_project = config.get("wandb_project", "CLE4EVR_BottomUp")
        self.recall_mode = config.get("recall_mode", "uniform")
        # How the set of prior-stage rules to rehearse is CHOSEN each batch
        # (orthogonal to recall_mode, which only weights the choice):
        #   "sampled"    - legacy: a weighted sample of size len(new_rules)
        #   "full"       - rehearse every prior rule each batch
        #   "relational" - always rehearse the relational/composition rules
        #                  (>= REL_RULE_START) that later stages depend on, plus
        #                  a small weighted sample of the concept rules
        # "relational" is the default: it prevents the same_shape/same_object
        # collapse that "sampled" causes (the concept rules drown out the few
        # relational rules, which then drift back to chance during composition).
        self.replay_mode = config.get("replay_mode", "relational")
        self.hidden_channels = config.get("hidden_channels", 64)
        self.dropout = config.get("dropout", 0.5)
        
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
    
    def _setup_device(self) -> None:
        """Configure compute device."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ltn.device = self.device
        print(f"Using device: {self.device}")
    
    def _setup_ltn_operators(self) -> None:
        """Initialize LTN fuzzy logic operators."""
        self.And = ltn.Connective(ltn.fuzzy_ops.AndProd())
        self.Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
        self.Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
        self.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
        self.Equiv = ltn.Connective(ltn.fuzzy_ops.Equiv(
            ltn.fuzzy_ops.AndProd(),
            ltn.fuzzy_ops.ImpliesReichenbach()
        ))
        self.Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier="e")
        self.Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier="f")
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
    
    def _initialize_predicates(self) -> None:
        """Initialize all neural predicates."""
        # Shared backbone for color recognition
        self.color_net = ConceptCNN(
            concepts=self.COLORS,
            hidden_channels=self.hidden_channels,
            dropout=self.dropout
        ).to(self.device)
        
        # Shared backbone for shape recognition  
        self.shape_net = ConceptCNN(
            concepts=self.SHAPES,
            hidden_channels=self.hidden_channels,
            dropout=self.dropout
        ).to(self.device)
        
        # Create LTN predicates for each color
        self.color_predicates = {}
        for color in self.COLORS:
            self.color_predicates[color] = ltn.Predicate(
                func=lambda x, c=color: self.color_net.get_concept_probability(x, c)
            )
        
        # Create LTN predicates for each shape
        self.shape_predicates = {}
        for shape in self.SHAPES:
            self.shape_predicates[shape] = ltn.Predicate(
                func=lambda x, s=shape: self.shape_net.get_concept_probability(x, s)
            )
        
        # Relational predicates
        self.same_color_net = RelationalCNN(
            hidden_channels=self.hidden_channels,
            dropout=self.dropout
        ).to(self.device)
        self.same_color = ltn.Predicate(self.same_color_net)
        
        self.same_shape_net = RelationalCNN(
            hidden_channels=self.hidden_channels,
            dropout=self.dropout
        ).to(self.device)
        self.same_shape = ltn.Predicate(self.same_shape_net)
        
        self.same_object_net = RelationalCNN(
            hidden_channels=self.hidden_channels,
            dropout=self.dropout
        ).to(self.device)
        self.same_object = ltn.Predicate(self.same_object_net)
        
        print("Initialized predicates:")
        print(f"  - {len(self.COLORS)} color predicates (shared backbone)")
        print(f"  - {len(self.SHAPES)} shape predicates (shared backbone)")
        print(f"  - 3 relational predicates (same_color, same_shape, same_object)")
    
    def _load_datasets(self) -> None:
        """Load CLE4EVR datasets and create dataloaders."""
        print("Loading datasets...")
        
        self.dataset_train = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="train", full=True
        )
        self.dataset_val = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="validation", full=True
        )
        self.dataset_test = clevr_dataset.CLEVR(
            base_path=self.datapath, task=1, split="test", full=True
        )
        
        self.dataloader_train = torch.utils.data.DataLoader(
            self.dataset_train, batch_size=self.batch_size, shuffle=True
        )
        self.dataloader_val = torch.utils.data.DataLoader(
            self.dataset_val, batch_size=self.batch_size, shuffle=False
        )
        self.dataloader_test = torch.utils.data.DataLoader(
            self.dataset_test, batch_size=self.batch_size, shuffle=False
        )
        
        print(f"  Train: {len(self.dataset_train)} samples")
        print(f"  Val: {len(self.dataset_val)} samples")
        print(f"  Test: {len(self.dataset_test)} samples")
    
    def get_parameters(self) -> List[torch.nn.Parameter]:
        """Get all trainable parameters."""
        return (
            list(self.color_net.parameters()) +
            list(self.shape_net.parameters()) +
            list(self.same_color_net.parameters()) +
            list(self.same_shape_net.parameters()) +
            list(self.same_object_net.parameters())
        )
    
    def _extract_objects_by_attribute(
        self,
        batch_data: Tuple,
        attr_type: str,
        attr_idx: int
    ) -> torch.Tensor:
        """
        Extract individual object images that have a specific attribute.
        
        Args:
            batch_data: Tuple of (images, labels, concepts, ...)
            attr_type: 'color' or 'shape'
            attr_idx: Index of the attribute value
            
        Returns:
            Tensor of object images with the specified attribute
        """
        images = batch_data[0]  # [B, C, H, W*2]
        concepts = batch_data[2]  # [B, 4] - (shape1, color1, shape2, color2)

        # Verified against all 7,866 on-disk metas (target same_colour/same_shape
        # bits, decoded per ood_evaluation.py): colour lives in cols (1,3) and
        # shape in cols (0,2) at accuracy 1.000. The opposite mapping scores 0.503
        # (chance), so the layout is [shape1, colour1, shape2, colour2].
        if attr_type == 'color':
            col1, col2 = 1, 3
        else:  # shape
            col1, col2 = 0, 2
        
        # Extract left objects (first 28 pixels) with matching attribute
        left_mask = concepts[:, col1] == attr_idx
        left_objects = images[left_mask][:, :, :, :28]
        
        # Extract right objects (last 28 pixels) with matching attribute
        right_mask = concepts[:, col2] == attr_idx
        right_objects = images[right_mask][:, :, :, 28:]
        
        if left_objects.shape[0] > 0 and right_objects.shape[0] > 0:
            return torch.cat([left_objects, right_objects], dim=0)
        elif left_objects.shape[0] > 0:
            return left_objects
        elif right_objects.shape[0] > 0:
            return right_objects
        else:
            return torch.empty(0, 3, 28, 28).to(self.device)
    
    def _populate_variables(self, batch_data: Tuple) -> Dict[str, ltn.Variable]:
        """
        Create LTN variables from batch data.
        
        Returns a dictionary containing:
        - Individual object variables for each color/shape
        - Pair variables for relational predicates
        """
        variables = {}
        images = batch_data[0].to(self.device)
        labels = batch_data[1].to(self.device)
        concepts = batch_data[2].to(self.device)
        
        # Full pair variable
        variables['pairs'] = ltn.Variable("pairs", images)
        
        # Variables for color concepts
        for i, color in enumerate(self.COLORS):
            objs = self._extract_objects_by_attribute(batch_data, 'color', i)
            if objs.shape[0] > 0:
                variables[f'color_{color}'] = ltn.Variable(f"{color}_obj", objs.to(self.device))
        
        # Variables for shape concepts
        for i, shape in enumerate(self.SHAPES):
            objs = self._extract_objects_by_attribute(batch_data, 'shape', i)
            if objs.shape[0] > 0:
                variables[f'shape_{shape}'] = ltn.Variable(f"{shape}_obj", objs.to(self.device))
        
        # Variables for relational predicates based on labels
        # Label mapping: 0=diff_color&diff_shape, 1=same_shape, 2=same_color, 3=both
        same_color_mask = (labels == 2) | (labels == 3)
        diff_color_mask = (labels == 0) | (labels == 1)
        same_shape_mask = (labels == 1) | (labels == 3)
        diff_shape_mask = (labels == 0) | (labels == 2)
        same_object_mask = labels == 3
        diff_object_mask = labels != 3
        
        if same_color_mask.sum() > 0:
            variables['same_color_pairs'] = ltn.Variable("same_color", images[same_color_mask])
        if diff_color_mask.sum() > 0:
            variables['diff_color_pairs'] = ltn.Variable("diff_color", images[diff_color_mask])
        if same_shape_mask.sum() > 0:
            variables['same_shape_pairs'] = ltn.Variable("same_shape", images[same_shape_mask])
        if diff_shape_mask.sum() > 0:
            variables['diff_shape_pairs'] = ltn.Variable("diff_shape", images[diff_shape_mask])
        if same_object_mask.sum() > 0:
            variables['same_object_pairs'] = ltn.Variable("same_obj", images[same_object_mask])
        if diff_object_mask.sum() > 0:
            variables['diff_object_pairs'] = ltn.Variable("diff_obj", images[diff_object_mask])
        
        return variables
    
    def _build_rule_mapping(self, variables: Dict) -> Dict[int, Tuple]:
        """
        Build the mapping of rule indices to (variable, condition) pairs.
        
        Rule Structure (Total: 26 rules):
        - Rules 1-10:  Color recognition (positive)
        - Rules 11-20: Shape recognition (positive)
        - Rules 21-22: Same color relational (pos/neg)
        - Rules 23-24: Same shape relational (pos/neg)
        - Rules 25-26: Same object composition (pos/neg)
        """
        rule_mapping = {}
        rule_idx = 1
        
        # Color recognition rules (1-10)
        for i, color in enumerate(self.COLORS):
            var_key = f'color_{color}'
            if var_key in variables:
                rule_mapping[rule_idx] = (
                    variables[var_key],
                    lambda x, c=color: self.color_predicates[c](x)
                )
            rule_idx += 1
        
        # Shape recognition rules (11-20)
        for i, shape in enumerate(self.SHAPES):
            var_key = f'shape_{shape}'
            if var_key in variables:
                rule_mapping[rule_idx] = (
                    variables[var_key],
                    lambda x, s=shape: self.shape_predicates[s](x)
                )
            rule_idx += 1
        
        # Same color relational rules (21-22)
        if 'same_color_pairs' in variables:
            rule_mapping[21] = (
                variables['same_color_pairs'],
                lambda x: self.same_color(x)
            )
        if 'diff_color_pairs' in variables:
            rule_mapping[22] = (
                variables['diff_color_pairs'],
                lambda x: self.Not(self.same_color(x))
            )
        
        # Same shape relational rules (23-24)
        if 'same_shape_pairs' in variables:
            rule_mapping[23] = (
                variables['same_shape_pairs'],
                lambda x: self.same_shape(x)
            )
        if 'diff_shape_pairs' in variables:
            rule_mapping[24] = (
                variables['diff_shape_pairs'],
                lambda x: self.Not(self.same_shape(x))
            )
        
        # Same object composition rules (25-26)
        if 'pairs' in variables:
            rule_mapping[25] = (
                variables['pairs'],
                lambda x: self.Implies(
                    self.And(self.same_shape(x), self.same_color(x)),
                    self.same_object(x)
                )
            )
            rule_mapping[26] = (
                variables['pairs'],
                lambda x: self.Implies(
                    self.Or(self.Not(self.same_shape(x)), self.Not(self.same_color(x))),
                    self.Not(self.same_object(x))
                )
            )
        
        return rule_mapping
    
    def _get_recall_weights(self, old_rules: List[int]) -> np.ndarray:
        """Compute recall weights based on the selected mode."""
        n = len(old_rules)
        if self.recall_mode == "uniform":
            weights = np.ones(n)
        elif self.recall_mode == "linear":
            weights = np.arange(1, n + 1, dtype=float)
        elif self.recall_mode == "exponential":
            weights = np.power(2.0, np.arange(n))
        else:
            weights = np.ones(n)

        return weights / weights.sum()

    def _select_recall(self, old_rules: List[int], new_rules: List[int]) -> List[int]:
        """Choose which prior-stage rules to rehearse this batch (see replay_mode).

        The default "relational" mode always keeps the relational/composition
        rules (>= REL_RULE_START) — the ones later stages depend on — and adds a
        small weighted sample of concept rules, so the antecedent predicates
        (same_color/same_shape) do not drift back to chance during composition.
        """
        old = list(old_rules)

        if self.replay_mode == "full":
            return old

        if self.replay_mode == "relational":
            relational = [r for r in old if r >= self.REL_RULE_START]
            concept = [r for r in old if r < self.REL_RULE_START]
            k = min(len(new_rules), len(concept))
            if k > 0:
                weights = self._get_recall_weights(concept)
                concept = list(
                    np.random.choice(concept, size=k, replace=False, p=weights)
                )
            else:
                concept = []
            return relational + concept

        # "sampled" (legacy behaviour): a weighted sample of size len(new_rules)
        if len(old) > len(new_rules):
            weights = self._get_recall_weights(old)
            return list(
                np.random.choice(old, size=len(new_rules), replace=False, p=weights)
            )
        return old
    
    def calculate_rules(
        self,
        batch_data: Tuple,
        new_rules: List[int],
        old_rules: Optional[List[int]] = None
    ) -> Tuple[torch.Tensor, List]:
        """
        Calculate satisfaction of rules for the current batch.
        
        Args:
            batch_data: Batch from dataloader
            new_rules: List of rule indices to train in current stage
            old_rules: List of rule indices from previous stages (for recall)
            
        Returns:
            (aggregated_satisfaction, list_of_rule_satisfactions)
        """
        variables = self._populate_variables(batch_data)
        rule_mapping = self._build_rule_mapping(variables)
        rules = []
        
        # Add recalled rules from previous stages
        if old_rules:
            recalled = self._select_recall(old_rules, new_rules)

            for rule_idx in recalled:
                if rule_idx in rule_mapping:
                    var, condition = rule_mapping[rule_idx]
                    rules.append(self.Forall(var, condition(var)))
        
        # Add new rules for current stage
        for rule_idx in new_rules:
            if rule_idx in rule_mapping:
                var, condition = rule_mapping[rule_idx]
                rules.append(self.Forall(var, condition(var)))
        
        if not rules:
            # Return neutral satisfaction if no rules apply
            return torch.tensor(0.5, device=self.device), []
        
        sat_level = self.SatAgg(*rules)
        return sat_level, rules
    
    def train_stage(
        self,
        new_rules: List[int],
        old_rules: Optional[List[int]] = None,
        stage_name: str = ""
    ) -> Tuple[float, float]:
        """
        Train one stage of the curriculum.
        
        Args:
            new_rules: Rule indices for this stage
            old_rules: Rule indices to recall from previous stages
            stage_name: Name for logging
            
        Returns:
            (final_train_sat, final_val_sat)
        """
        self.optimizer = torch.optim.Adam(self.get_parameters(), lr=self.lr)
        
        val_sat = 0.0
        pbar = tqdm(range(self.epochs), desc=f"Stage: {stage_name}")
        
        for epoch in range(self.epochs):
            epoch_sats = []
            
            for batch_data in self.dataloader_train:
                self.optimizer.zero_grad()
                
                sat_level, rules = self.calculate_rules(
                    batch_data, new_rules=new_rules, old_rules=old_rules
                )
                
                loss = 1 - sat_level
                loss.backward()
                self.optimizer.step()
                
                epoch_sats.append(sat_level.item())
            
            train_sat = np.mean(epoch_sats)
            
            # Validation every 5 epochs
            if epoch % 5 == 0:
                val_sat = self._validate(new_rules, old_rules)
            
            pbar.set_postfix({
                'train_sat': f'{train_sat:.4f}',
                'val_sat': f'{val_sat:.4f}'
            })
            pbar.update(1)
            
            if self.wandb_logging:
                wandb.log({
                    f"{stage_name}/train_sat": train_sat,
                    f"{stage_name}/val_sat": val_sat,
                    f"{stage_name}/epoch": epoch,
                })
        
        pbar.close()
        return train_sat, val_sat
    
    def _validate(
        self,
        new_rules: List[int],
        old_rules: Optional[List[int]] = None
    ) -> float:
        """Compute validation satisfaction."""
        self.color_net.eval()
        self.shape_net.eval()
        self.same_color_net.eval()
        self.same_shape_net.eval()
        self.same_object_net.eval()
        
        val_sats = []
        with torch.no_grad():
            for batch_data in self.dataloader_val:
                sat_level, _ = self.calculate_rules(
                    batch_data, new_rules=new_rules, old_rules=old_rules
                )
                val_sats.append(sat_level.item())
        
        self.color_net.train()
        self.shape_net.train()
        self.same_color_net.train()
        self.same_shape_net.train()
        self.same_object_net.train()
        
        return np.mean(val_sats)
    
    def test_predicates(self) -> Dict[str, float]:
        """
        Evaluate all predicates on test set.
        
        Returns:
            Dictionary of metrics for each predicate type.
        """
        self.color_net.eval()
        self.shape_net.eval()
        self.same_color_net.eval()
        self.same_shape_net.eval()
        self.same_object_net.eval()
        
        metrics = {
            'same_color_pos': [], 'same_color_neg': [],
            'same_shape_pos': [], 'same_shape_neg': [],
            'same_object_pos': [], 'same_object_neg': []
        }
        
        with torch.no_grad():
            for batch_data in self.dataloader_test:
                images = batch_data[0].to(self.device)
                labels = batch_data[1].to(self.device)
                
                # Same color evaluation
                color_pred = self.same_color_net(images).squeeze()
                same_color_mask = (labels == 2) | (labels == 3)
                if same_color_mask.sum() > 0:
                    metrics['same_color_pos'].extend(color_pred[same_color_mask].cpu().tolist())
                if (~same_color_mask).sum() > 0:
                    metrics['same_color_neg'].extend((1 - color_pred[~same_color_mask]).cpu().tolist())
                
                # Same shape evaluation
                shape_pred = self.same_shape_net(images).squeeze()
                same_shape_mask = (labels == 1) | (labels == 3)
                if same_shape_mask.sum() > 0:
                    metrics['same_shape_pos'].extend(shape_pred[same_shape_mask].cpu().tolist())
                if (~same_shape_mask).sum() > 0:
                    metrics['same_shape_neg'].extend((1 - shape_pred[~same_shape_mask]).cpu().tolist())
                
                # Same object evaluation
                object_pred = self.same_object_net(images).squeeze()
                same_object_mask = labels == 3
                if same_object_mask.sum() > 0:
                    metrics['same_object_pos'].extend(object_pred[same_object_mask].cpu().tolist())
                if (~same_object_mask).sum() > 0:
                    metrics['same_object_neg'].extend((1 - object_pred[~same_object_mask]).cpu().tolist())
        
        # Compute mean metrics
        results = {}
        for key, values in metrics.items():
            results[f'mean_{key}'] = np.mean(values) if values else 0.0
        
        # Compute accuracy
        results['same_color_acc'] = (
            np.mean(metrics['same_color_pos'] + metrics['same_color_neg'])
            if metrics['same_color_pos'] or metrics['same_color_neg'] else 0.0
        )
        results['same_shape_acc'] = (
            np.mean(metrics['same_shape_pos'] + metrics['same_shape_neg'])
            if metrics['same_shape_pos'] or metrics['same_shape_neg'] else 0.0
        )
        results['same_object_acc'] = (
            np.mean(metrics['same_object_pos'] + metrics['same_object_neg'])
            if metrics['same_object_pos'] or metrics['same_object_neg'] else 0.0
        )
        
        self.color_net.train()
        self.shape_net.train()
        self.same_color_net.train()
        self.same_shape_net.train()
        self.same_object_net.train()
        
        return results
    
    def train_all(self) -> Dict[str, float]:
        """
        Execute the full training curriculum based on the selected mode.
        
        Curriculum Modes:
        - baseline: Train all rules simultaneously
        - naive: Train in stages without recall
        - concept_groups: Train concept groups with recall
        - incremental: Train individual concepts incrementally
        
        Returns:
            Final test metrics dictionary.
        """
        print(f"\n{'='*60}")
        print(f"Starting Bottom-Up Continual Reasoning Training")
        print(f"Mode: {self.mode}")
        print(f"{'='*60}\n")
        
        # Define rule groups
        color_rules = list(range(1, 11))      # Rules 1-10
        shape_rules = list(range(11, 21))     # Rules 11-20
        rel_color_rules = [21, 22]            # Rules 21-22
        rel_shape_rules = [23, 24]            # Rules 23-24
        composition_rules = [25, 26]          # Rules 25-26
        all_rules = list(range(1, 27))
        
        if self.mode == "baseline":
            # Train everything at once
            self.train_stage(new_rules=all_rules, stage_name="all")
            
        elif self.mode == "naive":
            # Sequential stages without recall
            self.train_stage(new_rules=color_rules, stage_name="colors")
            self.train_stage(new_rules=shape_rules, stage_name="shapes")
            self.train_stage(new_rules=rel_color_rules, stage_name="rel_color")
            self.train_stage(new_rules=rel_shape_rules, stage_name="rel_shape")
            self.train_stage(new_rules=composition_rules, stage_name="composition")
            
        elif self.mode == "concept_groups":
            # Train concept groups with recall (recommended)
            learned = []
            
            # Stage 1: Learn individual colors
            self.train_stage(new_rules=color_rules, stage_name="colors")
            learned.extend(color_rules)
            
            # Stage 2: Learn individual shapes with color recall
            self.train_stage(
                new_rules=shape_rules,
                old_rules=learned.copy(),
                stage_name="shapes"
            )
            learned.extend(shape_rules)
            
            # Stage 3: Learn same_color relational predicate
            self.train_stage(
                new_rules=rel_color_rules,
                old_rules=learned.copy(),
                stage_name="rel_color"
            )
            learned.extend(rel_color_rules)
            
            # Stage 4: Learn same_shape relational predicate
            self.train_stage(
                new_rules=rel_shape_rules,
                old_rules=learned.copy(),
                stage_name="rel_shape"
            )
            learned.extend(rel_shape_rules)
            
            # Stage 5: Learn same_object composition
            self.train_stage(
                new_rules=composition_rules,
                old_rules=learned.copy(),
                stage_name="composition"
            )
            
        elif self.mode == "incremental":
            # Most granular: one concept at a time
            learned = []
            
            # Colors one by one
            for i, color in enumerate(self.COLORS):
                self.train_stage(
                    new_rules=[i + 1],
                    old_rules=learned.copy() if learned else None,
                    stage_name=f"color_{color}"
                )
                learned.append(i + 1)
            
            # Shapes one by one
            for i, shape in enumerate(self.SHAPES):
                self.train_stage(
                    new_rules=[i + 11],
                    old_rules=learned.copy(),
                    stage_name=f"shape_{shape}"
                )
                learned.append(i + 11)
            
            # Relational and composition rules
            for rule_idx, name in [(21, "same_color_pos"), (22, "same_color_neg"),
                                    (23, "same_shape_pos"), (24, "same_shape_neg"),
                                    (25, "same_object_pos"), (26, "same_object_neg")]:
                self.train_stage(
                    new_rules=[rule_idx],
                    old_rules=learned.copy(),
                    stage_name=name
                )
                learned.append(rule_idx)
        else:
            raise ValueError(f"Unknown training mode: {self.mode}")
        
        # Final evaluation
        print("\n" + "="*60)
        print("Final Evaluation on Test Set")
        print("="*60)
        
        test_metrics = self.test_predicates()
        
        print(f"\nSame Color - Acc: {test_metrics['same_color_acc']:.4f}")
        print(f"  Positive: {test_metrics['mean_same_color_pos']:.4f}")
        print(f"  Negative: {test_metrics['mean_same_color_neg']:.4f}")
        
        print(f"\nSame Shape - Acc: {test_metrics['same_shape_acc']:.4f}")
        print(f"  Positive: {test_metrics['mean_same_shape_pos']:.4f}")
        print(f"  Negative: {test_metrics['mean_same_shape_neg']:.4f}")
        
        print(f"\nSame Object - Acc: {test_metrics['same_object_acc']:.4f}")
        print(f"  Positive: {test_metrics['mean_same_object_pos']:.4f}")
        print(f"  Negative: {test_metrics['mean_same_object_neg']:.4f}")
        
        if self.wandb_logging:
            wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
            wandb.finish()
        
        return test_metrics


def main():
    """Main entry point for training."""
    import time
    
    config = {
        "image_size": 28,
        "seed": int(time.time()),
        "learning_rate": 3e-4,
        "epochs_per_stage": 50,
        "batch_size": 128,
        "datapath": "clevr_rcnn_pretrained",
        "mode": "concept_groups",  # Options: baseline, naive, concept_groups, incremental
        "wandb_logging": True,
        "wandb_project": "CLE4EVR_BottomUp_Clean",
        "recall_mode": "uniform",  # Options: uniform, linear, exponential
        "replay_mode": "relational",  # Options: relational (default), full, sampled(legacy)
        "hidden_channels": 64,
        "dropout": 0.5,
    }
    
    trainer = CLE4EVR_CR_trainer_bottom_up_clean(config)
    metrics = trainer.train_all()
    
    return metrics


if __name__ == "__main__":
    main()





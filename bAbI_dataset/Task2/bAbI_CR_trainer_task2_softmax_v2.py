"""
bAbI Task 2 Trainer - LTN Function Architecture with Softmax Location AND Softmax Carrying

Key Design:
1. at(entity, location) → LTN Function using LocationNN with softmax output
   - LocationNN outputs 6-dim softmax over locations
   - at() returns probability at the specified location index
2. carrying(object, person_idx) → LTN Function using CarryingNN with softmax output
   - CarryingNN outputs 4-dim softmax over people
   - carrying() returns probability at the specified person index
3. Loss = 1 - sat, where sat is the aggregated KB satisfiability
"""

import ltn
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# ============================================================================
# NEURAL NETWORK ARCHITECTURES
# ============================================================================

class LocationNN(nn.Module):
    """
    LocationNN: Concept-style neural network for location prediction.
    
    Takes entity embedding and location index, returns probability at that location.
    Output layer is 6-dim softmax over locations.
    
    Used by:
    - at() LTN Function: at(entity, location_idx) → probability at location_idx
    - where_is(): get full softmax output, use argmax
    """
    
    LOCATION_NAMES = ['kitchen', 'bedroom', 'garden', 'bathroom', 'office', 'hallway']
    LOCATION_TO_IDX = {name: idx for idx, name in enumerate(LOCATION_NAMES)}
    
    def __init__(self, input_size: int, hidden_sizes: List[int], num_locations: int = 6):
        super().__init__()
        
        # Build layers: entity embedding → hidden layers → 6-dim softmax
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ELU())
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, num_locations))
        # Note: Softmax applied in forward for numerical stability
        
        self.net = nn.Sequential(*layers)
        self.num_locations = num_locations
    
    def forward(self, entity: torch.Tensor, location_idx: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass with two modes:
        1. If location_idx is None: return full 6-dim softmax (for where_is)
        2. If location_idx is provided: return probability at that index (for at() LTN Function)
        
        Args:
            entity: Entity embedding tensor
            location_idx: Optional scalar index tensor (0-5)
            
        Returns:
            If location_idx is None: Tensor of shape (batch_size, 6) with probabilities
            If location_idx provided: Tensor of shape (batch_size,) with probability at index
        """
        if entity.dim() == 1:
            entity = entity.unsqueeze(0)
        
        logits = self.net(entity)
        probs = F.softmax(logits, dim=-1)
        
        # If no location index provided, return full softmax output
        if location_idx is None:
            return probs
        
        # Otherwise, return probability at the specified location index
        if location_idx.dim() == 0:
            location_idx = location_idx.unsqueeze(0)
        if location_idx.dim() == 1:
            location_idx = location_idx.unsqueeze(-1)
        
        idx = location_idx.long()
        return torch.gather(probs, dim=-1, index=idx).squeeze(-1)


class CarryingNN(nn.Module):
    """
    CarryingNN: Concept-style neural network for carrier prediction.
    
    Takes object embedding and person index, returns probability that person is carrying.
    Output layer is 4-dim softmax over people.
    
    Used by:
    - carrying() LTN Function: carrying(object, person_idx) → probability at person_idx
    - who_carries(): get full softmax output, use argmax
    """
    
    PEOPLE_NAMES = ['John', 'Mary', 'Sandra', 'Daniel']
    PERSON_TO_IDX = {name: idx for idx, name in enumerate(PEOPLE_NAMES)}
    
    def __init__(self, input_size: int, hidden_sizes: List[int], num_people: int = 4):
        super().__init__()
        
        # Build layers: object embedding → hidden layers → 4-dim softmax
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ELU())
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, num_people))
        # Note: Softmax applied in forward for numerical stability
        
        self.net = nn.Sequential(*layers)
        self.num_people = num_people
    
    def forward(self, obj: torch.Tensor, person_idx: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass with two modes:
        1. If person_idx is None: return full 4-dim softmax (for who_carries)
        2. If person_idx is provided: return probability at that index (for carrying() LTN Function)
        
        Args:
            obj: Object embedding tensor
            person_idx: Optional scalar index tensor (0-3)
            
        Returns:
            If person_idx is None: Tensor of shape (batch_size, 4) with probabilities
            If person_idx provided: Tensor of shape (batch_size,) with probability at index
        """
        if obj.dim() == 1:
            obj = obj.unsqueeze(0)
        
        logits = self.net(obj)
        probs = F.softmax(logits, dim=-1)
        
        # If no person index provided, return full softmax output
        if person_idx is None:
            return probs
        
        # Otherwise, return probability at the specified person index
        if person_idx.dim() == 0:
            person_idx = person_idx.unsqueeze(0)
        if person_idx.dim() == 1:
            person_idx = person_idx.unsqueeze(-1)
        
        idx = person_idx.long()
        return torch.gather(probs, dim=-1, index=idx).squeeze(-1)


# ============================================================================
# MAIN TRAINER CLASS
# ============================================================================

class bAbI_Task2_Trainer:
    """
    Task 2 trainer using LTN Function architecture with softmax for both location and carrying.
    
    Functions/Predicates:
    - at(entity, location) → LTN Function using LocationNN (softmax output)
    - carrying(object, person_idx) → LTN Function using CarryingNN (softmax output)
    
    Key Design:
    - LocationNN outputs 6-dim softmax over locations
    - CarryingNN outputs 4-dim softmax over people
    - at() returns probability at the specified location index
    - carrying() returns probability at the specified person index
    - Loss = 1 - sat, where sat is the aggregated KB satisfiability
    - KB rules are built from story data and evaluated with SatAgg
    """
    
    # Location mapping (must match LocationNN)
    LOCATION_NAMES = ['kitchen', 'bedroom', 'garden', 'bathroom', 'office', 'hallway']
    LOCATION_TO_IDX = {name: idx for idx, name in enumerate(LOCATION_NAMES)}
    
    # People mapping (must match CarryingNN)
    PEOPLE_NAMES = ['John', 'Mary', 'Sandra', 'Daniel']
    PERSON_TO_IDX = {name: idx for idx, name in enumerate(PEOPLE_NAMES)}
    
    def __init__(self, config: dict):
        # Configuration
        self.emb_size = config["embedding_size"]
        self.emb_type = config["embedding_type"]
        self.seed = config["seed"]
        self.hidden_sizes = config.get("hidden_sizes", [32, 32])
        self.carrying_hidden_sizes = config.get("carrying_hidden_sizes", [32, 32])
        self.lr = config["learning_rate"]
        self.weight_decay = config["weight_decay"]
        self.epochs = config["epochs_per_stage"]
        self.datapath = config["datapath"]
        self.mode = config["mode"]
        self.wandb_logging = config["wandb_logging"]
        self.recall_mode = config["recall_mode"]
        self.early_stopping = config["early_stopping"]

        # CR axis-refinement knobs (defaults preserve original behaviour).
        # transport_implication controls the fuzzy implication used by the
        # transport rule only; the rest of the KB still uses Reichenbach.
        # stage_granularity controls the chunking of the continual/naive
        # curriculum: one sentence per stage vs one where_is-segment per stage.
        self.transport_implication = config.get("transport_implication", "reichenbach")
        self.stage_granularity = config.get("stage_granularity", "sentence")

        _implies_ops = {
            "reichenbach": ltn.fuzzy_ops.ImpliesReichenbach,
            "lukasiewicz": ltn.fuzzy_ops.ImpliesLuk,
        }
        if self.transport_implication not in _implies_ops:
            raise ValueError(
                f"transport_implication must be one of {list(_implies_ops)}; "
                f"got {self.transport_implication!r}"
            )
        if self.stage_granularity not in ("sentence", "where_is_segment"):
            raise ValueError(
                f"stage_granularity must be 'sentence' or 'where_is_segment'; "
                f"got {self.stage_granularity!r}"
            )

        # Device - use CUDA when available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Set seeds
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if self.wandb_logging and WANDB_AVAILABLE:
            wandb.init(project="bAbI_Task2_Softmax_v2", config=config)

        # LTN operators
        self.And = ltn.Connective(ltn.fuzzy_ops.AndProd())
        self.Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
        self.Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
        self.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
        self.Equiv = ltn.Connective(ltn.fuzzy_ops.Equiv(
            and_op=ltn.fuzzy_ops.AndProd(),
            implies_op=ltn.fuzzy_ops.ImpliesReichenbach()
        ))

        # Transport-rule-specific connectives (axis-refinement target).
        _TransportImpliesCls = _implies_ops[self.transport_implication]
        self.TransportImplies = ltn.Connective(_TransportImpliesCls())
        self.TransportEquiv = ltn.Connective(ltn.fuzzy_ops.Equiv(
            and_op=ltn.fuzzy_ops.AndProd(),
            implies_op=_TransportImpliesCls()
        ))

        self.Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier="f")
        self.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

        self.initialize_constants_and_predicates()
    
    def initialize_constants_and_predicates(self):
        """Initialize all constants and predicates."""
        self.create_constants()
        self.create_predicates()
    
    def create_constants(self):
        """Create LTN constants for people, objects, locations, and person indices."""
        if self.emb_type == "random":
            np.random.seed(self.seed)
            
            # People constants (embeddings)
            self.John = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            self.Mary = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            self.Sandra = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            self.Daniel = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            
            self.people = {
                "John": self.John,
                "Mary": self.Mary,
                "Sandra": self.Sandra,
                "Daniel": self.Daniel,
            }
            
            # Object constants (embeddings)
            self.football = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            self.apple = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            self.milk = ltn.Constant(torch.rand((self.emb_size,), device=self.device), trainable=True)
            
            self.objects = {
                "football": self.football,
                "apple": self.apple,
                "milk": self.milk,
            }
            
        elif self.emb_type == "one_hot":
            # All entities use 7-dimensional one-hot (4 people + 3 objects)
            # People: indices 0-3
            self.John = ltn.Constant(torch.tensor([1., 0., 0., 0., 0., 0., 0.], device=self.device), trainable=False)
            self.Mary = ltn.Constant(torch.tensor([0., 1., 0., 0., 0., 0., 0.], device=self.device), trainable=False)
            self.Sandra = ltn.Constant(torch.tensor([0., 0., 1., 0., 0., 0., 0.], device=self.device), trainable=False)
            self.Daniel = ltn.Constant(torch.tensor([0., 0., 0., 1., 0., 0., 0.], device=self.device), trainable=False)
            
            self.people = {
                "John": self.John,
                "Mary": self.Mary,
                "Sandra": self.Sandra,
                "Daniel": self.Daniel,
            }
            
            # Objects: indices 4-6
            self.football = ltn.Constant(torch.tensor([0., 0., 0., 0., 1., 0., 0.], device=self.device), trainable=False)
            self.apple = ltn.Constant(torch.tensor([0., 0., 0., 0., 0., 1., 0.], device=self.device), trainable=False)
            self.milk = ltn.Constant(torch.tensor([0., 0., 0., 0., 0., 0., 1.], device=self.device), trainable=False)
            
            self.objects = {
                "football": self.football,
                "apple": self.apple,
                "milk": self.milk,
            }
        
        # Combined entities dict for easy lookup
        self.entities = {**self.people, **self.objects}
        
        # Location constants as scalar indices (used by at() LTN Function)
        self.kitchen = ltn.Constant(torch.tensor([0], device=self.device), trainable=False)
        self.bedroom = ltn.Constant(torch.tensor([1], device=self.device), trainable=False)
        self.garden = ltn.Constant(torch.tensor([2], device=self.device), trainable=False)
        self.bathroom = ltn.Constant(torch.tensor([3], device=self.device), trainable=False)
        self.office = ltn.Constant(torch.tensor([4], device=self.device), trainable=False)
        self.hallway = ltn.Constant(torch.tensor([5], device=self.device), trainable=False)
        
        self.locations = {
            "kitchen": self.kitchen,
            "bedroom": self.bedroom,
            "garden": self.garden,
            "bathroom": self.bathroom,
            "office": self.office,
            "hallway": self.hallway,
        }
        
        # Person constants as scalar indices (used by carrying() LTN Function)
        self.John_idx = ltn.Constant(torch.tensor([0], device=self.device), trainable=False)
        self.Mary_idx = ltn.Constant(torch.tensor([1], device=self.device), trainable=False)
        self.Sandra_idx = ltn.Constant(torch.tensor([2], device=self.device), trainable=False)
        self.Daniel_idx = ltn.Constant(torch.tensor([3], device=self.device), trainable=False)
        
        self.person_indices = {
            "John": self.John_idx,
            "Mary": self.Mary_idx,
            "Sandra": self.Sandra_idx,
            "Daniel": self.Daniel_idx,
        }
    
    def create_predicates(self):
        """Create at() and carrying() LTN Functions."""
        # NOTE: do NOT re-seed torch here. Seeding is done once in __init__ so the
        # full run is reproducible. Re-seeding per story would collapse all stories
        # to identical initializations, making runs deterministic regardless of seed.

        # LocationNN instance - single instance used by both at() and where_is()
        self.location_nn = LocationNN(
            input_size=self.emb_size,
            hidden_sizes=self.hidden_sizes,
            num_locations=len(self.LOCATION_NAMES)
        ).to(self.device)
        
        # Wrap the same LocationNN instance as LTN Function for KB rules
        # at(entity, location_idx) → probability at location_idx
        self.at = ltn.Function(self.location_nn)
        
        # CarryingNN instance - single instance used by both carrying() and who_carries()
        self.carrying_nn = CarryingNN(
            input_size=self.emb_size,
            hidden_sizes=self.carrying_hidden_sizes,
            num_people=len(self.PEOPLE_NAMES)
        ).to(self.device)
        
        # Wrap the same CarryingNN instance as LTN Function for KB rules
        # carrying(object, person_idx) → probability at person_idx
        self.carrying = ltn.Function(self.carrying_nn)
    
    def populate_variables(self):
        """Create LTN Variables for quantified global rules."""
        # People variable (embeddings for at() predicate)
        self.People = ltn.Variable(
            "people",
            torch.stack([p.value for p in self.people.values()]).to(self.device)
        )
        # Objects variable (embeddings)
        self.Objects = ltn.Variable(
            "objects", 
            torch.stack([o.value for o in self.objects.values()]).to(self.device)
        )
        # Locations variable (indices, not embeddings)
        self.Locations = ltn.Variable(
            "locations",
            torch.stack([l.value for l in self.locations.values()]).to(self.device)
        )
        # Person indices variable (indices for carrying() predicate)
        self.PersonIndices = ltn.Variable(
            "person_indices",
            torch.stack([p.value for p in self.person_indices.values()]).to(self.device)
        )
    
    def where_is(self, entity) -> str:
        """
        Predict the most likely location for an entity.
        
        Uses the same location_nn instance as self.at LTN Function.
        Gets full softmax output and returns location with highest probability.
        
        Args:
            entity: LTN Constant or entity name string
            
        Returns:
            Location name with highest probability
        """
        if isinstance(entity, str):
            entity = self.entities[entity]
        
        # Use same location_nn instance as self.at (no location_idx = full softmax)
        probs = self.location_nn(entity.value)
        idx = torch.argmax(probs, dim=-1).item()
        return self.LOCATION_NAMES[idx]
    
    def who_carries(self, obj) -> str:
        """
        Predict who is carrying an object.
        
        Uses the same carrying_nn instance as self.carrying LTN Function.
        Gets full softmax output and returns person with highest probability.
        
        Args:
            obj: LTN Constant or object name string
            
        Returns:
            Person name with highest probability of carrying the object
        """
        if isinstance(obj, str):
            obj = self.objects[obj]
        
        # Use same carrying_nn instance as self.carrying (no person_idx = full softmax)
        probs = self.carrying_nn(obj.value)
        idx = torch.argmax(probs, dim=-1).item()
        return self.PEOPLE_NAMES[idx]
    
    # ========================================================================
    # STORY PARSING
    # ========================================================================
    
    def create_story_lists(self, txt_rules: str):
        """
        Parse story text into executable rule strings and questions.
        
        Generates:
        - KB_rules: List of executable rule strings for LTN KB
          e.g., "self.at(self.John, self.kitchen)" or "self.carrying(self.milk, self.Mary_idx)"
        - KB_qa: [(query_entity, answer_location), ...]
        """
        self.KB_rules = []
        self.KB_qa = []
        
        for line in txt_rules.splitlines():
            line = line.strip()
            if not line:
                continue
            
            # Remove line number prefix
            parts = line.split(' ', 1)
            if len(parts) == 2 and parts[0].isdigit():
                line = parts[1]
            
            # Parse at(entity, location) → at() LTN Function rule
            if line.startswith("at("):
                content = line[3:-1]  # Remove "at(" and ")"
                entity, location = content.split(',')
                entity = entity.strip()
                location = location.strip()
                # Generate executable rule string for LTN KB
                rule = f"self.at(self.{entity}, self.{location})"
                self.KB_rules.append(rule)
            
            # Parse carrying(person, object) → carrying LTN Function rule
            # Note: Input format is carrying(person, object) but we transform to carrying(object, person_idx)
            elif line.startswith("carrying("):
                content = line[9:-1]  # Remove "carrying(" and ")"
                person, obj = content.split(',')
                person = person.strip()
                obj = obj.strip()
                # Generate executable rule string with new argument order: carrying(object, person_idx)
                rule = f"self.carrying(self.{obj}, self.{person}_idx)"
                self.KB_rules.append(rule)
            
            # Parse Not(carrying(person, object)) → Not(carrying) rule
            elif line.startswith("Not(carrying("):
                content = line[13:-2]  # Remove "Not(carrying(" and "))"
                person, obj = content.split(',')
                person = person.strip()
                obj = obj.strip()
                # Generate executable rule string with Not and new argument order
                rule = f"self.Not(self.carrying(self.{obj}, self.{person}_idx))"
                self.KB_rules.append(rule)
            
            # Parse where_is(object), location
            elif line.startswith("where_is("):
                query_part, answer = line.split("), ")
                entity = query_part[9:]  # Remove "where_is("
                self.KB_qa.append((entity.strip(), answer.strip()))
        
        return self.KB_rules, self.KB_qa
    
    # ========================================================================
    # KNOWLEDGE BASE RULES AND SATISFIABILITY
    # ========================================================================
    
    def calculate_rules(self, new_rules_list: List[str], old_rules_list: Optional[List[str]] = None):
        """
        Calculate KB satisfiability from rule strings.
        
        Args:
            new_rules_list: List of executable rule strings for current stage
            old_rules_list: Optional list of rule strings from previous stages (for recall)
            
        Returns:
            sat: Aggregated satisfiability of all rules
            rules: Dict mapping rule strings to their satisfaction values
        """
        rules = {}
        
        # Evaluate current story rules
        for rule_str in new_rules_list:
            result = eval(rule_str)
            if hasattr(result, 'value'):
                rules[rule_str] = result.value
            else:
                rules[rule_str] = result
        
        # Recalled rules from previous stages (curriculum learning)
        # Sample size includes 4 transport rules to balance the KB
        if old_rules_list:
            num_transport_rules = 4
            recalled_rules = self._sample_recall_rules(old_rules_list, len(new_rules_list))
            for rule_str in recalled_rules:
                result = eval(rule_str)
                if hasattr(result, 'value'):
                    rules[rule_str] = result.value
                else:
                    rules[rule_str] = result

        # ============================================
        # GLOBAL TRANSPORT RULES (one per person)
        # ============================================
        # Each person gets their own rule: ∀o,l: carrying(o,p) → (at(p,l) ↔ at(o,l))
        transport_rules = self._compute_transport_rule()
        for rule_name, rule_value in transport_rules.items():
            rules[rule_name] = rule_value
        
        # Aggregate all rule satisfactions (ensure all on same device)
        if rules:
            values = [v.to(self.device) if hasattr(v, 'to') else v for v in rules.values()]
            sat = self.SatAgg(*values)
        else:
            sat = torch.tensor(1.0, device=self.device)
        
        return sat, rules
    
    def _compute_transport_rule(self) -> Dict[str, torch.Tensor]:
        """
        Compute individual transport rules for each person.
        Returns a dict of 4 rules, one per person.
        
        Each rule: ∀o,l: carrying(o, p_idx) → (at(p_emb, l) ↔ at(o, l))
        
        "If person p is carrying object o, then for each location l,
         the probability of person being there equals the probability of object being there."
         
        IMPORTANT: We enumerate each person explicitly to ensure correct pairing
        of person embeddings (for at()) with person indices (for carrying()).
        Each person's rule is added separately to the KB for proper gradient signal.
        """
        self.populate_variables()
        
        person_rules = {}
        
        # Enumerate each person explicitly to ensure embedding ↔ index alignment
        for person_name in self.PEOPLE_NAMES:
            person_emb = self.people[person_name]      # LTN Constant with embedding
            person_idx = self.person_indices[person_name]  # LTN Constant with index
            
            # carrying(object, this_person_idx) for all objects
            # Returns probability that this specific person is carrying each object
            carrying_pred = self.carrying(self.Objects, person_idx)
            
            # at(this_person_emb, location) for all locations
            at_person = self.at(person_emb, self.Locations)
            
            # at(object, location) for all objects and locations
            at_object = self.at(self.Objects, self.Locations)
            
            # ∀o,l: carrying(o, p_idx) → (at(p_emb, l) ↔ at(o, l))
            # Implication operator is selectable via config["transport_implication"]
            rule = self.Forall(
                [self.Objects, self.Locations],
                self.TransportImplies(carrying_pred, self.TransportEquiv(at_person, at_object))
            ).value
            
            # Ensure on correct device
            rule = rule.to(self.device) if hasattr(rule, 'to') else rule
            person_rules[f"transport_{person_name}"] = rule
        
        return person_rules
    
    def _sample_recall_rules(self, old_rules: List[str], sample_size: int) -> List[str]:
        """Sample rules from memory with recency weighting."""
        if not old_rules or sample_size == 0:
            return []
        
        if len(old_rules) <= sample_size:
            return old_rules
        
        # Create weights based on recall mode
        n = len(old_rules)
        if self.recall_mode == "uniform":
            weights = [1.0] * n
        elif self.recall_mode == "linear":
            weights = list(range(1, n + 1))
        elif self.recall_mode == "exponential":
            weights = [2 ** i for i in range(n)]
        else:
            weights = [1.0] * n
        
        # Normalize weights
        total = sum(weights)
        probs = [w / total for w in weights]
        
        # Sample
        indices = np.random.choice(n, size=min(sample_size, n), replace=False, p=probs)
        return [old_rules[i] for i in indices]
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    
    def get_all_parameters(self) -> List[nn.Parameter]:
        """Get all trainable parameters."""
        params = []
        
        # LocationNN parameters (used by at() LTN Function)
        params.extend(self.location_nn.parameters())
        
        # CarryingNN parameters (used by carrying() LTN Function)
        params.extend(self.carrying_nn.parameters())
        
        # Entity embeddings (if trainable)
        if self.emb_type == "random":
            for entity in self.entities.values():
                params.append(entity.value)
        
        return params
    
    def train_stage(
        self,
        new_rules_list: List[str],
        old_rules_list: Optional[List[str]] = None
    ) -> Tuple[float, Dict]:
        """
        Train on a single stage of KB rules.
        
        Loss = 1 - sat, where sat is the aggregated KB satisfiability.
        
        Args:
            new_rules_list: List of executable rule strings for current stage
            old_rules_list: Optional list of rule strings from previous stages
            
        Returns:
            Tuple of (final_sat_value, rules_dict)
        """
        optimizer = torch.optim.Adam(
            self.get_all_parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        
        losses = []
        sat, rules = None, {}
        
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            
            # Calculate KB satisfiability
            sat, rules = self.calculate_rules(new_rules_list, old_rules_list)
            
            # Loss = 1 - sat
            loss = 1.0 - sat
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            
            # Early stopping
            if self.early_stopping and len(losses) > 10:
                if abs(loss.item() - np.mean(losses[-10:])) < 0.01:
                    break
        
        return sat.item() if sat is not None else 0.0, rules
    
    @staticmethod
    def _strip_line_number(line: str) -> str:
        line = line.strip()
        parts = line.split(' ', 1)
        if len(parts) == 2 and parts[0].isdigit():
            return parts[1]
        return line

    def _parse_axiom_line(self, line: str):
        """Return an executable rule string for an axiom line, or None otherwise.
        Note v2 uses carrying(object, person_idx) argument order."""
        if line.startswith("at("):
            entity, location = line[3:-1].split(',')
            return f"self.at(self.{entity.strip()}, self.{location.strip()})"
        if line.startswith("Not(carrying("):
            person, obj = line[13:-2].split(',')
            return f"self.Not(self.carrying(self.{obj.strip()}, self.{person.strip()}_idx))"
        if line.startswith("carrying("):
            person, obj = line[9:-1].split(',')
            return f"self.carrying(self.{obj.strip()}, self.{person.strip()}_idx)"
        return None

    @staticmethod
    def _parse_query_line(line: str):
        """Return (obj, answer) for a where_is line, or None otherwise."""
        if not line.startswith("where_is("):
            return None
        obj = line[9:].split(')')[0].strip()
        answer = line.split("), ")[1].strip()
        return obj, answer

    def train_story(self, inp_txt: str, verbose: bool = False, debug: bool = False) -> dict:
        """
        Train on a single story and evaluate questions.

        Modes:
          'baseline' — all KB rules trained jointly (joint optimisation control).
          'continual' — staged with rehearsal of prior rules (CR).
          'naive'     — staged WITHOUT rehearsal (isolates the staging effect).

        Stage granularity (continual/naive only):
          'sentence'         — one axiom per stage (1-line stages).
          'where_is_segment' — one stage per where_is-delimited block; the axioms
                               between consecutive questions are trained together.

        Returns dict with keys: correct, total
        """
        # Reset model for new story
        self.initialize_constants_and_predicates()
        self.create_story_lists(txt_rules=inp_txt)

        if verbose:
            print(f"Parsed {len(self.KB_rules)} KB rules, {len(self.KB_qa)} questions")

        if debug:
            print("\n[DEBUG] Initial location probabilities:")
            for name, const in list(self.people.items()) + list(self.objects.items()):
                probs = self.location_nn(const.value)
                pred_idx = torch.argmax(probs).item()
                print(f"  {name}: {self.LOCATION_NAMES[pred_idx]} ({probs.squeeze().detach().cpu().numpy().round(2)})")
            print("\n[DEBUG] Initial carrying probabilities:")
            for name, const in self.objects.items():
                probs = self.carrying_nn(const.value)
                pred_idx = torch.argmax(probs).item()
                print(f"  {name}: carried by {self.PEOPLE_NAMES[pred_idx]} ({probs.squeeze().detach().cpu().numpy().round(2)})")

        corr = tot = 0

        if self.mode == "baseline":
            sat, _ = self.train_stage(self.KB_rules)
            if verbose:
                print(f"Final KB satisfiability: {sat:.3f}")
            for entity, answer in self.KB_qa:
                pred = self.where_is(entity)
                corr += int(pred == answer)
                tot += 1
                if verbose:
                    print(f"Q: where_is({entity})? Pred: {pred}, Ans: {answer}")
            return {"correct": corr, "total": tot}

        if self.mode not in ("continual", "naive"):
            raise ValueError(f"Unknown mode: {self.mode!r}")

        use_recall = (self.mode == "continual")
        learned_rules: List[str] = []
        pending_segment: List[str] = []  # used only in where_is_segment granularity

        def _flush_segment():
            if not pending_segment:
                return
            old = (learned_rules if learned_rules else None) if use_recall else None
            sat, _ = self.train_stage(list(pending_segment), old)
            if debug:
                print(f"\n[DEBUG] Stage trained: {pending_segment}  sat={sat:.3f}")
            learned_rules.extend(pending_segment)
            pending_segment.clear()

        for raw in inp_txt.splitlines():
            line = self._strip_line_number(raw)
            if not line:
                continue

            query = self._parse_query_line(line)
            if query is not None:
                if self.stage_granularity == "where_is_segment":
                    _flush_segment()
                obj, answer = query
                pred = self.where_is(obj)
                corr += int(pred == answer)
                tot += 1
                if verbose:
                    print(f"Q: where_is({obj})? Pred: {pred}, Ans: {answer}")
                continue

            rule = self._parse_axiom_line(line)
            if rule is None:
                continue

            if self.stage_granularity == "sentence":
                old = (learned_rules if learned_rules else None) if use_recall else None
                sat, _ = self.train_stage([rule], old)
                if debug:
                    print(f"\n[DEBUG] Learned: {rule}  sat={sat:.3f}")
                learned_rules.append(rule)
            else:  # where_is_segment
                pending_segment.append(rule)

        if self.stage_granularity == "where_is_segment":
            _flush_segment()

        if verbose and tot > 0:
            print(f"Accuracy: {corr / tot:.3f}")

        return {"correct": corr, "total": tot}
    
    
    def train_and_test(self) -> float:
        """Train and test on the full dataset."""
        with open(self.datapath) as f:
            content = f.read()
        
        # Split into individual stories (stories start with "1 ")
        stories = []
        current_story = []
        
        for line in content.split('\n'):
            if line.strip().startswith('1 ') and current_story:
                stories.append('\n'.join(current_story))
                current_story = []
            if line.strip():
                current_story.append(line)
        
        if current_story:
            stories.append('\n'.join(current_story))
        
        total_correct, total = 0, 0
        
        pbar = tqdm(stories, desc="Training stories")
        for story in pbar:
            result = self.train_story(story)
            corr, tot = result["correct"], result["total"]
            total_correct += corr
            total += tot
            
            if total > 0:
                pbar.set_description(
                    f"Accuracy: {total_correct / total:.3f} ({total_correct}/{total})"
                )
            
            if self.wandb_logging and WANDB_AVAILABLE:
                wandb.log({
                    "story_correct": corr,
                    "correct_answers": total_correct,
                    "total_queries": total,
                    "accuracy": total_correct / total if total > 0 else 0,
                })
        
        pbar.close()
        
        if self.wandb_logging and WANDB_AVAILABLE:
            wandb.finish()
        
        return total_correct / total if total > 0 else 0


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    config = {
        "embedding_size": 16,
        "embedding_type": "random",  # Use random embeddings
        "seed": 3,
        "hidden_sizes": [32, 32],  # For LocationNN (at() LTN Function)
        "carrying_hidden_sizes": [32, 32],  # For CarryingNN (carrying() LTN Function)
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "epochs_per_stage": 200,
        "datapath": "Data/task_qa2_test_parsed_binaryPredicates.txt",
        "mode": "continual",  # baseline or continual
        "wandb_logging": False,
        "recall_mode": "exponential",
        "early_stopping": False,
    }
    
    trainer = bAbI_Task2_Trainer(config)
    
    # Test on a single story
    test_story = """1 carrying(Mary,milk)
2 at(John,bedroom)
3 at(Sandra,kitchen)
4 at(Mary,office)
5 where_is(milk), office
6 carrying(John,football)
7 at(John,hallway)
8 where_is(football), hallway
9 Not(carrying(John,football))
10 at(John,office)
11 at(Mary,garden)
12 where_is(football), hallway
"""
    
    print("Testing on sample story...")
    print("=" * 50)
    result = trainer.train_story(test_story, verbose=True, debug=False)
    corr, tot = result["correct"], result["total"]
    print("=" * 50)
    print(f"\nFinal Accuracy: {corr}/{tot} = {corr/tot:.2%}" if tot > 0 else "No questions")
    
    # Uncomment to train on full dataset:
    # accuracy = trainer.train_and_test()
    # print(f"Final Accuracy: {accuracy:.2%}")

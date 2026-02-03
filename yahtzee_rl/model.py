"""
Actor-Critic Neural Network for Yahtzee.

Architecture:
    Separate encoders for dice and scorecard state → Fusion → Actor + Critic heads

The actor outputs a probability distribution over all 45 actions:
    - Actions 0-31: KeepAction (which dice to keep)
    - Actions 32-44: ScoreAction (which category to score)

The critic outputs V(s), the expected future reward from the current state.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResidualBlock(nn.Module):
    """Residual block with layer norm and GELU activation."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class YahtzeeNet(nn.Module):
    """
    Actor-Critic network for Yahtzee with structured input processing.

    Input: 45-dim observation
        - Dice (30): one-hot encoded (5 dice × 6 values)
        - Rolls left (1): remaining rolls this turn (normalized 0-1)
        - Category availability (13): which categories are open
        - Upper section progress (1): progress toward bonus (normalized 0-1)

    Output: action probabilities (45,) and state value (1,)
    """

    # Action space layout
    NUM_KEEP_ACTIONS = 32   # Actions 0-31
    NUM_SCORE_ACTIONS = 13  # Actions 32-44
    TOTAL_ACTIONS = NUM_KEEP_ACTIONS + NUM_SCORE_ACTIONS  # 45

    # Observation layout
    DICE_DIM = 30  # 5 dice × 6 one-hot
    ROLLS_DIM = 1
    CAT_AVAIL_DIM = 13
    UPPER_PROGRESS_DIM = 1
    POTENTIAL_SCORES_DIM = 13  # Potential score for each category

    def __init__(
        self,
        obs_dim: int = 58,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_res_blocks: int = 2,
        use_layer_norm: bool = True,
    ):
        """
        Initialize the network.

        Args:
            obs_dim: Observation dimension (default 58 = 45 base + 13 potential scores).
            hidden_dim: Hidden layer size (default 256).
            num_layers: Number of layers in each encoder (default 3).
            num_res_blocks: Number of residual blocks in fusion (default 2).
            use_layer_norm: Whether to use layer normalization (default True).
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # === Dice encoder ===
        # Processes one-hot dice + rolls left (31 dims -> hidden_dim)
        dice_input_dim = self.DICE_DIM + self.ROLLS_DIM
        self.dice_encoder = self._make_encoder(dice_input_dim, hidden_dim, num_layers, use_layer_norm)

        # === Scorecard encoder ===
        # Processes category availability + upper progress + potential scores (27 dims -> hidden_dim)
        scorecard_input_dim = self.CAT_AVAIL_DIM + self.UPPER_PROGRESS_DIM + self.POTENTIAL_SCORES_DIM
        self.scorecard_encoder = self._make_encoder(scorecard_input_dim, hidden_dim, num_layers, use_layer_norm)

        # === Fusion network ===
        # Combines dice and scorecard encodings with residual blocks
        fusion_input_dim = hidden_dim * 2
        self.fusion_proj = nn.Linear(fusion_input_dim, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_res_blocks)])

        # === Actor heads ===
        # Separate deeper heads for keep vs score decisions
        self.keep_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.NUM_KEEP_ACTIONS),
        )

        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.NUM_SCORE_ACTIONS),
        )

        # === Action type selector ===
        # Learns to choose between keep actions vs score actions
        # This prevents logit magnitude imbalance between heads
        self.action_type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),  # 2 outputs: [keep_logit, score_logit]
        )

        # === Critic head ===
        # Separate network for value estimation
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Initialize output layers with smaller weights for stability
        self._init_output_layers()

    def _make_encoder(self, input_dim: int, output_dim: int, num_layers: int, use_layer_norm: bool) -> nn.Sequential:
        """Create an MLP encoder."""
        layers = []
        dim = input_dim
        for i in range(num_layers):
            out_dim = output_dim
            layers.append(nn.Linear(dim, out_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.GELU())
            dim = out_dim
        return nn.Sequential(*layers)

    def _init_output_layers(self):
        """Initialize output layers with small weights."""
        for module in [self.keep_head, self.score_head, self.action_type_head, self.value_head]:
            if isinstance(module, nn.Sequential):
                # Get the last linear layer
                for layer in reversed(list(module.modules())):
                    if isinstance(layer, nn.Linear):
                        nn.init.orthogonal_(layer.weight, gain=0.01)
                        nn.init.zeros_(layer.bias)
                        break

    def _split_observation(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split observation into dice and scorecard components."""
        # obs layout: dice_onehot(30) + rolls(1) + cat_avail(13) + upper_progress(1) + potential_scores(13)
        dice_rolls = obs[..., :31]  # dice one-hot + rolls_left
        scorecard = obs[..., 31:58]  # cat_avail + upper_progress + potential_scores
        return dice_rolls, scorecard

    def forward(
        self,
        obs: torch.Tensor,
        keep_mask: torch.Tensor,
        score_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            obs: Observation tensor, shape (batch, 45) or (45,).
            keep_mask: Boolean mask for legal keep actions, shape (batch, 32) or (32,).
            score_mask: Boolean mask for legal score actions, shape (batch, 13) or (13,).

        Returns:
            action_probs: Probability distribution over 45 actions.
            value: Estimated state value.
        """
        # Handle unbatched input
        unbatched = obs.dim() == 1
        if unbatched:
            obs = obs.unsqueeze(0)
            keep_mask = keep_mask.unsqueeze(0)
            score_mask = score_mask.unsqueeze(0)

        # Split and encode observation components
        dice_rolls, scorecard = self._split_observation(obs)

        dice_features = self.dice_encoder(dice_rolls)
        scorecard_features = self.scorecard_encoder(scorecard)

        # Fuse features
        combined = torch.cat([dice_features, scorecard_features], dim=-1)
        features = self.fusion_norm(F.gelu(self.fusion_proj(combined)))

        # Apply residual blocks
        for res_block in self.res_blocks:
            features = res_block(features)

        # Actor: compute logits for both action types
        keep_logits = self.keep_head(features)
        score_logits = self.score_head(features)

        # Apply masks: set illegal actions to -inf
        keep_logits = keep_logits.masked_fill(~keep_mask, float('-inf'))
        score_logits = score_logits.masked_fill(~score_mask, float('-inf'))

        # Action type selector: learn to choose between keep vs score
        # This prevents logit magnitude imbalance between heads
        action_type_logits = self.action_type_head(features)  # (batch, 2)

        # Check if all keep actions are masked (must score) or all score actions are masked (must keep)
        all_keep_masked = ~keep_mask.any(dim=-1, keepdim=True)  # (batch, 1)
        all_score_masked = ~score_mask.any(dim=-1, keepdim=True)  # (batch, 1)

        # Mask action type logits based on available action types
        action_type_logits = action_type_logits.masked_fill(
            torch.cat([all_keep_masked, all_score_masked], dim=-1),
            float('-inf')
        )

        # Softmax over action types: p(keep) vs p(score)
        action_type_probs = F.softmax(action_type_logits, dim=-1)  # (batch, 2)
        p_keep = action_type_probs[:, 0:1]  # (batch, 1)
        p_score = action_type_probs[:, 1:2]  # (batch, 1)

        # Separate softmax within each action type (normalized within type)
        # Note: softmax of all -inf produces NaN, so we replace with 0
        keep_probs = F.softmax(keep_logits, dim=-1)  # (batch, 32)
        score_probs = F.softmax(score_logits, dim=-1)  # (batch, 13)
        keep_probs = torch.nan_to_num(keep_probs, nan=0.0)
        score_probs = torch.nan_to_num(score_probs, nan=0.0)

        # Combine: P(action) = P(type) * P(action | type)
        keep_probs = p_keep * keep_probs
        score_probs = p_score * score_probs

        # Concatenate into full action distribution
        action_probs = torch.cat([keep_probs, score_probs], dim=-1)  # (batch, 45)

        # Critic: state value
        value = self.value_head(features)

        # Remove batch dim if input was unbatched
        if unbatched:
            action_probs = action_probs.squeeze(0)
            value = value.squeeze(0)

        return action_probs, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        keep_mask: torch.Tensor,
        score_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Sample an action and return its log probability and the state value.

        Convenience method for training loops.

        Args:
            obs: Observation tensor, shape (45,).
            keep_mask: Legal keep actions, shape (32,).
            score_mask: Legal score actions, shape (13,).
            deterministic: If True, pick the most probable action (for evaluation).

        Returns:
            action: Sampled action index (0-44).
            log_prob: Log probability of the sampled action.
            value: Estimated state value.
        """
        action_probs, value = self.forward(obs, keep_mask, score_mask)

        if deterministic:
            action = action_probs.argmax().item()
        else:
            # Sample from the distribution
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample().item()

        log_prob = torch.log(action_probs[action] + 1e-8)

        return action, log_prob, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        keep_mask: torch.Tensor,
        score_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for a batch of observations.

        Used during training to compute policy gradients.

        Args:
            obs: Batch of observations, shape (batch, 45).
            keep_mask: Batch of keep masks, shape (batch, 32).
            score_mask: Batch of score masks, shape (batch, 13).
            actions: Batch of action indices, shape (batch,).

        Returns:
            log_probs: Log probabilities of the actions, shape (batch,).
            entropy: Entropy of the action distributions, shape (batch,).
            values: State values, shape (batch, 1).
        """
        action_probs, values = self.forward(obs, keep_mask, score_mask)

        # Create categorical distribution
        dist = torch.distributions.Categorical(action_probs)

        # Log probabilities of the taken actions
        log_probs = dist.log_prob(actions)

        # Entropy for exploration bonus
        entropy = dist.entropy()

        return log_probs, entropy, values

    def get_action_type_probs(
        self,
        obs: torch.Tensor,
        keep_mask: torch.Tensor,
        score_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the action type probabilities (p_keep, p_score) for diagnostics.

        Returns:
            p_keep: Probability of choosing a keep action, shape (batch,) or scalar.
            p_score: Probability of choosing a score action, shape (batch,) or scalar.
        """
        # Handle unbatched input
        unbatched = obs.dim() == 1
        if unbatched:
            obs = obs.unsqueeze(0)
            keep_mask = keep_mask.unsqueeze(0)
            score_mask = score_mask.unsqueeze(0)

        # Encode
        dice_rolls, scorecard = self._split_observation(obs)
        dice_features = self.dice_encoder(dice_rolls)
        scorecard_features = self.scorecard_encoder(scorecard)

        # Fuse
        combined = torch.cat([dice_features, scorecard_features], dim=-1)
        features = self.fusion_norm(F.gelu(self.fusion_proj(combined)))
        for res_block in self.res_blocks:
            features = res_block(features)

        # Action type logits
        action_type_logits = self.action_type_head(features)

        # Mask unavailable action types
        all_keep_masked = ~keep_mask.any(dim=-1, keepdim=True)
        all_score_masked = ~score_mask.any(dim=-1, keepdim=True)
        action_type_logits = action_type_logits.masked_fill(
            torch.cat([all_keep_masked, all_score_masked], dim=-1),
            float('-inf')
        )

        # Softmax
        action_type_probs = F.softmax(action_type_logits, dim=-1)
        p_keep = action_type_probs[:, 0]
        p_score = action_type_probs[:, 1]

        if unbatched:
            p_keep = p_keep.squeeze(0)
            p_score = p_score.squeeze(0)

        return p_keep, p_score

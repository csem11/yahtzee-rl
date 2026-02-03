"""
Yahtzee RL Environment

Wraps YahtzeeGame with the standard RL interface:
- reset() -> observation
- step(action) -> (observation, reward, done, info)
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional, Union
import numpy as np

from yahtzee_rl.yahtzee_game import YahtzeeGame, Category


@dataclass
class KeepAction:
    """
    Action to keep certain dice and re-roll others.

    The mask is 5 booleans: True = keep, False = re-roll.
    Index is 0-31 (binary encoding of which dice to keep).

    Examples:
        index=0  -> mask=(F,F,F,F,F) -> re-roll all
        index=31 -> mask=(T,T,T,T,T) -> keep all
        index=3  -> mask=(T,T,F,F,F) -> keep first two
    """
    mask: Tuple[bool, bool, bool, bool, bool]

    @classmethod
    def from_index(cls, index: int) -> 'KeepAction':
        """Create from integer 0-31 (binary encoding)."""
        # Bit manipulation: check if bit i is set
        mask = tuple(bool(index & (1 << i)) for i in range(5))
        return cls(mask)

    @property
    def index(self) -> int:
        """Convert back to integer 0-31."""
        return sum(1 << i for i, keep in enumerate(self.mask) if keep)


@dataclass
class ScoreAction:
    """Action to score current dice in a category."""
    category: Category

    @property
    def index(self) -> int:
        """Category index 0-12."""
        return int(self.category)


# Type alias for either action type
Action = Union[KeepAction, ScoreAction]


class YahtzeeEnv:
    """
    RL Environment wrapper for Yahtzee.

    Wraps YahtzeeGame and provides the standard RL interface.
    """

    # Action space sizes
    NUM_KEEP_ACTIONS = 32   # 2^5 ways to keep/re-roll dice
    NUM_SCORE_ACTIONS = 13  # 13 categories

    # Observation space size
    # - 5 dice × 6 values (one-hot) = 30
    # - rolls_left (normalized) = 1
    # - 13 category availability flags = 13
    # - upper section progress = 1
    # - 13 potential scores (normalized) = 13
    # Total = 58
    OBS_DIM = 58

    # Standard upper section bonus threshold
    STANDARD_BONUS_THRESHOLD = 63

    def __init__(self, seed: Optional[int] = None, bonus_threshold: int = 63):
        """
        Initialize the environment.

        Args:
            seed: Random seed for reproducibility.
            bonus_threshold: Points needed in upper section for bonus (default 63).
                            Can be lowered for curriculum learning.
        """
        self.game = YahtzeeGame(seed=seed)
        self.bonus_threshold = bonus_threshold

        # Compute shaping scale based on curriculum progress
        # Shaping fades out as threshold approaches 63 (standard)
        self._update_shaping_scale()

    def _update_shaping_scale(self):
        """
        Update the reward shaping scale based on curriculum progress.

        Shaping is strongest when bonus_threshold is low (early curriculum)
        and fades to 0 as threshold approaches 63 (standard rules).
        This prevents the agent from becoming dependent on shaped rewards.
        """
        # Linear fade: 1.0 at threshold=30, 0.0 at threshold=63
        # Scale = (63 - threshold) / (63 - 30) = (63 - threshold) / 33
        min_threshold = 30  # Curriculum starting point
        if self.bonus_threshold >= self.STANDARD_BONUS_THRESHOLD:
            self.shaping_scale = 0.0
        elif self.bonus_threshold <= min_threshold:
            self.shaping_scale = 1.0
        else:
            self.shaping_scale = (self.STANDARD_BONUS_THRESHOLD - self.bonus_threshold) / (
                self.STANDARD_BONUS_THRESHOLD - min_threshold
            )

    def set_bonus_threshold(self, threshold: int):
        """
        Update bonus threshold for curriculum learning.

        Also updates the shaping scale for reward shaping fade-out.
        """
        self.bonus_threshold = threshold
        self._update_shaping_scale()

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Reset environment for a new episode (game).

        Args:
            seed: Optional new random seed.

        Returns:
            Initial observation (after first roll).
        """
        # Create fresh game or reset existing one
        if seed is not None:
            self.game = YahtzeeGame(seed=seed)
        else:
            self.game.reset()

        # Auto-roll to start - agent's first decision is keep/score, not "roll"
        self.game.roll()

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Convert game state to neural network input.

        Returns:
            Float32 array of shape (58,)
        """
        features = []

        # 1. One-hot encode dice (30 features: 5 dice × 6 values)
        for die in self.game.dice:
            one_hot = [0.0] * 6
            if die > 0:  # die=0 means not yet rolled
                one_hot[die - 1] = 1.0
            features.extend(one_hot)

        # 2. Rolls remaining, normalized to 0-1 (1 feature)
        features.append(self.game.rolls_left / 3.0)

        # 3. Category availability mask (13 features)
        for cat in Category:
            available = self.game.scorecard[cat] is None
            features.append(1.0 if available else 0.0)

        # 4. Upper section progress toward bonus (1 feature)
        # Normalized: 0 = no progress, 1 = bonus achieved/exceeded
        # Uses configurable threshold for curriculum learning
        upper_progress = self.game.get_upper_section_total() / self.bonus_threshold
        features.append(min(upper_progress, 1.0))

        # 5. Potential scores for each category (13 features, normalized)
        max_scores = [5, 10, 15, 20, 25, 30,  # Upper section
                      30, 30, 25, 30, 40, 50, 30]  # Lower section
        for cat in Category:
            potential = self.game.get_potential_score(cat)
            normalized = potential / max_scores[cat.value]
            features.append(normalized)

        return np.array(features, dtype=np.float32)

    def step(self, action: Action) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute an action and return the results.

        Args:
            action: Either KeepAction or ScoreAction.

        Returns:
            observation: New state after action.
            reward: Points scored (0 for keep actions).
            done: True if game is over.
            info: Extra information for debugging.
        """
        info: Dict[str, Any] = {}

        if isinstance(action, KeepAction):
            reward = self._handle_keep(action, info)
        elif isinstance(action, ScoreAction):
            reward = self._handle_score(action, info)
        else:
            raise ValueError(f"Unknown action type: {type(action)}")

        # Get new observation
        obs = self._get_observation()

        # Check if game is over
        done = self.game.is_game_over()

        if done:
            info['final_score'] = self.game.get_total_score()
            info['turns'] = self.game.turn
            info['scorecard'] = dict(self.game.scorecard)
            # Track both curriculum bonus and standard bonus
            upper_total = self.game.get_upper_section_total()
            info['upper_bonus'] = 35 if upper_total >= self.bonus_threshold else 0
            info['standard_upper_bonus'] = 35 if upper_total >= self.STANDARD_BONUS_THRESHOLD else 0
            info['upper_total'] = upper_total
            info['bonus_threshold'] = self.bonus_threshold
            # Yahtzee bonus tracking (if game supports it)
            info['yahtzee_bonus'] = getattr(self.game, 'yahtzee_bonus', 0)

        return obs, reward, done, info

    def _handle_keep(self, action: KeepAction, info: Dict) -> float:
        """
        Handle a keep/re-roll action.

        Returns reward (always 0 for keep actions).
        """
        # Roll with the keep mask
        self.game.roll(action.mask)

        info['action_type'] = 'keep'
        info['kept_mask'] = action.mask
        info['new_dice'] = tuple(self.game.dice)
        info['rolls_left'] = self.game.rolls_left

        # No reward for rolling - reward comes from scoring
        return 0.0

    def _handle_score(self, action: ScoreAction, info: Dict) -> float:
        """
        Handle a scoring action.

        Returns reward (points scored + bonus if triggered + shaping bonus).
        """
        # Track upper section BEFORE scoring to detect bonus trigger
        upper_before = self.game.get_upper_section_total()
        upper_cats_filled_before = sum(
            1 for cat in Category if cat.value < 6 and not self.game.is_category_available(cat)
        )

        # Score in the category
        points = self.game.score_category(action.category)

        # Check if we just triggered the upper section bonus
        # Uses configurable threshold for curriculum learning
        upper_after = self.game.get_upper_section_total()
        bonus_triggered = (upper_before < self.bonus_threshold) and (upper_after >= self.bonus_threshold)

        info['action_type'] = 'score'
        info['category'] = action.category.name
        info['points'] = points
        info['turn'] = self.game.turn

        if bonus_triggered:
            info['bonus_triggered'] = True

        # Auto-roll for next turn if game continues
        if not self.game.is_game_over():
            self.game.roll()
            info['next_dice'] = tuple(self.game.dice)

        # Reward = points scored + 35 if bonus just triggered
        reward = float(points)
        if bonus_triggered:
            reward += 35.0

        # Reward shaping for upper section categories
        # Stronger shaping with fade-out as curriculum progresses
        # Par = 3 * face_value (e.g., 3 threes = 9 for Threes category)
        if action.category.value < 6 and self.shaping_scale > 0:  # Upper section category
            face_value = action.category.value + 1  # 1-6
            par = 3 * face_value  # Expected value if you have 3 of that die

            # Difference from par (can be positive or negative)
            diff_from_par = points - par

            # Stronger shaping: 1.0x multiplier for above/below par
            # Scaled by shaping_scale which fades as threshold approaches 63
            shaping_bonus = diff_from_par * 1.0 * self.shaping_scale

            if shaping_bonus != 0:
                reward += shaping_bonus
                info['shaping_bonus'] = shaping_bonus
                info['shaping_scale'] = self.shaping_scale

        return reward

    def get_action_masks(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get masks indicating which actions are legal.

        Used by the agent to avoid selecting illegal actions.
        Before softmax, set logits[~mask] = -inf.

        Returns:
            keep_mask: Boolean array of shape (32,). True = can use this keep action.
            score_mask: Boolean array of shape (13,). True = can score in this category.
        """
        # Keep actions are legal if we have rolls remaining
        can_roll = self.game.can_roll()
        keep_mask = np.full(self.NUM_KEEP_ACTIONS, can_roll, dtype=bool)

        # Score actions are legal for available categories
        score_mask = np.array([
            self.game.is_category_available(cat)
            for cat in Category
        ], dtype=bool)

        return keep_mask, score_mask

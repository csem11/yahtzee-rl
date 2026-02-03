"""
Category-Focused Curriculum Learning for Yahtzee.

Implements a 3-phase curriculum:
- Phase 1: Single-category mini-games (pattern learning)
- Phase 2: Category group training (prioritization learning)
- Phase 3: Full game with bonus focus
"""

from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, Optional, List, Set
from enum import Enum
import numpy as np

from yahtzee_rl.yahtzee_game import YahtzeeGame, Category
from yahtzee_rl.env import YahtzeeEnv, KeepAction, ScoreAction, Action


# =============================================================================
# Curriculum Configuration (Single Category -> Upper -> Lower -> Full)
# =============================================================================

# Phase 1: Single-category mini-games (one category at a time)
PHASE1_CATEGORIES = [
    Category.ONES, Category.TWOS, Category.THREES,
    Category.FOURS, Category.FIVES, Category.SIXES,
    Category.THREE_OF_KIND, Category.FOUR_OF_KIND, Category.FULL_HOUSE,
    Category.SMALL_STRAIGHT, Category.LARGE_STRAIGHT, Category.YAHTZEE,
    Category.CHANCE,
]

# Phase 1: Steps and performance thresholds per category
# Thresholds based on ~70% of greedy random baseline (achievable with basic learning)
# Greedy baselines calculated via simulation with simple keep-best-dice strategy
PHASE1_STEPS_PER_CATEGORY = 2_000_000  # 2M steps per category (13 cats = 26M total)
PHASE1_THRESHOLDS = {
    # Upper section: n * 1.5 (50% of max, decent baseline)
    Category.ONES: 1.5,      # 1 * 1.5
    Category.TWOS: 3.0,      # 2 * 1.5
    Category.THREES: 4.5,    # 3 * 1.5
    Category.FOURS: 6.0,     # 4 * 1.5
    Category.FIVES: 7.5,     # 5 * 1.5
    Category.SIXES: 9.0,     # 6 * 1.5
    # Lower section: ~70% of greedy baseline
    # Greedy baselines: 3ok=12.0, 4ok=4.7, chance=23.0
    Category.THREE_OF_KIND: 8.0,    # greedy=12.0, 67%
    Category.FOUR_OF_KIND: 3.5,     # greedy=4.7, 74%
    Category.CHANCE: 16.0,          # greedy=23.0, 70%
    # Fixed-score categories: ~70% of greedy baseline
    # Greedy baselines: FH=8.7, SS=4.6, LS=1.2, Y=2.3
    Category.FULL_HOUSE: 6.0,       # greedy=8.7, 69%
    Category.SMALL_STRAIGHT: 3.0,   # greedy=4.6, 65%
    Category.LARGE_STRAIGHT: 1.0,   # greedy=1.2, 83% (very hard category)
    Category.YAHTZEE: 1.5,          # greedy=2.3, 65%
}

# Phase 2: Upper section (expert upper total 60.8-62.4; 63 = bonus)
PHASE2_CATEGORIES = [
    Category.ONES, Category.TWOS, Category.THREES,
    Category.FOURS, Category.FIVES, Category.SIXES,
]
PHASE2_STEPS = 25_000_000
PHASE2_THRESHOLD = 50.0    # ~80% of expert 60.8-62.4, was 58.0

# Phase 3: Lower section (expert lower sum ~150-155)
PHASE3_CATEGORIES = [
    Category.THREE_OF_KIND, Category.FOUR_OF_KIND, Category.FULL_HOUSE,
    Category.SMALL_STRAIGHT, Category.LARGE_STRAIGHT, Category.YAHTZEE, Category.CHANCE,
]
PHASE3_STEPS = 30_000_000
PHASE3_THRESHOLD = 100.0   # ~67% of expert ~150, was 120.0

# Phase 4: Full game with all categories
PHASE4_STEPS = 60_000_000  # 60M steps for full game refinement

# Legacy exports for compatibility (used by some parts of training code)
PHASE2_GROUPS = [PHASE2_CATEGORIES, PHASE3_CATEGORIES]  # For backward compat
PHASE2_THRESHOLDS = [PHASE2_THRESHOLD, PHASE3_THRESHOLD]  # For backward compat

# Phase 4: Full game (no bonus adjustment, just standard rules)
PHASE3_BONUS_VALUES = [35]  # Standard bonus (kept name for backward compat)
PHASE3_STEPS_LIST = [PHASE4_STEPS]  # For backward compat


# =============================================================================
# Phase 1: Single Category Environment
# =============================================================================

class SingleCategoryEnv:
    """
    Environment for Phase 1: Single-category mini-games.

    Each episode is a single turn where the agent must score in one specific category.
    This teaches optimal dice-keeping patterns for that category in isolation.
    """

    # Same dimensions as YahtzeeEnv for compatibility
    NUM_KEEP_ACTIONS = 32
    NUM_SCORE_ACTIONS = 13
    OBS_DIM = 58  # 45 base + 13 potential scores

    def __init__(self, category: Category, seed: Optional[int] = None):
        """
        Initialize single-category environment.

        Args:
            category: The only category available for scoring.
            seed: Random seed for reproducibility.
        """
        self.focus_category = category
        self.game = YahtzeeGame(seed=seed)
        self.seed = seed
        self.steps_taken = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset for a new single-turn episode."""
        if seed is not None:
            self.game = YahtzeeGame(seed=seed)
        else:
            self.game.reset()

        # Initial roll
        self.game.roll()

        # Track number of steps (actions) taken this episode
        self.steps_taken = 0

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Get observation vector.

        Extended format with potential scores:
        - 30 features: dice one-hot
        - 1 feature: rolls_left
        - 13 features: category availability (only focus category is 1)
        - 1 feature: upper progress (always 0 in single-category mode)
        - 13 features: potential scores for each category (normalized)
        """
        features = []

        # 1. One-hot encode dice (30 features)
        for die in self.game.dice:
            one_hot = [0.0] * 6
            if die > 0:
                one_hot[die - 1] = 1.0
            features.extend(one_hot)

        # 2. Rolls remaining (1 feature)
        features.append(self.game.rolls_left / 3.0)

        # 3. Category availability (13 features)
        # Only the focus category is available
        for cat in Category:
            features.append(1.0 if cat == self.focus_category else 0.0)

        # 4. Upper section progress (1 feature)
        # Always 0 in single-category mode
        features.append(0.0)

        # 5. Potential scores for each category (13 features, normalized)
        # Max possible scores for normalization
        max_scores = [5, 10, 15, 20, 25, 30,  # Upper section
                      30, 30, 25, 30, 40, 50, 30]  # Lower section
        for cat in Category:
            potential = self.game.get_potential_score(cat)
            normalized = potential / max_scores[cat.value]
            features.append(normalized)

        return np.array(features, dtype=np.float32)

    def _get_potential(self) -> float:
        """
        Get potential value for reward shaping.

        Uses the current score that would be achieved if scoring now.
        This provides a learning signal for keep actions.
        """
        return float(self.game.get_potential_score(self.focus_category))

    def step(self, action: Action) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute an action.

        Keep actions work normally. Score actions end the episode.
        Uses potential-based reward shaping for keep actions.
        """
        info: Dict[str, Any] = {
            'focus_category': self.focus_category.name,
        }

        self.steps_taken += 1

        if isinstance(action, KeepAction):
            # Get potential before reroll
            old_potential = self._get_potential()

            # Normal reroll
            self.game.roll(action.mask)

            # Get potential after reroll
            new_potential = self._get_potential()

            # Reward shaping: r' = gamma * phi(s') - phi(s)
            # Stronger scale so "keep the right dice" gets a clear learning signal (rerolls are doable)
            shaping_reward = (new_potential - old_potential) * 0.5

            info['action_type'] = 'keep'
            info['kept_mask'] = action.mask
            info['new_dice'] = tuple(self.game.dice)
            info['rolls_left'] = self.game.rolls_left
            info['shaping_reward'] = shaping_reward
            info['potential_before'] = old_potential
            info['potential_after'] = new_potential
            return self._get_observation(), shaping_reward, False, info

        elif isinstance(action, ScoreAction):
            # Score in focus category (only valid option)
            if action.category != self.focus_category:
                # Should not happen if masks are respected, but handle gracefully
                raise ValueError(f"Can only score in {self.focus_category.name}, "
                               f"not {action.category.name}")

            points = self.game.score_category(self.focus_category)

            info['action_type'] = 'score'
            info['category'] = self.focus_category.name
            info['points'] = points
            info['final_score'] = points
            info['dice'] = tuple(self.game.dice)
            info['episode_steps'] = self.steps_taken  # How many actions before scoring
            info['rerolls_used'] = self.steps_taken - 1  # Exclude the score action

            # Episode ends after scoring
            return self._get_observation(), float(points), True, info

        else:
            raise ValueError(f"Unknown action type: {type(action)}")

    def _is_category_goal_achieved(self) -> bool:
        """
        Check if the current dice achieve the category's goal.

        Goals:
        - Upper section (Ones-Sixes): 5 of that number (max possible)
        - Three of Kind: Has 3+ matching (any score > 0)
        - Four of Kind: Has 4+ matching
        - Full House: Has full house (score = 25)
        - Small Straight: Has small straight (score = 30)
        - Large Straight: Has large straight (score = 40)
        - Yahtzee: Has yahtzee (score = 50)
        - Chance: Sum >= 25 (good enough to stop)
        """
        dice = self.game.dice
        cat = self.focus_category

        if cat == Category.ONES:
            return np.sum(dice == 1) == 5
        elif cat == Category.TWOS:
            return np.sum(dice == 2) == 5
        elif cat == Category.THREES:
            return np.sum(dice == 3) == 5
        elif cat == Category.FOURS:
            return np.sum(dice == 4) == 5
        elif cat == Category.FIVES:
            return np.sum(dice == 5) == 5
        elif cat == Category.SIXES:
            return np.sum(dice == 6) == 5
        elif cat == Category.THREE_OF_KIND:
            counts = np.bincount(dice, minlength=7)[1:]
            return np.any(counts >= 3)
        elif cat == Category.FOUR_OF_KIND:
            counts = np.bincount(dice, minlength=7)[1:]
            return np.any(counts >= 4)
        elif cat == Category.FULL_HOUSE:
            counts = np.bincount(dice, minlength=7)[1:]
            return (np.any(counts == 3) and np.any(counts == 2))
        elif cat == Category.SMALL_STRAIGHT:
            unique = set(dice)
            return (unique >= {1,2,3,4} or unique >= {2,3,4,5} or unique >= {3,4,5,6})
        elif cat == Category.LARGE_STRAIGHT:
            sorted_dice = tuple(sorted(dice))
            return sorted_dice in [(1,2,3,4,5), (2,3,4,5,6)]
        elif cat == Category.YAHTZEE:
            return len(set(dice)) == 1
        elif cat == Category.CHANCE:
            return np.sum(dice) >= 25  # Good enough score

        return False

    def get_action_masks(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get action masks.

        Force rerolls until category goal is achieved or no rolls remain.
        This ensures the agent learns dice-keeping patterns.
        """
        can_roll = self.game.can_roll()
        goal_achieved = self._is_category_goal_achieved()

        # Can only score if: no rolls left OR goal achieved
        can_score = not can_roll or goal_achieved

        keep_mask = np.full(self.NUM_KEEP_ACTIONS, can_roll, dtype=bool)

        score_mask = np.zeros(self.NUM_SCORE_ACTIONS, dtype=bool)
        if can_score:
            score_mask[self.focus_category.value] = True

        return keep_mask, score_mask


# =============================================================================
# Phase 2: Category Group Environment
# =============================================================================

class CategoryGroupEnv:
    """
    Environment for Phase 2: Category group training.

    Episodes include multiple turns, but only a subset of categories are available.
    This teaches prioritization within related category groups.
    """

    NUM_KEEP_ACTIONS = 32
    NUM_SCORE_ACTIONS = 13
    OBS_DIM = 58  # 45 base + 13 potential scores

    def __init__(self, categories: List[Category], seed: Optional[int] = None):
        """
        Initialize category group environment.

        Args:
            categories: List of categories available for scoring.
            seed: Random seed for reproducibility.
        """
        self.allowed_categories: Set[Category] = set(categories)
        self.game = YahtzeeGame(seed=seed)
        self.seed = seed

        # Track which allowed categories have been used this episode
        self.used_categories: Set[Category] = set()

        # Track rerolls for logging
        self.turn_rerolls = 0
        self.total_rerolls = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset for a new episode."""
        if seed is not None:
            self.game = YahtzeeGame(seed=seed)
        else:
            self.game.reset()

        self.used_categories = set()
        self.turn_rerolls = 0
        self.total_rerolls = 0

        # Initial roll
        self.game.roll()
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Get observation vector.

        Extended format with potential scores, but category availability reflects
        only allowed categories that haven't been used.
        """
        features = []

        # 1. One-hot encode dice (30 features)
        for die in self.game.dice:
            one_hot = [0.0] * 6
            if die > 0:
                one_hot[die - 1] = 1.0
            features.extend(one_hot)

        # 2. Rolls remaining (1 feature)
        features.append(self.game.rolls_left / 3.0)

        # 3. Category availability (13 features)
        for cat in Category:
            available = (cat in self.allowed_categories and
                        cat not in self.used_categories)
            features.append(1.0 if available else 0.0)

        # 4. Upper section progress (1 feature)
        # Calculate based on allowed upper categories only
        upper_total = sum(
            self.game.scorecard.get(cat, 0) or 0
            for cat in self.allowed_categories
            if cat.value < 6
        )
        # Normalize by max possible for allowed upper categories
        max_upper = sum(
            (cat.value + 1) * 5  # Max score for each upper category
            for cat in self.allowed_categories
            if cat.value < 6
        )
        if max_upper > 0:
            features.append(min(upper_total / 63.0, 1.0))  # Still use 63 as reference
        else:
            features.append(0.0)

        # 5. Potential scores for each category (13 features, normalized)
        max_scores = [5, 10, 15, 20, 25, 30,  # Upper section
                      30, 30, 25, 30, 40, 50, 30]  # Lower section
        for cat in Category:
            potential = self.game.get_potential_score(cat)
            normalized = potential / max_scores[cat.value]
            features.append(normalized)

        return np.array(features, dtype=np.float32)

    def _get_potential(self) -> float:
        """
        Get potential value for reward shaping.

        Uses the best available score among allowed categories.
        """
        best_score = 0.0
        for cat in self.allowed_categories:
            if cat not in self.used_categories:
                score = self.game.get_potential_score(cat)
                best_score = max(best_score, score)
        return best_score

    def step(self, action: Action) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Execute an action."""
        info: Dict[str, Any] = {
            'allowed_categories': [c.name for c in self.allowed_categories],
        }

        if isinstance(action, KeepAction):
            # Get potential before reroll
            old_potential = self._get_potential()

            self.game.roll(action.mask)
            self.turn_rerolls += 1
            self.total_rerolls += 1

            # Get potential after reroll
            new_potential = self._get_potential()

            # Reward shaping
            shaping_reward = (new_potential - old_potential) * 0.1

            info['action_type'] = 'keep'
            info['kept_mask'] = action.mask
            info['new_dice'] = tuple(self.game.dice)
            info['rolls_left'] = self.game.rolls_left
            info['shaping_reward'] = shaping_reward
            info['turn_rerolls'] = self.turn_rerolls
            return self._get_observation(), shaping_reward, False, info

        elif isinstance(action, ScoreAction):
            if action.category not in self.allowed_categories:
                raise ValueError(f"Category {action.category.name} not in allowed set")
            if action.category in self.used_categories:
                raise ValueError(f"Category {action.category.name} already used")

            points = self.game.score_category(action.category)
            self.used_categories.add(action.category)

            info['action_type'] = 'score'
            info['category'] = action.category.name
            info['points'] = points

            # Track rerolls used this turn
            info['rerolls_used'] = self.turn_rerolls

            # Check if episode is done (all allowed categories used)
            done = self.used_categories == self.allowed_categories

            if done:
                # Calculate final score for allowed categories
                total = sum(
                    self.game.scorecard.get(cat, 0) or 0
                    for cat in self.allowed_categories
                )
                info['final_score'] = total
                info['total_rerolls'] = self.total_rerolls
                info['scorecard'] = {
                    cat.name: self.game.scorecard.get(cat, 0)
                    for cat in self.allowed_categories
                }

                # Check for upper bonus if upper section is in allowed categories
                upper_cats = [c for c in self.allowed_categories if c.value < 6]
                if len(upper_cats) == 6:  # Full upper section
                    upper_total = sum(
                        self.game.scorecard.get(cat, 0) or 0
                        for cat in upper_cats
                    )
                    if upper_total >= 63:
                        info['upper_bonus'] = 35
            else:
                # Start next turn - reset turn reroll counter
                self.turn_rerolls = 0
                self.game.roll()
                info['next_dice'] = tuple(self.game.dice)

            return self._get_observation(), float(points), done, info

        else:
            raise ValueError(f"Unknown action type: {type(action)}")

    def _has_perfect_score(self, cat: Category) -> bool:
        """Check if current dice achieve perfect/max score for a category."""
        dice = list(self.game.dice)
        counts = [dice.count(i) for i in range(1, 7)]

        if cat == Category.ONES:
            return counts[0] == 5  # Five 1s
        elif cat == Category.TWOS:
            return counts[1] == 5  # Five 2s
        elif cat == Category.THREES:
            return counts[2] == 5  # Five 3s
        elif cat == Category.FOURS:
            return counts[3] == 5  # Five 4s
        elif cat == Category.FIVES:
            return counts[4] == 5  # Five 5s
        elif cat == Category.SIXES:
            return counts[5] == 5  # Five 6s
        elif cat == Category.THREE_OF_KIND:
            return max(counts) >= 3 and sum(dice) >= 25  # Good 3-of-kind
        elif cat == Category.FOUR_OF_KIND:
            return max(counts) >= 4  # Has 4-of-kind
        elif cat == Category.FULL_HOUSE:
            return sorted(counts) == [0, 0, 0, 0, 2, 3] or max(counts) == 5  # Full house or 5-of-kind
        elif cat == Category.SMALL_STRAIGHT:
            unique = set(dice)
            return (unique >= {1,2,3,4} or unique >= {2,3,4,5} or unique >= {3,4,5,6})
        elif cat == Category.LARGE_STRAIGHT:
            return sorted(dice) in [[1,2,3,4,5], [2,3,4,5,6]]
        elif cat == Category.YAHTZEE:
            return max(counts) == 5  # All same
        elif cat == Category.CHANCE:
            return sum(dice) >= 25  # Good chance score
        return False

    def get_action_masks(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get action masks.

        During curriculum training, force rerolls unless:
        - No rolls remain, OR
        - Already achieved a perfect/max score for an available category
        """
        can_roll = self.game.can_roll()

        # Check if any available category has perfect score
        has_perfect = False
        if can_roll:
            for cat in self.allowed_categories:
                if cat not in self.used_categories and self._has_perfect_score(cat):
                    has_perfect = True
                    break

        # Can score if no rolls left OR have perfect score
        can_score = not can_roll or has_perfect

        keep_mask = np.full(self.NUM_KEEP_ACTIONS, can_roll and not has_perfect, dtype=bool)

        score_mask = np.zeros(self.NUM_SCORE_ACTIONS, dtype=bool)
        if can_score:
            for cat in Category:
                if cat in self.allowed_categories and cat not in self.used_categories:
                    score_mask[cat.value] = True

        return keep_mask, score_mask


# =============================================================================
# Curriculum Manager
# =============================================================================

@dataclass
class CurriculumState:
    """Current state of curriculum progression."""
    phase: int = 1
    stage: int = 0  # 0-indexed within phase
    steps_in_stage: int = 0
    total_steps: int = 0

    # Performance tracking (rolling average)
    recent_scores: List[float] = field(default_factory=list)
    performance_window: int = 1000  # Episodes to average

    def get_stage_name(self) -> str:
        """Human-readable stage name."""
        if self.phase == 1:
            # Single-category stages
            if 0 <= self.stage < len(PHASE1_CATEGORIES):
                cat = PHASE1_CATEGORIES[self.stage]
                return f"Phase 1: Single Category ({cat.name})"
            return "Phase 1: Single Category (Unknown)"
        elif self.phase == 2:
            return "Phase 2: Upper Section (6 categories)"
        elif self.phase == 3:
            return "Phase 3: Lower Section (7 categories)"
        else:
            return "Phase 4: Full Game (13 categories)"


class CurriculumManager:
    """
    Manages curriculum progression through phases and stages.

    Tracks performance and determines when to advance to the next stage.
    """

    def __init__(self, require_performance: bool = True):
        """
        Initialize curriculum manager.

        Args:
            require_performance: If True, must meet performance threshold AND
                                step count to advance. If False, only step count.
        """
        self.state = CurriculumState()
        self.require_performance = require_performance

    def get_current_env_config(self) -> Dict[str, Any]:
        """
        Get configuration for current curriculum stage.

        Returns dict with keys:
        - 'type': 'single_category', 'category_group', or 'full_game'
        - 'category': Category (for single_category)
        - 'categories': List[Category] (for category_group)
        - 'bonus_value': int (for full_game)
        """
        if self.state.phase == 1:
            # Phase 1: Single-category
            return {
                'type': 'single_category',
                'category': PHASE1_CATEGORIES[self.state.stage],
            }
        elif self.state.phase == 2:
            # Phase 2: Upper section
            return {
                'type': 'category_group',
                'categories': PHASE2_CATEGORIES,
            }
        elif self.state.phase == 3:
            # Phase 3: Lower section
            return {
                'type': 'category_group',
                'categories': PHASE3_CATEGORIES,
            }
        else:
            # Phase 4: Full game
            return {
                'type': 'full_game',
                'bonus_value': 35,  # Standard bonus
            }

    def record_episode(self, score: float):
        """Record episode score for performance tracking."""
        self.state.recent_scores.append(score)
        if len(self.state.recent_scores) > self.state.performance_window:
            self.state.recent_scores.pop(0)

    def get_average_performance(self) -> float:
        """Get rolling average score."""
        if not self.state.recent_scores:
            return 0.0
        return np.mean(self.state.recent_scores)

    def _get_performance_threshold(self) -> float:
        """Get performance threshold for current stage."""
        if self.state.phase == 1:
            cat = PHASE1_CATEGORIES[self.state.stage]
            return PHASE1_THRESHOLDS.get(cat, 0.0)
        elif self.state.phase == 2:
            return PHASE2_THRESHOLD
        elif self.state.phase == 3:
            return PHASE3_THRESHOLD
        else:
            # Phase 4: No strict performance threshold, just step count
            return 0.0

    def _get_step_threshold(self) -> int:
        """Get minimum steps for current stage."""
        if self.state.phase == 1:
            return PHASE1_STEPS_PER_CATEGORY
        elif self.state.phase == 2:
            return PHASE2_STEPS
        elif self.state.phase == 3:
            return PHASE3_STEPS
        else:
            return PHASE4_STEPS

    def _get_max_stages(self) -> int:
        """Get number of stages in current phase (always 1 now)."""
        if self.state.phase == 1:
            return len(PHASE1_CATEGORIES)
        return 1

    def should_advance(self) -> bool:
        """Check if we should advance to the next stage."""
        # Must meet minimum step count
        if self.state.steps_in_stage < self._get_step_threshold():
            return False

        # Optionally require performance threshold
        if self.require_performance and self.state.phase < 4:
            avg_perf = self.get_average_performance()
            threshold = self._get_performance_threshold()
            if avg_perf < threshold:
                return False

        return True

    def advance(self) -> bool:
        """
        Advance to the next stage.

        Returns True if advanced, False if curriculum is complete.
        """
        self.state.stage += 1
        self.state.steps_in_stage = 0
        self.state.recent_scores = []

        # Check if we need to move to next phase
        if self.state.stage >= self._get_max_stages():
            self.state.phase += 1
            self.state.stage = 0

            # Check if curriculum is complete
            if self.state.phase > 4:
                return False

        return True

    def add_steps(self, num_steps: int):
        """Record steps taken."""
        self.state.steps_in_stage += num_steps
        self.state.total_steps += num_steps

    def is_complete(self) -> bool:
        """Check if curriculum is fully complete."""
        return self.state.phase > 4

    def get_progress_info(self) -> Dict[str, Any]:
        """Get detailed progress information for logging."""
        return {
            'phase': self.state.phase,
            'stage': self.state.stage + 1,  # 1-indexed for display
            'stage_name': self.state.get_stage_name(),
            'steps_in_stage': self.state.steps_in_stage,
            'step_threshold': self._get_step_threshold(),
            'step_progress': self.state.steps_in_stage / self._get_step_threshold(),
            'total_steps': self.state.total_steps,
            'avg_performance': self.get_average_performance(),
            'performance_threshold': self._get_performance_threshold(),
            'performance_met': self.get_average_performance() >= self._get_performance_threshold(),
        }


# =============================================================================
# Parallel Curriculum Environments
# =============================================================================

class ParallelCurriculumEnvs:
    """
    Manages multiple curriculum environments in parallel.

    Automatically creates the right environment type based on curriculum state.
    """

    def __init__(self, num_envs: int, curriculum: CurriculumManager, seed: int = 42):
        self.num_envs = num_envs
        self.curriculum = curriculum
        self.seed = seed
        self.envs: List[Any] = []

        # Create initial environments
        self._create_envs()

    def _create_envs(self):
        """Create environments based on current curriculum stage."""
        config = self.curriculum.get_current_env_config()

        self.envs = []
        for i in range(self.num_envs):
            env_seed = self.seed + i

            if config['type'] == 'single_category':
                env = SingleCategoryEnv(config['category'], seed=env_seed)
            elif config['type'] == 'category_group':
                env = CategoryGroupEnv(config['categories'], seed=env_seed)
            else:  # full_game
                env = YahtzeeEnv(seed=env_seed, bonus_threshold=63)
                env._bonus_value = config.get('bonus_value', 35)

            self.envs.append(env)

    def update_curriculum_stage(self) -> np.ndarray:
        """Recreate environments for new curriculum stage and return fresh observations."""
        self._create_envs()
        # Reset all environments to get fresh observations
        return self.reset()

    def reset(self) -> np.ndarray:
        """Reset all environments."""
        obs = np.stack([env.reset() for env in self.envs])
        return obs

    def get_masks(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get action masks for all environments."""
        masks = [env.get_action_masks() for env in self.envs]
        keep_masks = np.stack([m[0] for m in masks])
        score_masks = np.stack([m[1] for m in masks])
        return keep_masks, score_masks

    def step(self, actions: np.ndarray):
        """
        Step all environments.

        Returns:
            obs: Next observations.
            rewards: Rewards received.
            dones: Whether episodes ended.
            infos: Additional info dicts.
        """
        obs_list = []
        rewards = []
        dones = []
        infos = []

        config = self.curriculum.get_current_env_config()

        for i, (env, action_idx) in enumerate(zip(self.envs, actions)):
            # Convert action index to action object
            if action_idx < 32:
                action = KeepAction.from_index(action_idx)
            else:
                cat = Category(action_idx - 32)
                action = ScoreAction(category=cat)

            obs, reward, done, info = env.step(action)

            # For full-game phase, adjust bonus value
            if config['type'] == 'full_game' and info.get('bonus_triggered'):
                # Replace standard 35 bonus with curriculum bonus value
                bonus_diff = config['bonus_value'] - 35
                reward += bonus_diff

            if done:
                # Record score for curriculum tracking
                final_score = info.get('final_score', info.get('points', 0))
                self.curriculum.record_episode(final_score)

                # Auto-reset
                info['terminal_observation'] = obs
                obs = env.reset()

            obs_list.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return (
            np.stack(obs_list),
            np.array(rewards, dtype=np.float32),
            np.array(dones),
            infos,
        )

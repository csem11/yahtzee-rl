"""
Yahtzee Game Logic

This module contains the core game mechanics, separate from RL concerns.
The YahtzeeEnv wrapper (in env.py) will provide the RL interface.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from enum import IntEnum

from yahtzee_rl.yahtzee_game import scoring


class Category(IntEnum):
    """
    Scoring categories with integer indices for array indexing.

    Upper section (0-5): Score = count × face value
    Lower section (6-12): Pattern-based scoring
    """
    ONES = 0
    TWOS = 1
    THREES = 2
    FOURS = 3
    FIVES = 4
    SIXES = 5
    THREE_OF_KIND = 6
    FOUR_OF_KIND = 7
    FULL_HOUSE = 8
    SMALL_STRAIGHT = 9
    LARGE_STRAIGHT = 10
    YAHTZEE = 11
    CHANCE = 12


# Map categories to scoring functions
SCORING_FUNCTIONS = {
    Category.ONES: scoring.score_ones,
    Category.TWOS: scoring.score_twos,
    Category.THREES: scoring.score_threes,
    Category.FOURS: scoring.score_fours,
    Category.FIVES: scoring.score_fives,
    Category.SIXES: scoring.score_sixes,
    Category.THREE_OF_KIND: scoring.score_three_of_a_kind,
    Category.FOUR_OF_KIND: scoring.score_four_of_a_kind,
    Category.FULL_HOUSE: scoring.score_full_house,
    Category.SMALL_STRAIGHT: scoring.score_small_straight,
    Category.LARGE_STRAIGHT: scoring.score_large_straight,
    Category.YAHTZEE: scoring.score_yahtzee,
    Category.CHANCE: scoring.score_chance,
}

# String names for backward compatibility and display
CATEGORY_NAMES = {
    Category.ONES: 'ones',
    Category.TWOS: 'twos',
    Category.THREES: 'threes',
    Category.FOURS: 'fours',
    Category.FIVES: 'fives',
    Category.SIXES: 'sixes',
    Category.THREE_OF_KIND: 'three_of_kind',
    Category.FOUR_OF_KIND: 'four_of_kind',
    Category.FULL_HOUSE: 'full_house',
    Category.SMALL_STRAIGHT: 'small_straight',
    Category.LARGE_STRAIGHT: 'large_straight',
    Category.YAHTZEE: 'yahtzee',
    Category.CHANCE: 'chance',
}

# Upper section bonus threshold
UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_VALUE = 35


class YahtzeeGame:
    """
    Core Yahtzee game logic.

    Turn structure:
    1. Roll all 5 dice (roll_number becomes 1)
    2. Optionally keep some dice and re-roll others (up to 2 more times)
    3. Score in an available category
    4. Repeat for 13 turns

    Attributes:
        dice: Current dice values (5 integers, 1-6)
        rolls_left: Remaining rolls this turn (0-3, where 3 = haven't rolled yet)
        scorecard: Dict mapping Category -> score (None if unused)
        turn: Current turn number (1-13)
    """

    def __init__(self, seed: Optional[int] = None):
        """Initialize a new game, optionally with a random seed."""
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        """Reset to start a new game."""
        self.dice = np.zeros(5, dtype=int)
        self.rolls_left = 3  # Haven't rolled yet this turn
        self.scorecard: Dict[Category, Optional[int]] = {cat: None for cat in Category}
        self.turn = 1

    def roll(self, keep_mask: Optional[Tuple[bool, ...]] = None) -> np.ndarray:
        """
        Roll dice, optionally keeping some.

        Args:
            keep_mask: Tuple of 5 booleans. True = keep that die.
                       None = roll all dice (first roll of turn).

        Returns:
            The new dice values.

        Raises:
            ValueError: If no rolls remaining or invalid keep_mask.
        """
        if self.rolls_left <= 0:
            raise ValueError("No rolls remaining this turn!")

        if keep_mask is None:
            # First roll - roll all dice
            self.dice = self.rng.integers(1, 7, size=5)
        else:
            if len(keep_mask) != 5:
                raise ValueError("keep_mask must have exactly 5 elements")
            # Re-roll dice where keep_mask is False
            for i, keep in enumerate(keep_mask):
                if not keep:
                    self.dice[i] = self.rng.integers(1, 7)

        self.rolls_left -= 1
        return self.dice.copy()

    def get_potential_score(self, category: Category) -> int:
        """Calculate what scoring this category would yield with current dice."""
        return SCORING_FUNCTIONS[category](self.dice)

    def get_all_potential_scores(self) -> Dict[Category, int]:
        """Get potential scores for all categories with current dice."""
        return {cat: self.get_potential_score(cat) for cat in Category}


    def get_available_categories(self) -> List[Category]:
        """Return list of categories not yet scored."""
        return [cat for cat, score in self.scorecard.items() if score is None]

    def is_category_available(self, category: Category) -> bool:
        """Check if specific category is available."""
        return self.scorecard[category] is None

    def score_category(self, category: Category) -> int:
        """
        Fill a category with the score from current dice.

        Args:
            category: Which category to score.

        Returns:
            The score achieved.

        Raises:
            ValueError: If category already used or no dice rolled.
        """
        if not self.is_category_available(category):
            raise ValueError(f"Category {category.name} already scored!")
        if self.rolls_left == 3:
            raise ValueError("Must roll at least once before scoring!")

        score = self.get_potential_score(category)
        self.scorecard[category] = score

        # Advance to next turn
        self.turn += 1
        self.rolls_left = 3
        self.dice = np.zeros(5, dtype=int)

        return score

    def get_upper_section_total(self) -> int:
        """Sum of upper section (ones through sixes)."""
        upper_cats = [Category.ONES, Category.TWOS, Category.THREES,
                      Category.FOURS, Category.FIVES, Category.SIXES]
        return sum(self.scorecard[cat] for cat in upper_cats
                   if self.scorecard[cat] is not None)

    def get_upper_bonus(self) -> int:
        """35 points if upper section >= 63."""
        return UPPER_BONUS_VALUE if self.get_upper_section_total() >= UPPER_BONUS_THRESHOLD else 0

    def get_total_score(self) -> int:
        """Calculate current score including bonus."""
        base_score = sum(score for score in self.scorecard.values() if score is not None)
        return base_score + self.get_upper_bonus()

    def is_game_over(self) -> bool:
        """Check if all categories filled."""
        return self.turn > 13

    def must_score(self) -> bool:
        """Check if agent must score (no rolls left)."""
        return self.rolls_left == 0

    def can_roll(self) -> bool:
        """Check if rolling is allowed."""
        return self.rolls_left > 0

    def get_state_summary(self) -> dict:
        """Return a summary of current game state (useful for debugging)."""
        return {
            'dice': tuple(self.dice),
            'rolls_left': self.rolls_left,
            'turn': self.turn,
            'available_categories': [c.name for c in self.get_available_categories()],
            'upper_total': self.get_upper_section_total(),
            'total_score': self.get_total_score(),
        }


# Demo/test
if __name__ == "__main__":
    game = YahtzeeGame(seed=42)

    print("=== Yahtzee Game Demo ===\n")

    # Turn 1
    print("Turn 1:")
    dice = game.roll()
    print(f"  Roll 1: {dice}, rolls_left={game.rolls_left}")

    # Keep the 3s, re-roll others
    keep = tuple(d == 3 for d in dice)
    print(f"  Keeping: {keep}")
    dice = game.roll(keep)
    print(f"  Roll 2: {dice}, rolls_left={game.rolls_left}")

    # Score in threes
    score = game.score_category(Category.THREES)
    print(f"  Scored {score} in THREES")
    print(f"  State: {game.get_state_summary()}\n")

    # Turn 2 - quick
    print("Turn 2:")
    dice = game.roll()
    print(f"  Roll 1: {dice}")
    potentials = game.get_all_potential_scores()
    print(f"  Potential scores: { {c.name: s for c, s in potentials.items() if game.is_category_available(c)} }")